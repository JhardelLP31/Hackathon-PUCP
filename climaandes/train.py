"""Entrenamiento reproducible de punta a punta.

    python -m climaandes.train --data data --out models            # validación + modelo final + submission
    python -m climaandes.train --mode val --epochs 40              # sólo validar (rápido)
    python -m climaandes.train --mode full --seeds 5               # sólo el modelo final

Flujo (modo both, por defecto):
 1. Validación temporal: entrena con todo menos las últimas 2 semanas de junio y mide
    la métrica oficial para AndesNet, ridge por píxel y la mezcla por variable.
 2. Elige los pesos de mezcla por variable con la validación.
 3. Re-entrena con el 100 % del train (mismas épocas) y n semillas.
 4. Genera submission.csv a partir de sample_submission.csv.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from .config import VARS
from .data import climatology, find_file, hour_of_day, load_dataset, make_windows, time_split
from .features import Geometry
from .inference import Downscaler
from .linear import PixelRidge
from .metrics import clim_rmse, score
from .model import AndesNet, compute_stats, count_params, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


def metric_loss(pred, true, ref_rmse):
    """Pérdida alineada con la métrica: media por variable de RMSE / RMSE_clim."""
    mse = ((pred - true) ** 2).mean(dim=(0, 1, 2))
    return (torch.sqrt(mse + 1e-6) / ref_rmse).mean()


def augment(xw: torch.Tensor, gfs_std: torch.Tensor, noise: float, p_lag: float) -> torch.Tensor:
    """Ruido en el GFS (robustez a Open-Meteo) y caída aleatoria de horas previas (huecos)."""
    if noise > 0:
        xw = xw + torch.randn_like(xw) * gfs_std * noise
    if p_lag > 0:
        B = xw.shape[0]
        drop = torch.rand(B, device=xw.device) < p_lag
        if drop.any():
            xw = xw.clone()
            xw[drop, 0] = xw[drop, 1]
    return xw


def train_net(Xw, Y, hours, geom, clim, ref_rmse, args, seed, Xw_val=None, Y_val=None, h_val=None,
              ref_val=None, log=print) -> AndesNet:
    set_seed(seed)
    dev = args.device
    stats = compute_stats(Xw[:, -1], Y, hours, geom, clim, base=args.base)
    model = AndesNet(geom, stats, base=args.base, widths=tuple(args.widths), dropout=args.dropout).to(dev)
    log(f"  AndesNet seed={seed} params={count_params(model):,}")
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, int(np.ceil(len(Xw) / args.batch)))
    total = max(10, args.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=max(0.1, 3.0 / total), anneal_strategy="cos")
    use_amp = dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    Xt = torch.as_tensor(Xw)
    Yt = torch.as_tensor(Y)
    Ht = torch.as_tensor(hours)
    ref = torch.as_tensor(ref_rmse, dtype=torch.float32, device=dev)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        t0 = time.time()
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            x, y, h = Xt[b].to(dev, non_blocking=True), Yt[b].to(dev, non_blocking=True), Ht[b].to(dev)
            x = augment(x, model.gfs_std, args.noise, args.p_lag)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x, h)
            loss = metric_loss(pred.float(), y, ref)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            tot += loss.item() * len(b)
        msg = f"  ep {ep + 1:3d}/{args.epochs} loss={tot / len(perm):.4f} ({time.time() - t0:.1f}s)"
        if Xw_val is not None and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            pv = predict_with(ema.shadow, Xw_val, h_val, dev)
            sc, r = score(pv, Y_val, ref_val)
            msg += f" | val score={sc:.4f} rmse={r}"
        log(msg)
    return ema.shadow.eval()


@torch.no_grad()
def predict_with(model, Xw, hours, dev, batch=64):
    model.eval()
    out = []
    for s in range(0, len(Xw), batch):
        out.append(model(torch.as_tensor(Xw[s:s + batch], device=dev),
                         torch.as_tensor(hours[s:s + batch], device=dev)).float().cpu().numpy())
    return np.concatenate(out)


def best_blend(p_net, p_ridge, Y, ref):
    """Peso de la red por variable que minimiza RMSE/RMSE_clim en validación."""
    grid = np.linspace(0, 1, 21)
    w = np.zeros(4, np.float32)
    for v in range(4):
        errs = [np.sqrt((((g * p_net[..., v] + (1 - g) * p_ridge[..., v]) - Y[..., v]) ** 2).mean()) for g in grid]
        w[v] = grid[int(np.argmin(errs))]
    return w


def write_submission(pred, times, sample_path, out_path):
    sample = pd.read_csv(sample_path)
    pos = {str(k): i for i, k in enumerate(times)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos)
    if ti.isna().any():
        raise ValueError(f"{int(ti.isna().sum())} ids del sample no están en test.times")
    ti = ti.values.astype(int)
    r = parts[1].astype(int).values
    c = parts[2].astype(int).values
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = pred[ti, r, c, k].round(3)
    sub.to_csv(out_path, index=False)
    return sub


def main(argv=None):
    ap = argparse.ArgumentParser(description="Entrena AndesNet + ridge por píxel")
    ap.add_argument("--data", default=None, help="carpeta con train/test/static.npz (por defecto: busca)")
    ap.add_argument("--out", default="models")
    ap.add_argument("--mode", choices=["val", "full", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--noise", type=float, default=0.03, help="ruido gaussiano en GFS (fracción de std)")
    ap.add_argument("--p_lag", type=float, default=0.05)
    ap.add_argument("--base", choices=["gfs", "clim"], default="gfs")
    ap.add_argument("--widths", type=int, nargs="+", default=[48, 96, 144, 192])
    ap.add_argument("--ridge_lam", type=float, default=1.0)
    ap.add_argument("--val_days", type=int, default=14)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--submission", default="submission.csv")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    ds = load_dataset(args.data)
    geom = Geometry.from_static(ds.static)
    Xw_all = make_windows(ds.train.X, ds.train.times)
    Y_all = ds.train.Y
    h_all = hour_of_day(ds.train.times)
    report = {"args": vars(args)}
    w_net = np.full(4, 0.7, np.float32)
    blend_path = os.path.join(args.out, "blend.json")
    if args.mode == "full" and os.path.exists(blend_path):  # reutiliza la mezcla elegida en validación
        with open(blend_path) as f:
            w_net = np.asarray(json.load(f)["w_net"], np.float32)

    if args.mode in ("val", "both"):
        print("== Validación temporal (últimas", args.val_days, "días)")
        trn, val = time_split(ds.train.times, args.val_days)
        clim = climatology(Y_all[trn], ds.train.times[trn])
        ref_trn = clim_rmse(clim, Y_all[trn], ds.train.times[trn])
        ref_val = clim_rmse(clim, Y_all[val], ds.train.times[val])
        base = Geometry.baseline(geom, Xw_all[val, -1])
        res = {"interp+lapse": score(base, Y_all[val], ref_val)[0]}
        ridge = PixelRidge(geom, clim, Xw_all[trn, -1].mean((0, 1, 2)), Xw_all[trn, -1].std((0, 1, 2)) + 1e-3,
                           args.ridge_lam).fit(Xw_all[trn], Y_all[trn], h_all[trn])
        p_ridge = ridge.predict(Xw_all[val], h_all[val])
        res["ridge"] = score(p_ridge, Y_all[val], ref_val)[0]
        preds = []
        for s in range(args.seeds):
            net = train_net(Xw_all[trn], Y_all[trn], h_all[trn], geom, clim, ref_trn, args, seed=s,
                            Xw_val=Xw_all[val], Y_val=Y_all[val], h_val=h_all[val], ref_val=ref_val)
            preds.append(predict_with(net, Xw_all[val], h_all[val], args.device))
            res[f"andesnet_s{s}"] = score(preds[-1], Y_all[val], ref_val)[0]
        p_net = np.mean(preds, 0)
        res["andesnet_ens"] = score(p_net, Y_all[val], ref_val)[0]
        w_net = best_blend(p_net, p_ridge, Y_all[val], ref_val)
        sc, rm = score(w_net * p_net + (1 - w_net) * p_ridge, Y_all[val], ref_val)
        res["blend"] = sc
        report["validation"] = {"scores": res, "rmse_blend": rm, "w_net": w_net.tolist(),
                                "clim_rmse_val": ref_val.tolist()}
        print(json.dumps(report["validation"], indent=2))

    if args.mode in ("full", "both"):
        print("== Modelo final con el 100 % del train")
        clim = climatology(Y_all, ds.train.times)
        ref = clim_rmse(clim, Y_all, ds.train.times)
        ridge = PixelRidge(geom, clim, Xw_all[:, -1].mean((0, 1, 2)), Xw_all[:, -1].std((0, 1, 2)) + 1e-3,
                           args.ridge_lam).fit(Xw_all, Y_all, h_all)
        ridge.save(os.path.join(args.out, "ridge.npz"))
        for s in range(args.seeds):
            net = train_net(Xw_all, Y_all, h_all, geom, clim, ref, args, seed=100 + s)
            save_checkpoint(net, os.path.join(args.out, f"andesnet_s{s}.pt"))
        with open(blend_path, "w") as f:
            json.dump({"w_net": w_net.tolist(), "vars": VARS}, f, indent=2)

        ds_model = Downscaler.load(args.out, ds.static, device=args.device)
        Xw_te = make_windows(ds.test.X, ds.test.times)
        t0 = time.perf_counter()
        P = ds_model.predict(Xw_te, ds.test.times)
        report["inference_seconds_test"] = time.perf_counter() - t0
        report["n_params_per_net"] = count_params(ds_model.nets[0]) if ds_model.nets else 0
        try:
            sample_path = os.path.join(args.data, "sample_submission.csv") if args.data else find_file("sample_submission.csv")
            sub = write_submission(P, ds.test.times, sample_path, args.submission)
            print("submission:", args.submission, sub.shape)
        except FileNotFoundError as e:
            print("Sin sample_submission.csv:", e)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    return report


if __name__ == "__main__":
    main()
