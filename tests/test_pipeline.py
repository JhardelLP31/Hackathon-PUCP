"""Pruebas de punta a punta con data sintética del mismo formato que Kaggle.

    pytest -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from climaandes.data import climatology, load_dataset, make_windows  # noqa: E402
from climaandes.features import Geometry  # noqa: E402
from climaandes.inference import Downscaler  # noqa: E402
from climaandes.metrics import clim_rmse, score  # noqa: E402
from climaandes.model import AndesNet, compute_stats, load_checkpoint, save_checkpoint  # noqa: E402
from climaandes.synthetic import make_synthetic  # noqa: E402
from climaandes.train import main as train_main  # noqa: E402


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make_synthetic(str(d), n_train=160, n_test=30, seed=1)
    return d


@pytest.fixture(scope="session")
def trained(synth, tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    sub = out / "submission.csv"
    rep = train_main(["--data", str(synth), "--out", str(out), "--epochs", "2", "--seeds", "1",
                      "--widths", "16", "32", "--batch", "16", "--val_days", "1", "--eval_every", "1",
                      "--device", "cpu", "--submission", str(sub)])
    return out, sub, rep


def test_windows_repeat_nearest_on_gaps():
    X = np.arange(4, dtype=np.float32)[:, None, None, None] * np.ones((4, 17, 13, 4), np.float32)
    times = np.array(["2024070100", "2024070101", "2024070103", "2024070104"])  # falta 02
    W = make_windows(X, times)
    assert W.shape == (4, 3, 17, 13, 4)
    assert W[0, :, 0, 0, 0].tolist() == [0, 0, 0]
    assert W[2, :, 0, 0, 0].tolist() == [1, 2, 2]  # falta 02 (t-1): se repite t; 01 (t-2) existe
    assert W[3, :, 0, 0, 0].tolist() == [2, 2, 3]


def test_metric_reference_points(synth):
    ds = load_dataset(str(synth))
    clim = climatology(ds.train.Y, ds.train.times)
    ref = clim_rmse(clim, ds.train.Y, ds.train.times)
    from climaandes.data import hour_of_day
    assert abs(score(clim[hour_of_day(ds.train.times)], ds.train.Y, ref)[0]) < 1e-6
    assert score(ds.train.Y, ds.train.Y, ref)[0] == pytest.approx(1.0)


def test_orientation_and_baseline(synth):
    ds = load_dataset(str(synth))
    g = Geometry.from_static(ds.static)
    assert g.gfs_lats[0] > g.gfs_lats[-1]  # GFS fila 0 = norte
    assert g.wrf_lats[0] < g.wrf_lats[-1]  # WRF fila 0 = sur
    b = g.baseline(ds.train.X[:5])
    assert b.shape == (5, 70, 35, 4)
    # la corrección por altura enfría los píxeles altos respecto a los bajos
    hi, lo = g.dem > np.percentile(g.dem, 90), g.dem < np.percentile(g.dem, 10)
    assert b[..., 1][:, hi].mean() < b[..., 1][:, lo].mean()


def test_model_forward_and_checkpoint_roundtrip(synth, tmp_path):
    ds = load_dataset(str(synth))
    g = Geometry.from_static(ds.static)
    Xw = make_windows(ds.train.X, ds.train.times)
    from climaandes.data import hour_of_day
    h = hour_of_day(ds.train.times)
    clim = climatology(ds.train.Y, ds.train.times)
    st = compute_stats(Xw[:, -1], ds.train.Y, h, g, clim)
    m = AndesNet(g, st, widths=(16, 32)).eval()
    x, hh = torch.as_tensor(Xw[:4]), torch.as_tensor(h[:4])
    y = m(x, hh)
    assert y.shape == (4, 70, 35, 4)
    # salida inicial = ancla física (capa de salida en cero)
    assert torch.allclose(y, m.baseline(x), atol=1e-4)
    p = tmp_path / "m.pt"
    save_checkpoint(m, str(p))
    m2 = load_checkpoint(str(p), g)
    assert torch.allclose(m2(x, hh), y, atol=1e-5)


def test_training_submission_and_score(trained, synth):
    out, sub_path, rep = trained
    assert (out / "andesnet_s0.pt").exists() and (out / "ridge.npz").exists() and (out / "blend.json").exists()
    sub = pd.read_csv(sub_path)
    sample = pd.read_csv(synth / "sample_submission.csv")
    assert list(sub.columns) == ["id", "RH", "T", "U", "V"]
    assert len(sub) == len(sample) and (sub["id"] == sample["id"]).all()
    assert sub[["RH", "T", "U", "V"]].notna().all().all()
    # la misma clase de inferencia que usa el producto supera a la climatología en el test sintético
    ds = load_dataset(str(synth))
    truth = np.load(synth / "test_truth.npz")["Y"]
    model = Downscaler.load(str(out), ds.static, device="cpu")
    P = model.predict(make_windows(ds.test.X, ds.test.times), ds.test.times)
    clim = climatology(ds.train.Y, ds.train.times)
    sc, _ = score(P, truth, clim_rmse(clim, truth, ds.test.times))
    assert sc > 0.3, sc
    assert rep["validation"]["scores"]["blend"] > 0


def test_api_end_to_end(trained, synth, tmp_path, monkeypatch):
    out, _, _ = trained
    monkeypatch.setenv("QASA_SOURCE", "replay")
    monkeypatch.setenv("QASA_DATA_DIR", str(synth))
    monkeypatch.setenv("QASA_MODELS_DIR", str(out))
    monkeypatch.setenv("QASA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("QASA_HOURS", "24")
    import importlib

    import app.service as svc
    importlib.reload(svc)
    import app.main as main
    importlib.reload(main)
    from fastapi.testclient import TestClient
    c = TestClient(main.app)
    h = c.get("/api/health").json()
    assert h["ok"] and h["horas"] > 0 and "AndesNet" in h["modelo"]
    meta = c.get("/api/meta").json()
    assert len(meta["lats"]) == 70 and len(meta["lugares"]) > 0
    mp = c.get("/api/mapa", params={"capa": "t_c", "hora": 0}).json()
    assert np.array(mp["valores"]).shape == (70, 35)
    for perfil in ("agricultor", "andinista", "municipio"):
        assert c.get("/api/alertas", params={"perfil": perfil}).status_code == 200
    pid = meta["lugares"][0]["id"]
    for lang in ("es", "qu"):
        r = c.get(f"/api/mensaje/{pid}", params={"lang": lang})
        assert r.status_code == 200 and meta["lugares"][0]["nombre"] in r.text
    pt = meta["lugares"][0]
    assert c.get("/api/punto", params={"lat": pt["lat"], "lon": pt["lon"]}).status_code == 200
    assert c.get("/api/punto", params={"lat": 0, "lon": 0}).status_code == 404
    assert c.get("/").status_code == 200
