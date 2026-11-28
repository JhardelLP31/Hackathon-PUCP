// Qasa · front-end sin build: Leaflet + canvas para la grilla de 3 km.
const $ = (s) => document.querySelector(s);
const api = (p) => fetch(p).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const NIVEL = { rojo: "Roja", naranja: "Naranja", amarillo: "Amarilla", vigilancia: "Vigilancia", verde: "Sin alerta" };
const COLORS = { rojo: "#c62828", naranja: "#ef6c00", amarillo: "#f2b705", vigilancia: "#5c8fd6", verde: "#3c9a5f" };

let META, perfil = "agricultor", overlay, markers = [];

// Rampas de color por capa: [valor, [r,g,b]]
const RAMPS = {
  t_c: [[-12, [49, 54, 149]], [-4, [69, 117, 180]], [0, [224, 243, 248]], [8, [254, 224, 144]], [18, [244, 109, 67]], [28, [165, 0, 38]]],
  sensacion_c: [[-25, [49, 54, 149]], [-10, [69, 117, 180]], [0, [224, 243, 248]], [10, [254, 224, 144]], [25, [165, 0, 38]]],
  rocio_c: [[-20, [84, 48, 5]], [-5, [191, 129, 45]], [5, [199, 234, 229]], [15, [1, 102, 94]]],
  rh: [[0, [140, 81, 10]], [40, [246, 232, 195]], [70, [128, 205, 193]], [100, [1, 102, 94]]],
  viento: [[0, [255, 255, 229]], [5, [173, 221, 142]], [10, [65, 171, 93]], [15, [0, 90, 50]], [22, [0, 40, 20]]],
};
function color(capa, v) {
  const r = RAMPS[capa];
  if (v <= r[0][0]) return r[0][1];
  for (let i = 1; i < r.length; i++) {
    if (v <= r[i][0]) {
      const t = (v - r[i - 1][0]) / (r[i][0] - r[i - 1][0]);
      return r[i - 1][1].map((a, k) => Math.round(a + t * (r[i][1][k] - a)));
    }
  }
  return r[r.length - 1][1];
}

const map = L.map("map", { zoomControl: true });
L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
  maxZoom: 15, attribution: "© OpenStreetMap, SRTM · OpenTopoMap",
}).addTo(map);

async function init() {
  META = await api("/api/meta");
  const sel = $("#capa");
  Object.entries(META.capas).forEach(([k, v]) => sel.add(new Option(v, k)));
  const h = $("#hora");
  h.max = META.horas_local.length - 1;
  const lat = META.lats, lon = META.lons;
  const dlat = Math.abs(lat[1] - lat[0]) / 2, dlon = Math.abs(lon[1] - lon[0]) / 2;
  META.bounds = [[Math.min(...lat) - dlat, Math.min(...lon) - dlon], [Math.max(...lat) + dlat, Math.max(...lon) + dlon]];
  map.fitBounds(META.bounds);
  const r = META.run;
  $("#run").innerHTML = `Emitido ${esc(r.emitido)} · ${esc(r.fuente)}<br>Modelo: ${esc(r.modelo)} · inferencia ${r.inferencia_s}s` + (r.stale ? " · <b>sin conexión, datos en caché</b>" : "");
  sel.onchange = h.oninput = $("#minimo").onchange = drawMap;
  map.on("click", (e) => showPoint(e.latlng.lat, e.latlng.lng));
  document.querySelectorAll("#tabs button").forEach((b) => b.onclick = () => {
    document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
    perfil = b.dataset.perfil; map.fitBounds(META.bounds); loadList();
  });
  $("#cerrar").onclick = () => $("#detalle").classList.add("hidden");
  await drawMap();
  await loadList();
}

async function drawMap() {
  const capa = $("#capa").value, hora = +$("#hora").value, min = $("#minimo").checked;
  $("#horaLbl").textContent = min ? "(todo el período)" : META.horas_local[hora];
  const q = min ? `agregado=${capa === "viento" ? "max" : "min"}` : `hora=${hora}`;
  const m = await api(`/api/mapa?capa=${capa}&${q}`);
  const H = m.valores.length, W = m.valores[0].length;
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(W, H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    const [R, G, B] = color(capa, m.valores[r][c]);
    const i = ((H - 1 - r) * W + c) * 4; // fila 0 = sur -> abajo del canvas
    img.data.set([R, G, B, 190], i);
  }
  ctx.putImageData(img, 0, 0);
  if (overlay) map.removeLayer(overlay);
  overlay = L.imageOverlay(cv.toDataURL(), META.bounds, { opacity: 0.75, className: "pixelated" }).addTo(map);
  const ramp = RAMPS[capa];
  const grad = ramp.map(([v, c]) => `rgb(${c}) ${((v - ramp[0][0]) / (ramp.at(-1)[0] - ramp[0][0])) * 100}%`).join(",");
  $("#legend").innerHTML = `${esc(META.capas[capa])}<div class="bar" style="background:linear-gradient(90deg,${grad})"></div>
    <div class="ticks"><span>${ramp[0][0]}</span><span>${ramp.at(-1)[0]}</span></div>`;
}

async function loadList() {
  markers.forEach((m) => map.removeLayer(m)); markers = [];
  const box = $("#lista");
  box.innerHTML = "Cargando…";
  const data = await api(`/api/alertas?perfil=${perfil}`);
  if (perfil === "municipio") return renderMuni(data);
  box.innerHTML = "";
  data.forEach((a) => {
    const sub = perfil === "agricultor"
      ? (a.peor ? `Mín. ${a.peor.tmin_c} °C · ${esc(a.peor.hora_min)} · ${a.peor.horas_bajo_cero} h bajo 0` : "")
      : `Viento máx ${a.viento_max_ms} m/s · sensación ${a.sensacion_min_c} °C`;
    const el = document.createElement("div");
    el.className = `card ${a.nivel}`;
    el.innerHTML = `<h3>${esc(a.nombre)} <span class="badge b-${a.nivel}">${NIVEL[a.nivel]}</span></h3>
      <div class="sub">${esc(a.provincia)} · ${a.alt_3km} m (píxel 3 km)</div><div class="sub">${sub}</div>`;
    el.onclick = () => showPlace(a);
    box.appendChild(el);
    const mk = L.circleMarker([a.lat, a.lon], { radius: 7, color: "#fff", weight: 2, fillColor: COLORS[a.nivel], fillOpacity: 1 })
      .bindTooltip(a.nombre).on("click", () => showPlace(a)).addTo(map);
    markers.push(mk);
  });
}

function renderMuni(m) {
  const e = m.area_expuesta_km2;
  $("#lista").innerHTML = `
    <div class="kpi">
      <div><span class="sub">Área agrícola (2000–4200 m)</span><b>${Math.round(m.area_agricola_km2).toLocaleString()} km²</b></div>
      <div><span class="sub">Expuesta a helada (≤ 0 °C)</span><b>${Math.round(e.amarillo).toLocaleString()} km²</b></div>
      <div><span class="sub">Helada moderada (≤ −2 °C)</span><b>${Math.round(e.naranja).toLocaleString()} km²</b></div>
      <div><span class="sub">Helada fuerte (≤ −4 °C)</span><b>${Math.round(e.rojo).toLocaleString()} km²</b></div>
    </div>
    <table><tr><th>Provincia</th><th>Nivel</th><th>Mín.</th></tr>
    ${m.provincias.map((p) => `<tr><td>${esc(p.provincia)}<div class="sub">${p.lugares.map(esc).join(", ")}</div></td>
      <td><span class="badge b-${p.nivel}">${NIVEL[p.nivel]}</span></td><td>${p.tmin_c} °C</td></tr>`).join("")}
    </table>`;
  $("#minimo").checked = true; $("#capa").value = "t_c"; drawMap();
}

async function showPlace(a) {
  map.setView([a.lat, a.lon], 11);
  const [es, qu] = await Promise.all([
    fetch(`/api/mensaje/${a.id}?lang=es`).then((r) => r.text()),
    fetch(`/api/mensaje/${a.id}?lang=qu`).then((r) => r.text()),
  ]);
  const p = await api(`/api/punto?lat=${a.lat}&lon=${a.lon}`);
  const extra = perfil === "agricultor" && a.noches ? `<table><tr><th>Noche</th><th>Mín.</th><th>Hora</th><th>Nivel</th></tr>
      ${a.noches.map((n) => `<tr><td>${n.noche}</td><td>${n.tmin_c} °C</td><td>${esc(n.hora_min)}</td>
      <td><span class="badge b-${n.nivel}">${NIVEL[n.nivel]}</span>${n.helada_radiativa_probable ? " ☾" : ""}</td></tr>`).join("")}</table>
      <p class="sub">☾ = noche despejada y en calma: helada por radiación probable.</p>` : "";
  showDetail(`<h2>${esc(a.nombre)}</h2><div class="sub">${esc(a.provincia)} · ${p.alt_m} m</div>
    ${chart(p)} ${extra}
    <h3>Mensaje para compartir</h3>
    <div class="row"><button class="btn" data-l="es">Castellano</button><button class="btn alt" data-l="qu">Quechua</button></div>
    <pre class="msg" id="msg">${esc(es)}</pre>
    <div class="row"><a class="btn" id="wa" target="_blank" rel="noopener">Enviar por WhatsApp</a>
    <button class="btn alt" id="copy">Copiar</button></div>`);
  const msgs = { es, qu };
  const setMsg = (l) => {
    $("#msg").textContent = msgs[l];
    $("#wa").href = "https://wa.me/?text=" + encodeURIComponent(msgs[l]);
    document.querySelectorAll("[data-l]").forEach((b) => b.classList.toggle("alt", b.dataset.l !== l));
  };
  document.querySelectorAll("[data-l]").forEach((b) => b.onclick = () => setMsg(b.dataset.l));
  $("#copy").onclick = () => navigator.clipboard?.writeText($("#msg").textContent);
  setMsg("es");
}

async function showPoint(lat, lon) {
  try {
    const p = await api(`/api/punto?lat=${lat}&lon=${lon}`);
    const h = p.helada.peor;
    showDetail(`<h2>Punto ${lat.toFixed(3)}, ${lon.toFixed(3)}</h2><div class="sub">${p.alt_m} m · píxel ${p.fila},${p.col}</div>
      ${chart(p)}
      ${h ? `<p>Mínima nocturna: <b>${h.tmin_c} °C</b> (${esc(h.hora_min)}) · <span class="badge b-${p.helada.nivel}">${NIVEL[p.helada.nivel]}</span></p>` : ""}
      <ul>${p.helada.recomendaciones.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>`);
  } catch { /* fuera del dominio */ }
}

function showDetail(html) { $("#detalleBody").innerHTML = html; $("#detalle").classList.remove("hidden"); }

function chart(p) {
  const t = p.t_c, s = p.sensacion_c, n = t.length, W = 380, H = 150, pad = 26;
  const lo = Math.min(...s, ...t, -2), hi = Math.max(...t, 5);
  const x = (i) => pad + (i / (n - 1)) * (W - pad - 6), y = (v) => 8 + (1 - (v - lo) / (hi - lo)) * (H - 30);
  const path = (a) => a.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const ticks = [0, Math.floor(n / 2), n - 1].map((i) => `<text x="${x(i)}" y="${H - 4}" font-size="9" text-anchor="middle" fill="currentColor">${esc(p.horas_local[i])}</text>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Temperatura prevista">
    <line x1="${pad}" x2="${W - 6}" y1="${y(0)}" y2="${y(0)}" stroke="#5c8fd6" stroke-dasharray="4 3"/>
    <text x="2" y="${y(0) + 3}" font-size="9" fill="#5c8fd6">0 °C</text>
    <text x="2" y="${y(hi) + 8}" font-size="9" fill="currentColor">${hi.toFixed(0)}°</text>
    <text x="2" y="${y(lo)}" font-size="9" fill="currentColor">${lo.toFixed(0)}°</text>
    <path d="${path(s)}" fill="none" stroke="#8aa" stroke-width="1.2" stroke-dasharray="3 2"/>
    <path d="${path(t)}" fill="none" stroke="#c62828" stroke-width="2"/>${ticks}</svg>
    <div class="sub">— Temperatura · - - Sensación térmica</div>`;
}

init().catch((e) => { $("#lista").textContent = "No se pudo cargar el pronóstico: " + e.message; });
