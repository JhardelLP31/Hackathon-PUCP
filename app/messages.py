"""Mensajes cortos listos para WhatsApp/SMS/radio comunal, en castellano y quechua.

Las plantillas funcionan sin internet ni API keys. Si hay ANTHROPIC_API_KEY, se puede
pedir a Claude que redacte una versión más natural (opcional, ?llm=1).

Nota: las plantillas en quechua (variante ancashina, escritura simplificada) son un
borrador y deben validarse con hablantes nativos antes de difundirse.
"""
from __future__ import annotations

import os

NIVEL_ES = {"rojo": "ALERTA ROJA", "naranja": "ALERTA NARANJA", "amarillo": "ALERTA AMARILLA",
            "vigilancia": "VIGILANCIA", "verde": "SIN ALERTA"}
NIVEL_QU = {"rojo": "ALLAPA QASA", "naranja": "HATUN QASA", "amarillo": "QASA",
            "vigilancia": "CHIRI TUTA", "verde": "MANA QASACHU"}


def farmer_message(lugar: str, alert: dict, lang: str = "es") -> str:
    p = alert.get("peor")
    nivel = alert["nivel"]
    if not p or nivel == "verde":
        return (f"{lugar}: sin riesgo de helada en las próximas noches." if lang == "es"
                else f"{lugar}: manam qasa kanqatsu.")
    if lang == "qu":
        return (f"⚠️ {NIVEL_QU[nivel]} · {lugar}\n"
                f"Tutapa qasa kanqa: {p['tmin_c']}°C ({p['hora_min']}).\n"
                "Chakraykita amachay: tardeqa yakuta qoy, yurakunata qatay.\n"
                "Uywaykikunata wasiman yaykuchiy, abrigachiy.\n"
                "— Qasa Willakuq (borrador: validar con hablantes)")
    recs = "\n".join(f"• {r}" for r in alert["recomendaciones"][:3])
    return (f"⚠️ {NIVEL_ES[nivel]} DE HELADA · {lugar}\n"
            f"Mínima prevista: {p['tmin_c']} °C ({p['hora_min']}), {p['horas_bajo_cero']} h bajo cero.\n"
            f"{recs}\n— Qasa: pronóstico a 3 km con IA")


def climber_message(lugar: str, alert: dict, lang: str = "es") -> str:
    if lang == "qu":
        v = alert["ventana"]
        return (f"{lugar}: wayra {alert['viento_max_ms']} m/s, chiri {alert['sensacion_min_c']}°C. "
                + (f"Allin horas: {v['desde']} - {v['hasta']}." if v else "Ama witsaytsu."))
    return (f"{lugar} · {alert['nivel'].upper()}\nViento máx. {alert['viento_max_ms']} m/s, "
            f"sensación mín. {alert['sensacion_min_c']} °C.\n{alert['recomendacion']}")


def llm_message(context: str, lang: str = "es") -> str | None:
    """Redacción opcional con Claude. Devuelve None si no hay SDK/API key o si falla."""
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    idioma = "quechua ancashino sencillo" if lang == "qu" else "castellano sencillo del Perú"
    try:
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=os.getenv("QASA_LLM_MODEL", "claude-opus-5-5"),
            max_tokens=1024,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=("Redactas avisos de helada para familias agricultoras andinas. Usa sólo los datos "
                    "que te dan, no inventes cifras. Máximo 5 líneas, tono claro y práctico, apto para "
                    "WhatsApp o radio comunal."),
            messages=[{"role": "user", "content": f"Escribe el aviso en {idioma} con estos datos:\n{context}"}],
        )
        if resp.stop_reason == "refusal":
            return None
        return "".join(b.text for b in resp.content if b.type == "text").strip() or None
    except Exception:
        return None
