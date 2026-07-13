"""
Pipeline wrapper for the AI game-chat moderator UI.

This module sits between the Gradio interface (``app/app.py``) and the team's
source modules under ``src/``. It exposes a single ``analyze`` entry point plus a
few UI helpers, and it works in two backends:

* ``real``  -> uses the actual Hugging Face models from ``src/``.
* ``mock``  -> fakes only the ML parts (toxicity score, sentiment, message type
               and translation) with lightweight keyword heuristics, while still
               running the *real* decision rules from ``src/logica_decision.py``.

The backend is chosen automatically: if ``transformers``/``torch`` are importable
the pipeline runs ``real``; otherwise it falls back to ``mock``. It can be forced
with the environment variable ``MODERATOR_MOCK`` (``1``/``true`` -> mock,
``0``/``false`` -> real).
"""

from __future__ import annotations

import os
import sys
import importlib.util
from functools import lru_cache
from typing import Any

# --- Make the team's ``src/`` package importable ---------------------------- #
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# --- Public option lists shared with the UI --------------------------------- #
TOLERANCIAS = ["estricto", "medio", "flexible"]

# Human label -> language code used by src/traduccion.py
IDIOMAS = {
    "Inglés (en)": "en",
    "Español (es)": "es",
    "Portugués (pt)": "pt",
}

# Message categories (kept in sync with src/clasificacion_reglas.py)
MESSAGE_TYPES = [
    "conversación normal",
    "broma",
    "insulto",
    "amenaza",
    "spam",
    "estrategia de juego",
    "ayuda técnica",
]


# --------------------------------------------------------------------------- #
# Backend detection
# --------------------------------------------------------------------------- #
def _forced_backend() -> str | None:
    """Reads the MODERATOR_MOCK env var. Returns 'mock', 'real' or None."""

    value = os.environ.get("MODERATOR_MOCK")
    if value is None:
        return None
    if value.strip().lower() in ("1", "true", "yes", "y", "on"):
        return "mock"
    return "real"


def _models_available() -> bool:
    """True when transformers + torch can be imported (without importing them)."""

    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


def _resolve_backend() -> str:
    forced = _forced_backend()
    if forced == "mock":
        return "mock"
    if forced == "real":
        return "real"
    return "real" if _models_available() else "mock"


BACKEND = _resolve_backend()


def backend_info() -> tuple[str, str]:
    """
    Returns the active backend and a human-readable status message for the UI.

    Returns:
        tuple[str, str]: ("real"|"mock", message).
    """

    if BACKEND == "real":
        try:
            import torch  # noqa: PLC0415

            device = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
        except Exception:  # pragma: no cover - torch present but odd
            device = "CPU"
        return (
            "real",
            f"Modelos reales de Hugging Face · dispositivo: {device}. "
            "La primera ejecución descarga/carga los modelos y puede tardar.",
        )

    return (
        "mock",
        "Modo demostración (mock): la parte de IA está simulada con heurísticas, "
        "pero las reglas de decisión son las reales del proyecto. "
        "Instala torch + transformers (o ejecuta en Kaggle) para usar los modelos.",
    )


# --------------------------------------------------------------------------- #
# Toxicity level + rule engine (shared by both backends)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _decision_module():
    """Imports src/logica_decision.py lazily (no ML models involved)."""

    import logica_decision  # type: ignore

    return logica_decision


def _decide(tipo: str, toxicidad: float, sentimiento: str, tolerancia: str) -> dict:
    return _decision_module().decide_action(
        tipo_mensaje=tipo,
        toxicidad=toxicidad,
        sentimiento=sentimiento,
        tolerancia=tolerancia,
    )


def _toxicity_level(score: float) -> str:
    return _decision_module().get_toxicity_level(score)


# --------------------------------------------------------------------------- #
# REAL backend
# --------------------------------------------------------------------------- #
def _analyze_real(text: str, target_language: str, do_translate: bool) -> dict[str, Any]:
    from toxicidad_sentimiento import analyze_toxicity_sentiment  # type: ignore
    from clasificacion_reglas import classify_message_type  # type: ignore

    analisis = analyze_toxicity_sentiment(text, include_details=True)
    clasificacion = classify_message_type(text, include_details=True)

    traduccion = None
    idioma_detectado = None
    if do_translate:
        # traduccion.py loads models at import time, so import it only on demand.
        from traduccion import translate, detect_language  # type: ignore

        try:
            lang = detect_language(text)
            idioma_detectado = getattr(lang, "name", str(lang))
        except Exception:
            idioma_detectado = None
        traduccion = translate(text, target_language)

    return {
        "tipo_mensaje": clasificacion["tipo_mensaje"],
        "confianza_tipo_mensaje": clasificacion.get("confianza_tipo_mensaje"),
        "todas_las_categorias": clasificacion.get("todas_las_categorias", []),
        "toxicidad": analisis["toxicidad"],
        "nivel_toxicidad": analisis.get("nivel_toxicidad"),
        "sentimiento": analisis["sentimiento"],
        "puntaje_sentimiento": analisis.get("puntaje_sentimiento"),
        "traduccion": traduccion,
        "idioma_detectado": idioma_detectado,
    }


# --------------------------------------------------------------------------- #
# MOCK backend (keyword heuristics; no ML dependencies)
# --------------------------------------------------------------------------- #
_THREAT_WORDS = {
    "matar", "matarte", "te voy a", "reportar", "reventar", "golpear",
    "kill", "kill you", "report you", "hunt you", "destroy you",
    "vou te", "matar você", "acabar com",
}
_INSULT_WORDS = {
    "inútil", "inutil", "idiota", "estúpido", "estupido", "basura", "noob",
    "tonto", "imbécil", "imbecil", "trash", "loser", "stupid", "idiot", "dumb",
    "lixo", "burro", "otário", "otario",
}
_SPAM_WORDS = {
    "gratis", "free", "click", "www.", "http", ".com", "descuento", "promo",
    "regalo", "gift", "subscribe", "suscríbete", "compra ya", "buy now",
}
_JOKE_WORDS = {"jaja", "jeje", "lol", "xd", "haha", "kkk", "😂", "🤣", "broma", "jk"}
_STRATEGY_WORDS = {
    "estrategia", "push", "mid", "lane", "rush", "flanco", "flank", "objetivo",
    "team", "equipo", "rotación", "rotacao", "ward", "gank", "estratégia",
}
_HELP_WORDS = {
    "ayuda", "help", "cómo", "como", "no me funciona", "error", "bug", "lag",
    "instalar", "configurar", "ajuda", "não funciona", "nao funciona",
}
_POSITIVE_WORDS = {
    "gracias", "genial", "bien jugado", "gg", "buen", "nice", "great", "good",
    "well played", "amo", "excelente", "obrigado", "bom", "ótimo", "otimo",
}


def _contains(text: str, words: set[str]) -> bool:
    return any(w in text for w in words)


def _mock_ml(text: str) -> dict[str, Any]:
    low = text.lower()

    # --- toxicity score --------------------------------------------------- #
    toxicidad = 0.08
    if _contains(low, _THREAT_WORDS):
        toxicidad = 0.9
    elif _contains(low, _INSULT_WORDS):
        toxicidad = 0.72
    elif _contains(low, _SPAM_WORDS):
        toxicidad = 0.3
    elif _contains(low, _JOKE_WORDS):
        toxicidad = 0.2
    # exclamation / caps nudge
    if text.isupper() and len(text) > 4:
        toxicidad = min(1.0, toxicidad + 0.1)
    toxicidad = round(toxicidad, 4)

    # --- message type ----------------------------------------------------- #
    if _contains(low, _THREAT_WORDS):
        tipo = "amenaza"
    elif _contains(low, _INSULT_WORDS):
        tipo = "insulto"
    elif _contains(low, _SPAM_WORDS):
        tipo = "spam"
    elif _contains(low, _HELP_WORDS):
        tipo = "ayuda técnica"
    elif _contains(low, _STRATEGY_WORDS):
        tipo = "estrategia de juego"
    elif _contains(low, _JOKE_WORDS):
        tipo = "broma"
    else:
        tipo = "conversación normal"

    # --- sentiment -------------------------------------------------------- #
    if toxicidad >= 0.6 or _contains(low, _INSULT_WORDS | _THREAT_WORDS):
        sentimiento, punt = "negativo", 0.86
    elif _contains(low, _POSITIVE_WORDS):
        sentimiento, punt = "positivo", 0.8
    else:
        sentimiento, punt = "neutral", 0.6

    # fabricated per-category confidences for the details table
    scores = {t: 0.05 for t in MESSAGE_TYPES}
    scores[tipo] = 0.82
    todas = sorted(
        ({"categoria": t, "score": round(s, 4)} for t, s in scores.items()),
        key=lambda d: d["score"],
        reverse=True,
    )

    return {
        "tipo_mensaje": tipo,
        "confianza_tipo_mensaje": 0.82,
        "todas_las_categorias": todas,
        "toxicidad": toxicidad,
        "nivel_toxicidad": _toxicity_level(toxicidad),
        "sentimiento": sentimiento,
        "puntaje_sentimiento": punt,
    }


def _analyze_mock(text: str, target_language: str, do_translate: bool) -> dict[str, Any]:
    result = _mock_ml(text)
    result["idioma_detectado"] = None
    result["traduccion"] = (
        f"[traducción simulada → {target_language}] {text}" if do_translate else None
    )
    return result


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def analyze(
    text: str,
    tolerancia: str = "medio",
    target_language: str = "en",
    do_translate: bool = False,
) -> dict[str, Any]:
    """
    Runs the full moderation pipeline over a single message.

    Args:
        text (str): Gamer chat message (en/es/pt).
        tolerancia (str): Community tolerance ("estricto", "medio", "flexible").
        target_language (str): Target language code for translation ("en"/"es"/"pt").
        do_translate (bool): Whether to also translate the message.

    Returns:
        dict[str, Any]: Analysis + decision, including a ``decision`` sub-dict with
        ``accion``, ``nivel_toxicidad`` and ``explicacion``.

    Raises:
        ValueError: If the text is empty or the tolerance is invalid.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("El mensaje no puede estar vacío.")
    if tolerancia not in TOLERANCIAS:
        raise ValueError(f"Tolerancia inválida: {tolerancia!r}.")

    text = text.strip()

    if BACKEND == "real":
        parts = _analyze_real(text, target_language, do_translate)
    else:
        parts = _analyze_mock(text, target_language, do_translate)

    decision = _decide(
        tipo=parts["tipo_mensaje"],
        toxicidad=parts["toxicidad"],
        sentimiento=parts["sentimiento"],
        tolerancia=tolerancia,
    )

    return {
        "mensaje_original": text,
        "tolerancia": tolerancia,
        "backend": BACKEND,
        **parts,
        "nivel_toxicidad": parts.get("nivel_toxicidad") or decision["nivel_toxicidad"],
        "decision": decision,
    }
