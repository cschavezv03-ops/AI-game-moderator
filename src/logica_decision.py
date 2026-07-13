from typing import Any
from toxicidad_sentimiento import get_toxicity_level


VALID_TOLERANCES = ("estricto", "medio", "flexible")

# Escala de severidad usada para "subir" o "bajar" una acción según la tolerancia.
SEVERITY_ORDER = ["permitir", "advertir", "silenciar", "bloquear"]

# Acción base según tipo de mensaje + nivel de toxicidad, asumiendo tolerancia "medio".
# "revision_humana" queda fuera de la escala: son casos ambiguos que no se deben
# decidir solo con reglas (ej. una posible amenaza con toxicidad baja/media).
BASE_ACTIONS: dict[str, dict[str, str]] = {
    "amenaza": {"alta": "bloquear", "media": "revision_humana", "baja": "revision_humana"},
    "insulto": {"alta": "bloquear", "media": "advertir", "baja": "permitir"},
    "spam": {"alta": "bloquear", "media": "silenciar", "baja": "advertir"},
    "broma": {"alta": "advertir", "media": "permitir", "baja": "permitir"},
    "conversación normal": {"alta": "advertir", "media": "permitir", "baja": "permitir"},
    "estrategia de juego": {"alta": "advertir", "media": "permitir", "baja": "permitir"},
    "ayuda técnica": {"alta": "advertir", "media": "permitir", "baja": "permitir"},
}

# Cuánto se mueve la acción base en SEVERITY_ORDER según la tolerancia configurada.
TOLERANCE_SHIFT = {
    "estricto": 1,   # comunidad estricta -> escala un nivel de severidad
    "medio": 0,      # comportamiento base, sin ajuste
    "flexible": -1,  # comunidad flexible -> relaja un nivel de severidad
}


def validate_inputs(
    tipo_mensaje: str, toxicidad: float, sentimiento: str, tolerancia: str
) -> None:
    """
    Validates the fields required by the team data contract.

    Args:
        tipo_mensaje (str): Message category from clasificacion_reglas.py.
        toxicidad (float): Toxicity score between 0.0 and 1.0.
        sentimiento (str): Sentiment label from toxicidad_sentimiento.py.
        tolerancia (str): Community tolerance level.

    Returns:
        None
    """

    if tipo_mensaje not in BASE_ACTIONS:
        raise ValueError(f"Unknown tipo_mensaje: '{tipo_mensaje}'.")

    if not (0.0 <= toxicidad <= 1.0):
        raise ValueError("toxicidad must be between 0.0 and 1.0.")

    if not isinstance(sentimiento, str) or not sentimiento:
        raise ValueError("sentimiento must be a non-empty string.")

    if tolerancia not in VALID_TOLERANCES:
        raise ValueError(
            f"tolerancia must be one of {VALID_TOLERANCES}, got '{tolerancia}'."
        )


def shift_action(action: str, shift: int) -> str:
    """
    Escalates or de-escalates an action within the severity scale.

    Args:
        action (str): Base action ("permitir", "advertir", "silenciar" or "bloquear").
        shift (int): Steps to move on SEVERITY_ORDER. Positive escalates.

    Returns:
        str: Adjusted action, clamped to the scale bounds.
    """

    if action == "revision_humana":
        return action  # nunca se ajusta, siempre requiere a una persona

    index = SEVERITY_ORDER.index(action)
    new_index = max(0, min(len(SEVERITY_ORDER) - 1, index + shift))

    return SEVERITY_ORDER[new_index]


def build_explanation(
    tipo_mensaje: str,
    nivel_toxicidad: str,
    sentimiento: str,
    tolerancia: str,
    accion: str,
) -> str:
    """
    Builds a short human-readable explanation for the decision.

    Args:
        tipo_mensaje (str): Message category.
        nivel_toxicidad (str): "baja", "media" or "alta".
        sentimiento (str): Sentiment label.
        tolerancia (str): Community tolerance level.
        accion (str): Final action decided.

    Returns:
        str: Explanation text.
    """

    return (
        f"Mensaje clasificado como '{tipo_mensaje}', con toxicidad {nivel_toxicidad} "
        f"y sentimiento {sentimiento}. Con tolerancia '{tolerancia}', "
        f"la acción recomendada es '{accion}'."
    )


def decide_action(
    tipo_mensaje: str,
    toxicidad: float,
    sentimiento: str,
    tolerancia: str,
) -> dict[str, Any]:
    """
    Decides the moderation action for a gamer chat message.

    Args:
        tipo_mensaje (str): Message category from clasificacion_reglas.py.
        toxicidad (float): Toxicity score from toxicidad_sentimiento.py.
        sentimiento (str): Sentiment label from toxicidad_sentimiento.py.
        tolerancia (str): Community tolerance level ("estricto", "medio" or "flexible").

    Returns:
        dict[str, Any]: Recommended action, its severity level and an explanation.
    """

    validate_inputs(tipo_mensaje, toxicidad, sentimiento, tolerancia)

    nivel_toxicidad = get_toxicity_level(toxicidad)
    base_action = BASE_ACTIONS[tipo_mensaje][nivel_toxicidad]

    shift = TOLERANCE_SHIFT[tolerancia]
    accion_final = shift_action(base_action, shift)

    explicacion = build_explanation(
        tipo_mensaje, nivel_toxicidad, sentimiento, tolerancia, accion_final
    )

    return {
        "accion": accion_final,
        "nivel_toxicidad": nivel_toxicidad,
        "explicacion": explicacion,
    }


# PRUEBA MANUAL PARA FUNCIONAMIENTO DEL MÓDULO
if __name__ == "__main__":
    from clasificacion_reglas import classify_message_type
    from toxicidad_sentimiento import analyze_toxicity_sentiment

    mensaje = "te voy a reportar si sigues jugando así de mal, inútil"
    tolerancia_comunidad = "medio"

    tipo = classify_message_type(mensaje)["tipo_mensaje"]
    analisis = analyze_toxicity_sentiment(mensaje)

    resultado = decide_action(
        tipo_mensaje=tipo,
        toxicidad=analisis["toxicidad"],
        sentimiento=analisis["sentimiento"],
        tolerancia=tolerancia_comunidad,
    )

    print(resultado)