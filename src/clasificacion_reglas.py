from functools import lru_cache
from pydoc import text
from typing import Any

ZERO_SHOT_MODEL = "joeddav/xlm-roberta-large-xnli"

# Categorias para clasificar el tipo de mensaje
MESSAGE_TYPES = [
    "conversación normal",
    "broma",
    "insulto",
    "amenaza",
    "spam",
    "estrategia de juego",
    "ayuda técnica",
]

@lru_cache(maxsize=1) # Guarda el modelo en caché en la primera llamada para ser reutilizado en siguientes llamadas

def get_zero_shot_classifier():
    """
    Loads the multilingual zero-shot classifier once and reuses it.

    Returns:
        Pipeline: A Hugging Face zero-shot-classification pipeline.
    """

    from transformers import pipeline

    return pipeline(
        "zero-shot-classification",
        model=ZERO_SHOT_MODEL,
        tokenizer=ZERO_SHOT_MODEL,
    )

def _validate_text(text: str) -> str:
    """
    Validates and normalizes the user text before model inference.

    Args:
        text (str): Message written by the user.

    Returns:
        str: Clean text ready to be sent to the pipeline.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    clean_text = text.strip()

    if not clean_text:
        raise ValueError("Text cannot be empty.")

    return clean_text

def classify_message_type(
    text: str,
    candidate_labels: list[str] | None = None,
    include_details: bool = False,
) -> dict[str, Any]:
    """
    Classifies a gamer chat message into one of the moderation categories.

    Args:
        text (str): Gamer chat message in English, Spanish or Portuguese.
        candidate_labels (list[str] | None): Custom categories to classify
            against. Defaults to MESSAGE_TYPES.
        include_details (bool): Whether to include all label scores.

    Returns:
        dict[str, Any]: Message type analysis result.
    """

    clean_text = _validate_text(text)
    labels = candidate_labels or MESSAGE_TYPES

    output = get_zero_shot_classifier()(
        clean_text,
        candidate_labels=labels,
        multi_label=False,
    )

    top_label = output["labels"][0]
    top_score = round(float(output["scores"][0]), 4)

    result = {
        "tipo_mensaje": top_label,
    }

    if include_details:
        result.update(
            {
                "confianza_tipo_mensaje": top_score,
                "todas_las_categorias": [
                    {"categoria": label, "score": round(float(score), 4)}
                    for label, score in zip(output["labels"], output["scores"])
                ],
                "modelo_clasificacion": ZERO_SHOT_MODEL,
            }
        )

    return result