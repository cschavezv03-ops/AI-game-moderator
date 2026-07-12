from functools import lru_cache
from typing import Any


TOXICITY_MODEL = "unitary/multilingual-toxic-xlm-roberta"
SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Umbrales para poder convertir los scores de toxicidad en algo legible.
TOXICITY_LOW_THRESHOLD = 0.35
TOXICITY_HIGH_THRESHOLD = 0.70

SENTIMENT_LABELS = {
    "negative": "negativo",
    "neutral": "neutral",
    "positive": "positivo",
    "label_0": "negativo",
    "label_1": "neutral",
    "label_2": "positivo",
}

TOXIC_LABELS = {
    "toxic",
    "toxicity",
    "severe_toxic",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "identity_hate",
    "sexual_explicit",
    "label_1",
}

NON_TOXIC_LABELS = {
    "non_toxic",
    "not_toxic",
    "neutral",
    "label_0",
}


@lru_cache(maxsize=1) # Guarda el modelo en caché en la primera llamada para ser reutilizado en siguientes llamadas
def get_toxicity_classifier():
    """
    Loads the multilingual toxicity classifier once and reuses it.

    Returns:
        Pipeline: A Hugging Face text-classification pipeline.
    """

    from transformers import pipeline

    return pipeline(
        "text-classification",
        model=TOXICITY_MODEL,
        tokenizer=TOXICITY_MODEL,
    )


@lru_cache(maxsize=1) # Guarda el modelo en caché en la primera llamada para ser reutilizado en siguientes llamadas
def get_sentiment_classifier():
    """
    Loads the multilingual sentiment classifier once and reuses it.

    Returns:
        Pipeline: A Hugging Face sentiment-analysis pipeline.
    """

    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL,
        tokenizer=SENTIMENT_MODEL,
    )


def _validate_text(text: str) -> str:
    """
    Validates and normalizes the user text before model inference.

    Args:
        text (str): Message written by the user.

    Returns:
        str: Clean text ready to be sent to the pipelines.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    clean_text = text.strip()

    if not clean_text:
        raise ValueError("Text cannot be empty.")

    return clean_text


def _flatten_pipeline_output(output: Any) -> list[dict[str, Any]]:
    """
    Converts Hugging Face pipeline output into a flat list of score dictionaries.

    Args:
        output (Any): Raw output returned by a Hugging Face pipeline.

    Returns:
        list[dict[str, Any]]: Flat list with label and score entries.
    """

    if isinstance(output, list) and output and isinstance(output[0], list):
        return output[0]

    if isinstance(output, list):
        return output

    if isinstance(output, dict):
        return [output]

    raise ValueError("Unexpected pipeline output format.")


def _normalize_label(label: str) -> str:
    """
    Normalizes model labels to make comparisons predictable.

    Args:
        label (str): Raw label returned by a model.

    Returns:
        str: Lowercase label with spaces and hyphens replaced by underscores.
    """

    return label.strip().lower().replace(" ", "_").replace("-", "_")


def _extract_toxicity_score(scores: list[dict[str, Any]]) -> float:
    """
    Extracts a toxicity score between 0.0 and 1.0 from model scores.

    Args:
        scores (list[dict[str, Any]]): Pipeline scores for a single message.

    Returns:
        float: Probability-like toxicity score.
    """

    toxic_scores = []
    non_toxic_scores = []

    for item in scores:
        label = _normalize_label(str(item.get("label", "")))
        score = float(item.get("score", 0.0))

        if label in TOXIC_LABELS or (
            "toxic" in label and label not in NON_TOXIC_LABELS
        ):
            toxic_scores.append(score)
        elif label in NON_TOXIC_LABELS:
            non_toxic_scores.append(score)

    if toxic_scores:
        return max(toxic_scores)

    if non_toxic_scores:
        return 1.0 - max(non_toxic_scores)

    if len(scores) == 1:
        return float(scores[0].get("score", 0.0))

    return max(float(item.get("score", 0.0)) for item in scores)


def _extract_sentiment(scores: list[dict[str, Any]]) -> tuple[str, float, str]:
    """
    Extracts the strongest sentiment label from model scores.

    Args:
        scores (list[dict[str, Any]]): Pipeline scores for a single message.

    Returns:
        tuple[str, float, str]: Spanish sentiment, confidence score and raw label.
    """

    best_item = max(scores, key=lambda item: float(item.get("score", 0.0)))
    raw_label = str(best_item.get("label", "neutral"))
    normalized_label = _normalize_label(raw_label)
    sentiment = SENTIMENT_LABELS.get(normalized_label, normalized_label)
    score = float(best_item.get("score", 0.0))

    return sentiment, score, raw_label


def get_toxicity_level(score: float) -> str:
    """
    Converts a toxicity score into a simple moderation level.

    Args:
        score (float): Toxicity score between 0.0 and 1.0.

    Returns:
        str: One of "baja", "media" or "alta".
    """

    if score >= TOXICITY_HIGH_THRESHOLD:
        return "alta"

    if score >= TOXICITY_LOW_THRESHOLD:
        return "media"

    return "baja"

# Esta es la función que cumple con el requisito de salida esperada de toxicidad_sentimiento.py

def analyze_toxicity_sentiment(
    text: str,
    include_details: bool = False,
) -> dict[str, Any]:
    """
    Analyzes toxicity and sentiment for a gamer chat message.

    The returned dictionary always includes the fields expected by the team
    contract: "toxicidad" and "sentimiento". Extra debugging fields are only
    included when include_details is True.

    Args:
        text (str): Gamer chat message in English, Spanish or Portuguese.
        include_details (bool): Whether to include model labels and scores.

    Returns:
        dict[str, Any]: Toxicity and sentiment analysis result.
    """

    clean_text = _validate_text(text)

    toxicity_output = get_toxicity_classifier()(
        clean_text,
        top_k=None,
        truncation=True,
        function_to_apply="sigmoid",
    )
    sentiment_output = get_sentiment_classifier()(
        clean_text,
        top_k=None,
        truncation=True,
    )

    toxicity_scores = _flatten_pipeline_output(toxicity_output)
    sentiment_scores = _flatten_pipeline_output(sentiment_output)

    toxicity = round(_extract_toxicity_score(toxicity_scores), 4)
    sentiment, sentiment_score, sentiment_raw_label = _extract_sentiment(
        sentiment_scores
    )

    result = {
        "toxicidad": toxicity,
        "sentimiento": sentiment,
    }

    if include_details:
        result.update(
            {
                "nivel_toxicidad": get_toxicity_level(toxicity),
                "puntaje_sentimiento": round(sentiment_score, 4),
                "etiqueta_sentimiento_modelo": sentiment_raw_label,
                "modelo_toxicidad": TOXICITY_MODEL,
                "modelo_sentimiento": SENTIMENT_MODEL,
            }
        )

    return result
