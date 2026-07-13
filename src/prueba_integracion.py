from clasificacion_reglas import classify_message_type
from logica_decision import decide_action
from toxicidad_sentimiento import analyze_toxicity_sentiment
from traduccion import translate


def run_full_pipeline(text: str, tolerancia: str, target_language: str) -> dict:
    """
    Runs the full moderation pipeline over a single message, exercising the
    four modules of the project: traduccion, toxicidad_sentimiento,
    clasificacion_reglas and logica_decision.

    Args:
        text (str): Gamer chat message in English, Spanish or Portuguese.
        tolerancia (str): Community tolerance level ("estricto", "medio" or "flexible").
        target_language (str): Language to translate the message into ("en", "es" or "pt").

    Returns:
        dict: Combined result with translation, analysis and moderation decision.
    """

    traduccion = translate(text, target_language)

    analisis = analyze_toxicity_sentiment(text, include_details=True)
    clasificacion = classify_message_type(text, include_details=True)

    decision = decide_action(
        tipo_mensaje=clasificacion["tipo_mensaje"],
        toxicidad=analisis["toxicidad"],
        sentimiento=analisis["sentimiento"],
        tolerancia=tolerancia,
    )

    return {
        "mensaje_original": text,
        "traduccion": traduccion,
        "tipo_mensaje": clasificacion["tipo_mensaje"],
        "toxicidad": analisis["toxicidad"],
        "sentimiento": analisis["sentimiento"],
        "decision": decision,
    }


if __name__ == "__main__":
    casos_de_prueba = [
        ("te voy a reportar si sigues jugando así de mal, inútil", "medio", "en"),
        ("nice play, let's push mid together", "medio", "es"),
        ("qual é a melhor estratégia para o próximo round?", "flexible", "en"),
    ]

    for mensaje, tolerancia, idioma_destino in casos_de_prueba:
        resultado = run_full_pipeline(mensaje, tolerancia, idioma_destino)
        print("-" * 60)
        for clave, valor in resultado.items():
            print(f"{clave}: {valor}")