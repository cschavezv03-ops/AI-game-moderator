from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from lingua import Language, LanguageDetectorBuilder


MODEL = "facebook/nllb-200-distilled-600M"

LANGUAGE_CODES = {
    Language.ENGLISH: "eng_Latn",
    Language.SPANISH: "spa_Latn",
    Language.PORTUGUESE: "por_Latn",
}

TARGET_LANGUAGES = {
    "en": Language.ENGLISH,
    "es": Language.SPANISH,
    "pt": Language.PORTUGUESE,
}

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

detector = (
    LanguageDetectorBuilder.from_languages(
        Language.ENGLISH,
        Language.SPANISH,
        Language.PORTUGUESE,
    )
    .build()
)



def detect_language(text):
    """
    Detects the language of the given text.

    Args:
        text (str): The text whose language is to be detected.
    
    Returns:
        str: The detected language code (e.g., 'en', 'es', 'por').
    """

    language = detector.detect_language_of(text)

    if language is None:
        raise ValueError("Could not detect the language of the text.")

    return language


def translate(text: str, target_language: str) -> str:
    """
    Translates a text into the target language.

    Args:
        text (str): Text to translate.
        target_language (str): Target language ("en", "es", "pt").

    Returns:
        str: The translated text.
    """

  
    if target_language not in TARGET_LANGUAGES:
        raise ValueError(
            f"Target language '{target_language}' is not supported."
        )

    
    original_language = detect_language(text)

  
    target_language_enum = TARGET_LANGUAGES[target_language]

   
    source_code = LANGUAGE_CODES[original_language]
    target_code = LANGUAGE_CODES[target_language_enum]

    
    if original_language == target_language_enum:
        return text


    tokenizer.src_lang = source_code

    
    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    translated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(
            target_code
        )
    )

    translated_text = tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]

    return translated_text

