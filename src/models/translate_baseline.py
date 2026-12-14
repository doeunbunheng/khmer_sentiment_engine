import os

import requests
from dotenv import load_dotenv

load_dotenv()

_V2_URL = "https://translation.googleapis.com/language/translate/v2"


def translate_en_to_km(text, api_key=None):
    api_key = api_key or os.getenv("GOOGLE_TRANSLATE_KEY", "")
    if not api_key:
        return _free_fallback(text)
    resp = requests.post(
        _V2_URL,
        params={"key": api_key},
        json={
            "q": text,
            "target": "km",
            "source": "en",
            "format": "text",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["data"]["translations"][0]["translatedText"]


def _free_fallback(text):
    from deep_translator import GoogleTranslator

    return GoogleTranslator(source="en", target="km").translate(text)
