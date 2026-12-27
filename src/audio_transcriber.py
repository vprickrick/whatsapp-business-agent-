"""Downloads WhatsApp voice notes via the Meta Graph API and transcribes them with OpenAI Whisper."""

import logging
import os
import tempfile

import httpx
from openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)

client = OpenAI(api_key=settings.openai_api_key)


async def download_whatsapp_media(media_id: str) -> tuple[bytes, str]:
    """Fetch the signed CDN URL from Meta for a media_id and download the audio bytes."""
    headers = {"Authorization": f"Bearer {settings.whatsapp_token}"}

    async with httpx.AsyncClient(timeout=30.0) as http:
        meta_url = f"{settings.whatsapp_api_url}/{media_id}"
        resp = await http.get(meta_url, headers=headers)
        resp.raise_for_status()
        media_info = resp.json()

        download_url = media_info["url"]
        mime_type = media_info.get("mime_type", "audio/ogg")

        logger.info(f"[audio] Media URL obtained for {media_id}, type={mime_type}")

        audio_resp = await http.get(download_url, headers=headers)
        audio_resp.raise_for_status()

        logger.info(f"[audio] Downloaded {len(audio_resp.content)} bytes")
        return audio_resp.content, mime_type


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/ogg") -> dict:
    """Transcribe audio bytes via OpenAI Whisper and return text, language, and duration."""
    ext_map = {
        "audio/ogg": ".ogg",
        "audio/ogg; codecs=opus": ".ogg",
        "audio/mpeg": ".mp3",
        "audio/mp4": ".m4a",
        "audio/wav": ".wav",
        "audio/webm": ".webm",
        "audio/amr": ".amr",
    }
    ext = ext_map.get(mime_type, ".ogg")

    # Whisper requires a file-like object with a recognized audio extension
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="verbose_json",
            )

        text = response.text.strip()
        language = getattr(response, "language", "unknown")
        duration = getattr(response, "duration", 0.0)

        logger.info(
            f"[audio] Transcribed: lang={language}, "
            f"duration={duration:.1f}s, "
            f"text_length={len(text)} chars"
        )

        return {
            "text": text,
            "language": language,
            "duration": duration,
        }

    finally:
        os.unlink(tmp_path)


async def handle_audio_message(media_id: str, sender: str = "unknown") -> dict:
    """Download a WhatsApp voice note and return its Whisper transcription payload."""
    try:
        audio_bytes, mime_type = await download_whatsapp_media(media_id)
        result = transcribe_audio(audio_bytes, mime_type)
        result["sender"] = sender
        return result

    except httpx.HTTPStatusError as e:
        logger.error(f"[audio] Failed to download media {media_id}: {e}")
        return {
            "text": "",
            "language": "unknown",
            "duration": 0.0,
            "sender": sender,
            "error": f"Failed to download audio: {e.response.status_code}",
        }
    except Exception as e:
        logger.error(f"[audio] Transcription error: {e}")
        return {
            "text": "",
            "language": "unknown",
            "duration": 0.0,
            "sender": sender,
            "error": str(e),
        }
