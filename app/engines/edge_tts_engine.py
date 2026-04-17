"""Edge-TTS engine — Microsoft Edge neural voices via direct WebSocket.

Uses httpx for voice listing and a custom WebSocket client for synthesis.
No aiohttp dependency at all.
"""

import asyncio
import logging
import os
import time
import uuid
from pathlib import Path

import httpx

from .base import TTSEngine, TTSRequest, TTSResult, Voice
from .edge_tts_direct import synthesize as edge_synthesize

logger = logging.getLogger("vibevoice.engine.edge_tts")

VOICE_LIST_URL = (
    "https://speech.platform.bing.com/consumer/speech/synthesize/"
    "readaloud/voices/list?trustedclienttoken="
    "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
)

ARABIC_LOCALE_MAP = {
    "ar-SA": "Saudi Arabia", "ar-EG": "Egypt", "ar-AE": "UAE",
    "ar-DZ": "Algeria", "ar-BH": "Bahrain", "ar-IQ": "Iraq",
    "ar-JO": "Jordan", "ar-KW": "Kuwait", "ar-LB": "Lebanon",
    "ar-LY": "Libya", "ar-MA": "Morocco", "ar-OM": "Oman",
    "ar-QA": "Qatar", "ar-SY": "Syria", "ar-TN": "Tunisia",
    "ar-YE": "Yemen",
}

LOCALE_MAP = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "az": "Azerbaijani",
    "bg": "Bulgarian", "bn": "Bengali", "bs": "Bosnian", "ca": "Catalan",
    "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian",
    "fa": "Persian", "fi": "Finnish", "fil": "Filipino", "fr": "French",
    "ga": "Irish", "gl": "Galician", "gu": "Gujarati", "he": "Hebrew",
    "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian",
    "is": "Icelandic", "it": "Italian", "ja": "Japanese", "jv": "Javanese",
    "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada",
    "ko": "Korean", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian",
    "mk": "Macedonian", "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi",
    "ms": "Malay", "mt": "Maltese", "my": "Myanmar", "nb": "Norwegian",
    "ne": "Nepali", "nl": "Dutch", "pl": "Polish", "ps": "Pashto",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "si": "Sinhala",
    "sk": "Slovak", "sl": "Slovenian", "so": "Somali", "sq": "Albanian",
    "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "th": "Thai", "tr": "Turkish",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese",
    "zh": "Chinese", "zu": "Zulu",
}


class EdgeTTSEngine(TTSEngine):
    """TTS engine using Microsoft Edge's free neural voice service.

    Voice listing: httpx (synchronous, reliable).
    Synthesis: direct WebSocket client (websockets lib, no aiohttp).
    """

    def __init__(self):
        self._voices: list[Voice] = []
        self._voices_loaded = False

    @property
    def engine_id(self) -> str:
        return "edge-tts"

    @property
    def engine_name(self) -> str:
        return "Microsoft Edge TTS"

    @property
    def supported_languages(self) -> list[str]:
        if not self._voices:
            return ["Arabic", "English", "French", "German", "Spanish", "Chinese",
                    "Japanese", "Korean", "and 80+ more"]
        langs = set()
        for v in self._voices:
            langs.add(v.language.split(" (")[0])
        return sorted(langs)

    async def initialize(self) -> None:
        logger.info("Edge-TTS engine registered (voices loaded on first request).")

    async def _fetch_voices(self) -> None:
        if self._voices_loaded:
            return
        try:
            resp = await asyncio.to_thread(
                lambda: httpx.get(VOICE_LIST_URL, timeout=10,
                                  headers={"User-Agent": "Mozilla/5.0"})
            )
            if resp.status_code == 200:
                self._voices = [self._make_voice(v) for v in resp.json()]
                self._voices_loaded = True
                logger.info("Edge-TTS: loaded %d voices.", len(self._voices))
            else:
                logger.warning("Edge-TTS voice list HTTP %d", resp.status_code)
        except Exception as e:
            logger.warning("Edge-TTS voice fetch failed: %s", e)

    def _make_voice(self, data: dict) -> Voice:
        short_name = data.get("ShortName", "")
        gender = data.get("Gender", "").lower()
        locale = data.get("Locale", "")
        friendly = data.get("FriendlyName", short_name)

        prefix = locale.split("-")[0]
        if locale in ARABIC_LOCALE_MAP:
            lang = f"Arabic ({ARABIC_LOCALE_MAP[locale]})"
        else:
            country = locale.split("-")[1] if "-" in locale else ""
            lang = LOCALE_MAP.get(prefix, prefix)
            if country:
                lang = f"{lang} ({country})"

        display = friendly.replace("Microsoft Server Speech Text to Speech Voice", "").strip()
        display = display.strip("() ")
        if not display:
            display = short_name

        return Voice(
            id=short_name, name=display, language=lang,
            gender="female" if gender == "female" else "male",
            engine=self.engine_id,
        )

    async def list_voices(self) -> list[Voice]:
        if not self._voices_loaded:
            await self._fetch_voices()
        return self._voices

    async def generate(self, request: TTSRequest, output_dir: Path) -> TTSResult:
        output_dir.mkdir(parents=True, exist_ok=True)

        filename_base = uuid.uuid4().hex[:12]
        mp3_path = output_dir / f"{filename_base}.mp3"

        # Map speed multiplier to edge-tts rate string
        speed_pct = round((request.speed - 1.0) * 100)
        rate_str = f"+{speed_pct}%" if speed_pct >= 0 else f"{speed_pct}%"

        logger.info("Edge-TTS direct: voice=%s, rate=%s, pitch=%s, volume=%s",
                     request.voice_id, rate_str, request.pitch, request.volume)

        start = time.time()

        # Synthesize via direct WebSocket client in a separate thread
        # (avoids event loop conflicts with uvicorn)
        def _synth():
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(edge_synthesize(
                    text=request.text,
                    voice=request.voice_id,
                    rate=rate_str,
                    pitch=request.pitch,
                    volume=request.volume,
                ))
            finally:
                loop.close()

        audio_bytes = await asyncio.to_thread(_synth)

        mp3_path.write_bytes(audio_bytes)
        elapsed = time.time() - start

        # Get duration
        duration = 0.0
        sample_rate = 24000
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(str(mp3_path))
            duration = len(seg) / 1000.0
            sample_rate = seg.frame_rate
        except Exception:
            pass

        # Convert to requested format if not MP3
        final_path = mp3_path
        final_format = "mp3"

        if request.output_format != "mp3":
            final_path = output_dir / f"{filename_base}.{request.output_format}"
            final_format = request.output_format

            if request.output_format == "wav":
                try:
                    from pydub import AudioSegment
                    seg = AudioSegment.from_mp3(str(mp3_path))
                    seg.export(str(final_path), format="wav")
                    mp3_path.unlink(missing_ok=True)
                    sample_rate = seg.frame_rate
                except Exception:
                    final_path = mp3_path
                    final_format = "mp3"
            else:
                import subprocess as sp
                ffmpeg = os.environ.get("VIBEVOICE_FFMPEG", "ffmpeg")
                cmd = [ffmpeg, "-y", "-i", str(mp3_path)]
                if request.output_format == "ogg":
                    cmd += ["-codec:a", "libvorbis", "-q:a", "6"]
                elif request.output_format == "opus":
                    cmd += ["-codec:a", "libopus", "-b:a", "128k"]
                elif request.output_format == "aac":
                    cmd += ["-codec:a", "aac", "-b:a", "192k"]
                cmd.append(str(final_path))
                r = sp.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    mp3_path.unlink(missing_ok=True)
                else:
                    final_path = mp3_path
                    final_format = "mp3"

        return TTSResult(
            audio_path=final_path,
            duration_seconds=round(duration, 2),
            generation_time=round(elapsed, 2),
            sample_rate=sample_rate,
            format=final_format,
        )

    def get_config_schema(self) -> dict:
        return {
            "speed": {
                "type": "number", "default": 1.0, "min": 0.25, "max": 4.0,
                "step": 0.05, "label": "Speed",
                "description": "Speech speed multiplier.",
            },
            "pitch": {
                "type": "range", "default": 0, "min": -50, "max": 50,
                "step": 1, "unit": "Hz", "label": "Pitch",
                "description": "Pitch adjustment in Hz.",
            },
            "volume": {
                "type": "range", "default": 0, "min": -50, "max": 50,
                "step": 1, "unit": "%", "label": "Volume",
                "description": "Volume adjustment in percent.",
            },
        }
