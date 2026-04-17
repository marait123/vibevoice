"""VibeVoice TTS engine — wraps the local VibeVoice Realtime-0.5B model."""

import asyncio
import logging
import time
import uuid
from pathlib import Path

from .base import TTSEngine, TTSRequest, TTSResult, Voice

logger = logging.getLogger("vibevoice.engine.vibevoice")

# Language prefix -> human name mapping
LANG_MAP = {
    "en": "English", "de": "German", "fr": "French",
    "it": "Italian", "jp": "Japanese", "kr": "Korean",
    "in": "Indian English", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "sp": "Spanish", "zh": "Chinese",
}


class VibeVoiceEngine(TTSEngine):
    """TTS engine backed by Microsoft VibeVoice Realtime-0.5B.

    Loads the model once at initialization and keeps it warm in GPU memory.
    Uses an asyncio lock to serialize inference (GPU is single-threaded).
    """

    def __init__(self, model_path: str = None, voices_dir: Path = None):
        from vibevoice_tts import SCRIPT_DIR, VOICES_DIR
        self._model_path = model_path or str(SCRIPT_DIR / "models" / "VibeVoice-Realtime-0.5B")
        self._voices_dir = voices_dir or VOICES_DIR
        self._model = None
        self._processor = None
        self._voices_cache: dict[str, str] = {}
        self._lock = asyncio.Lock()

    @property
    def engine_id(self) -> str:
        return "vibevoice"

    @property
    def engine_name(self) -> str:
        return "VibeVoice Realtime-0.5B"

    @property
    def supported_languages(self) -> list[str]:
        return list(set(
            LANG_MAP.get(name.split("-")[0], name.split("-")[0])
            for name in self._voices_cache
            if "-" in name
        ))

    async def initialize(self) -> None:
        from vibevoice_tts import (
            discover_voices, resolve_device, load_model_and_processor,
        )
        # Discover voices if not already done (may be pre-populated by registry)
        if not self._voices_cache:
            self._voices_cache = discover_voices(self._voices_dir)
            logger.info("Discovered %d voice presets.", len(self._voices_cache))

        device = resolve_device("auto")
        # Load model in a thread to avoid blocking the event loop
        self._model, self._processor = await asyncio.to_thread(
            load_model_and_processor,
            self._model_path, device, "bf16", 5, logger,
        )
        logger.info("VibeVoice model loaded successfully.")

    async def list_voices(self) -> list[Voice]:
        voices = []
        for name, path in sorted(self._voices_cache.items()):
            prefix = name.split("-")[0] if "-" in name else "en"
            lang = LANG_MAP.get(prefix, prefix)
            gender = "female" if "woman" in name else "male"
            display = name.replace("_", " ").replace("-", " - ").title()
            voices.append(Voice(
                id=name, name=display, language=lang,
                gender=gender, engine=self.engine_id,
            ))
        return voices

    async def generate(self, request: TTSRequest, output_dir: Path) -> TTSResult:
        # Lazy-load model on first generation request
        if self._model is None or self._processor is None:
            logger.info("Loading VibeVoice model on first use...")
            await self.initialize()

        from vibevoice_tts import (
            resolve_voice_path, resolve_device, generate_speech, save_audio_output,
        )

        voice_path = resolve_voice_path(request.voice_id, self._voices_cache)
        filename = f"{uuid.uuid4().hex[:12]}.{request.output_format}"
        output_path = output_dir / filename
        output_dir.mkdir(parents=True, exist_ok=True)

        settings = {
            "device": "auto",
            "cfg_scale": request.cfg_scale,
            "seed": request.seed,
            "sample_rate": 24000,
            "format": request.output_format,
            "voice": request.voice_id,
        }

        async with self._lock:
            start = time.time()
            audio = await asyncio.to_thread(
                generate_speech,
                self._model, self._processor, request.text,
                voice_path, settings, logger,
            )
            await asyncio.to_thread(
                save_audio_output,
                audio, self._processor, output_path, settings, logger,
            )
            elapsed = time.time() - start

        # Estimate duration from audio tensor shape
        import torch
        if isinstance(audio, torch.Tensor):
            samples = audio.shape[-1] if len(audio.shape) > 0 else audio.numel()
        else:
            samples = len(audio)
        duration = samples / 24000

        return TTSResult(
            audio_path=output_path,
            duration_seconds=round(duration, 2),
            generation_time=round(elapsed, 2),
            sample_rate=24000,
            format=request.output_format,
        )

    def get_config_schema(self) -> dict:
        return {
            "cfg_scale": {
                "type": "number", "default": 1.5, "min": 0.1, "max": 5.0,
                "step": 0.1, "label": "CFG Scale",
                "description": "Classifier-Free Guidance. Higher = more expressive.",
            },
            "ddpm_steps": {
                "type": "integer", "default": 5, "min": 1, "max": 20,
                "step": 1, "label": "DDPM Steps",
                "description": "Diffusion steps. More = higher quality, slower.",
            },
            "seed": {
                "type": "integer", "default": -1, "min": -1, "max": 999999,
                "label": "Seed",
                "description": "Random seed. -1 for random.",
            },
        }

    async def shutdown(self) -> None:
        self._model = None
        self._processor = None
        logger.info("VibeVoice engine shut down.")
