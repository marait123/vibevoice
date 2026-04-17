"""Chatterbox TTS engine — zero-shot voice cloning with 23 language support.

Uses ResembleAI's Chatterbox Multilingual model for voice cloning from
a few seconds of reference audio. Supports Arabic and 22 other languages.
"""

import asyncio
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from .base import TTSEngine, TTSRequest, TTSResult, Voice

logger = logging.getLogger("vibevoice.engine.chatterbox")

CHATTERBOX_HF_REPO = "ResembleAI/chatterbox"
CHATTERBOX_LOCAL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "chatterbox"
PROFILES_DIR = Path(__file__).resolve().parent.parent.parent / "profiles"

SUPPORTED_LANGS = {
    "ar": "Arabic", "zh": "Chinese", "da": "Danish", "nl": "Dutch",
    "en": "English", "fi": "Finnish", "fr": "French", "de": "German",
    "el": "Greek", "he": "Hebrew", "hi": "Hindi", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "ms": "Malay", "no": "Norwegian",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "es": "Spanish",
    "sv": "Swedish", "sw": "Swahili", "tr": "Turkish",
}


def _load_chatterbox_manual(ckpt_dir: Path, device: str):
    """Load Chatterbox model manually, bypassing safetensors.load_file.

    safetensors.torch.load_file segfaults on Windows (torch.storage
    access violation). This loader uses torch.load on a pre-converted
    .pt file instead.
    """
    import torch
    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.voice_encoder.voice_encoder import VoiceEncoder
    from chatterbox.models.tokenizers.tokenizer import MTLTokenizer
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals

    ml = "cpu"

    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(ckpt_dir / "ve.pt", map_location=ml, weights_only=True))
    ve.to(device).eval()
    logger.info("  ve.pt loaded")

    t3 = T3(T3Config.multilingual())
    # Use pre-converted .pt file (avoids safetensors segfault)
    t3_pt = ckpt_dir / "t3_mtl23ls_v2.pt"
    t3_state = torch.load(t3_pt, map_location=ml, weights_only=True)
    if "model" in t3_state:
        t3_state = t3_state["model"][0]
    t3.load_state_dict(t3_state)
    t3.to(device).eval()
    del t3_state
    logger.info("  t3 loaded")

    s3gen = S3Gen()
    s3gen.load_state_dict(torch.load(ckpt_dir / "s3gen.pt", map_location=ml, weights_only=True))
    s3gen.to(device).eval()
    logger.info("  s3gen loaded")

    tokenizer = MTLTokenizer(str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json"))

    conds = None
    conds_file = ckpt_dir / "conds.pt"
    if conds_file.exists():
        conds = Conditionals.load(conds_file, map_location=ml).to(device)

    return ChatterboxMultilingualTTS(t3, s3gen, ve, tokenizer, device, conds=conds)


class ChatterboxEngine(TTSEngine):
    """Voice cloning engine using Chatterbox Multilingual TTS.

    Clone any voice from a few seconds of reference audio, then generate
    new speech in that voice in any of 23 supported languages.
    """

    def __init__(self):
        self._model = None
        self._device = None
        self._lock = asyncio.Lock()
        self._profiles: dict[str, dict] = {}  # profile_id -> {name, audio_path, ref_text}

    @property
    def engine_id(self) -> str:
        return "chatterbox"

    @property
    def engine_name(self) -> str:
        return "Chatterbox Voice Cloning"

    @property
    def supported_languages(self) -> list[str]:
        return sorted(SUPPORTED_LANGS.values())

    async def initialize(self) -> None:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        self._load_profiles()
        logger.info("Chatterbox engine registered (%d profiles). Model loads on first use.",
                     len(self._profiles))

    def _load_profiles(self):
        """Scan profiles directory for existing voice profiles."""
        if not PROFILES_DIR.exists():
            return
        for profile_dir in PROFILES_DIR.iterdir():
            if not profile_dir.is_dir():
                continue
            meta_file = profile_dir / "meta.txt"
            audio_files = list(profile_dir.glob("*.wav"))
            if not audio_files:
                continue
            name = profile_dir.name
            ref_text = ""
            if meta_file.exists():
                ref_text = meta_file.read_text(encoding="utf-8").strip()
            self._profiles[name] = {
                "name": name,
                "audio_path": str(audio_files[0]),
                "ref_text": ref_text,
            }

    async def list_voices(self) -> list[Voice]:
        """Return voice profiles as the voice list."""
        voices = []
        for pid, profile in self._profiles.items():
            voices.append(Voice(
                id=f"profile:{pid}",
                name=profile["name"],
                language="Multilingual (23 langs)",
                gender="cloned",
                engine=self.engine_id,
            ))
        if not voices:
            voices.append(Voice(
                id="no-profile",
                name="No profiles yet — upload a voice sample first",
                language="",
                gender="",
                engine=self.engine_id,
            ))
        return voices

    def add_profile(self, name: str, audio_data: bytes, ref_text: str = "") -> str:
        """Create a new voice profile from audio data.

        Args:
            name: Profile display name.
            audio_data: WAV audio bytes.
            ref_text: Optional transcript of the reference audio.

        Returns:
            Profile ID.
        """
        profile_id = name.lower().replace(" ", "_")
        profile_dir = PROFILES_DIR / profile_id
        profile_dir.mkdir(parents=True, exist_ok=True)

        audio_path = profile_dir / "reference.wav"
        audio_path.write_bytes(audio_data)

        if ref_text:
            (profile_dir / "meta.txt").write_text(ref_text, encoding="utf-8")

        self._profiles[profile_id] = {
            "name": name,
            "audio_path": str(audio_path),
            "ref_text": ref_text,
        }
        logger.info("Added voice profile: %s (%s)", name, profile_id)
        return profile_id

    async def _ensure_model(self):
        """Load the Chatterbox model if not already loaded."""
        if self._model is not None:
            return

        async with self._lock:
            if self._model is not None:
                return

            logger.info("Loading Chatterbox Multilingual TTS model...")

            def _load():
                import torch
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                # Force CPU — Chatterbox is ~3GB and can crash on GPUs with <8GB VRAM
                device = "cpu"
                self._device = device

                # Always load from local disk (./models/chatterbox)
                # Uses a custom loader to avoid safetensors segfault on Windows
                local_dir = CHATTERBOX_LOCAL_DIR
                if local_dir.exists() and (local_dir / "ve.pt").exists():
                    logger.info("Loading from local: %s", local_dir)
                    model = _load_chatterbox_manual(local_dir, device)
                else:
                    logger.warning("Local model not found at %s, downloading...", local_dir)
                    model = ChatterboxMultilingualTTS.from_pretrained(device=device)

                return model

            self._model = await asyncio.to_thread(_load)
            logger.info("Chatterbox model loaded on %s.", self._device)

    async def generate(self, request: TTSRequest, output_dir: Path) -> TTSResult:
        output_dir.mkdir(parents=True, exist_ok=True)

        # Resolve voice profile
        voice_id = request.voice_id
        if voice_id.startswith("profile:"):
            profile_id = voice_id[8:]
        else:
            profile_id = voice_id

        profile = self._profiles.get(profile_id)
        if not profile:
            raise RuntimeError(
                f"Voice profile '{profile_id}' not found. "
                "Upload a voice sample first via the Voice Cloning panel."
            )

        ref_audio = profile["audio_path"]
        if not Path(ref_audio).exists():
            raise RuntimeError(f"Reference audio not found: {ref_audio}")

        # Detect language from voice_id or default
        lang = "en"
        for code in SUPPORTED_LANGS:
            if code in request.voice_id.lower():
                lang = code
                break

        await self._ensure_model()

        filename_base = uuid.uuid4().hex[:12]
        wav_path = output_dir / f"{filename_base}.wav"

        start = time.time()

        def _gen():
            import torch

            if request.seed >= 0:
                torch.manual_seed(request.seed)

            wav = self._model.generate(
                request.text,
                language_id=lang,
                audio_prompt_path=ref_audio,
                exaggeration=0.5,
                cfg_weight=0.5,
                temperature=0.8,
                repetition_penalty=2.0,
            )

            if isinstance(wav, torch.Tensor):
                audio = wav.squeeze().cpu().numpy().astype(np.float32)
            else:
                audio = np.asarray(wav, dtype=np.float32)

            sr = getattr(self._model, "sr", None) or getattr(self._model, "sample_rate", 24000)
            return audio, sr

        async with self._lock:
            audio, sample_rate = await asyncio.to_thread(_gen)

        elapsed = time.time() - start

        # Save audio
        sf.write(str(wav_path), audio, sample_rate)
        duration = len(audio) / sample_rate

        # Convert format if needed
        final_path = wav_path
        final_format = "wav"

        if request.output_format != "wav":
            final_path = output_dir / f"{filename_base}.{request.output_format}"
            final_format = request.output_format
            import subprocess as sp
            ffmpeg = os.environ.get("VIBEVOICE_FFMPEG", "ffmpeg")
            cmd = [ffmpeg, "-y", "-i", str(wav_path)]
            if request.output_format == "mp3":
                cmd += ["-codec:a", "libmp3lame", "-q:a", "2"]
            elif request.output_format == "ogg":
                cmd += ["-codec:a", "libvorbis", "-q:a", "6"]
            cmd.append(str(final_path))
            r = sp.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                wav_path.unlink(missing_ok=True)
            else:
                final_path = wav_path
                final_format = "wav"

        return TTSResult(
            audio_path=final_path,
            duration_seconds=round(duration, 2),
            generation_time=round(elapsed, 2),
            sample_rate=sample_rate,
            format=final_format,
        )

    def get_config_schema(self) -> dict:
        return {
            "seed": {
                "type": "integer", "default": -1, "min": -1, "max": 999999,
                "label": "Seed", "description": "Random seed. -1 for random.",
            },
        }

    async def shutdown(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Chatterbox engine shut down.")
