"""Abstract base class and data types for TTS engines."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Voice:
    """A single available voice/speaker."""
    id: str              # e.g. "en-Carter_man" or "ar-SA-HamedNeural"
    name: str            # Human-readable: "Carter (Male)"
    language: str        # "English", "Arabic (Saudi)", etc.
    gender: str          # "male", "female"
    engine: str          # "vibevoice", "edge-tts"


@dataclass
class TTSRequest:
    """Parameters for a single TTS generation request."""
    text: str
    voice_id: str
    output_format: str = "wav"
    speed: float = 1.0           # 0.25 - 4.0 multiplier
    pitch: str = "+0Hz"          # edge-tts style: "+50Hz", "-20Hz"
    volume: str = "+0%"          # edge-tts style: "+50%", "-20%"
    # VibeVoice-specific
    cfg_scale: float = 1.5
    ddpm_steps: int = 5
    seed: int = -1


@dataclass
class TTSResult:
    """Result of a TTS generation."""
    audio_path: Path
    duration_seconds: float
    generation_time: float
    sample_rate: int
    format: str


class TTSEngine(ABC):
    """Abstract base for all TTS engines."""

    @property
    @abstractmethod
    def engine_id(self) -> str:
        """Unique engine identifier (e.g. 'vibevoice', 'edge-tts')."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Human-readable engine name."""

    @property
    @abstractmethod
    def supported_languages(self) -> list[str]:
        """List of supported language names."""

    @abstractmethod
    async def initialize(self) -> None:
        """Load model / connect to service. Called once at startup."""

    @abstractmethod
    async def list_voices(self) -> list[Voice]:
        """Return all available voices for this engine."""

    @abstractmethod
    async def generate(self, request: TTSRequest, output_dir: Path) -> TTSResult:
        """Generate speech audio and save to output_dir.

        Args:
            request: TTS generation parameters.
            output_dir: Directory to write the output file.

        Returns:
            TTSResult with path to generated audio and metadata.
        """

    @abstractmethod
    def get_config_schema(self) -> dict:
        """Return JSON-serializable dict describing engine-specific settings."""

    async def shutdown(self) -> None:
        """Release resources. Override if needed."""
