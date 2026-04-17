"""Pydantic models for the TTS API."""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    engine: str = "edge-tts"
    voice_id: str = "ar-SA-HamedNeural"
    output_format: str = "wav"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    pitch: str = "+0Hz"
    volume: str = "+0%"
    # VibeVoice-specific
    cfg_scale: float = Field(1.5, ge=0.1, le=5.0)
    ddpm_steps: int = Field(5, ge=1, le=20)
    seed: int = -1


class GenerateResponse(BaseModel):
    audio_url: str
    filename: str
    duration_seconds: float
    generation_time: float
    format: str
    sample_rate: int


class VoiceInfo(BaseModel):
    id: str
    name: str
    language: str
    gender: str
    engine: str


class EngineInfo(BaseModel):
    id: str
    name: str
    languages: list[str]
    voice_count: int
    config_schema: dict


class PreviewRequest(BaseModel):
    engine: str
    voice_id: str


class PreviewResponse(BaseModel):
    audio_url: str


class ProfileResponse(BaseModel):
    id: str
    name: str
    engine: str = "chatterbox"


class EffectsRequest(BaseModel):
    audio_url: str
    effects_chain: list


class EffectsResponse(BaseModel):
    audio_url: str
    format: str
