"""FastAPI application — TTS web app with REST API."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import asyncio
import re

from .engines import initialize_all, shutdown_all, get_engine, list_engines
from .engines.base import TTSRequest
from .models import (GenerateRequest, GenerateResponse, VoiceInfo, EngineInfo,
                     PreviewRequest, PreviewResponse, ProfileResponse,
                     EffectsRequest, EffectsResponse)
from .preview_texts import get_preview_text

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vibevoice.app")

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "output" / "web"
PREVIEW_DIR = PROJECT_DIR / "output" / "previews"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load engines at startup, release at shutdown."""
    logger.info("Initializing TTS engines...")
    await initialize_all()
    logger.info("All engines ready.")
    yield
    logger.info("Shutting down engines...")
    await shutdown_all()


app = FastAPI(title="VibeVoice TTS", version="1.0.0", lifespan=lifespan)


# ── API: Generate Speech ──────────────────────────────────────────────────────

@app.post("/api/tts/generate", response_model=GenerateResponse)
async def api_generate(req: GenerateRequest):
    """Generate speech audio from text."""
    try:
        engine = get_engine(req.engine)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    tts_req = TTSRequest(
        text=req.text,
        voice_id=req.voice_id,
        output_format=req.output_format,
        speed=req.speed,
        pitch=req.pitch,
        volume=req.volume,
        cfg_scale=req.cfg_scale,
        ddpm_steps=req.ddpm_steps,
        seed=req.seed,
    )

    try:
        result = await engine.generate(tts_req, OUTPUT_DIR)
    except Exception as e:
        logger.exception("Generation failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    filename = result.audio_path.name
    return GenerateResponse(
        audio_url=f"/api/tts/audio/{filename}",
        filename=filename,
        duration_seconds=result.duration_seconds,
        generation_time=result.generation_time,
        format=result.format,
        sample_rate=result.sample_rate,
    )


# ── API: Voice Preview ────────────────────────────────────────────────────────

@app.post("/api/tts/preview", response_model=PreviewResponse)
async def api_preview(req: PreviewRequest):
    """Generate a short voice preview. Results are cached server-side."""
    try:
        engine = get_engine(req.engine)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    # Cache key: sanitize voice_id for use as filename
    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', req.voice_id)
    cache_file = PREVIEW_DIR / f"preview_{req.engine}_{safe_id}.mp3"

    # Return cached preview if it exists
    if cache_file.exists() and cache_file.stat().st_size > 0:
        return PreviewResponse(audio_url=f"/api/tts/preview/audio/{cache_file.name}")

    # Generate preview with fast settings
    preview_text = get_preview_text(req.voice_id)
    tts_req = TTSRequest(
        text=preview_text,
        voice_id=req.voice_id,
        output_format="mp3",
        speed=1.0,
        cfg_scale=1.0,
        ddpm_steps=3,
        seed=42,
    )

    try:
        result = await asyncio.wait_for(
            engine.generate(tts_req, PREVIEW_DIR),
            timeout=45,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=503, detail="Preview generation timed out. Try again.")
    except Exception as e:
        logger.exception("Preview failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Preview failed: {e}")

    # Rename to cache filename for future requests
    if result.audio_path != cache_file:
        result.audio_path.rename(cache_file)

    return PreviewResponse(audio_url=f"/api/tts/preview/audio/{cache_file.name}")


@app.get("/api/tts/preview/audio/{filename}")
async def api_preview_audio(filename: str):
    """Serve a cached preview audio file."""
    path = PREVIEW_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path, media_type="audio/mpeg", filename=filename)


# ── API: Serve Audio Files ────────────────────────────────────────────────────

@app.get("/api/tts/audio/{filename}")
async def api_audio(filename: str):
    """Serve a generated audio file."""
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    media_types = {
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg",
        ".opus": "audio/opus", ".aac": "audio/aac", ".pcm": "audio/L16",
    }
    media = media_types.get(path.suffix, "application/octet-stream")
    return FileResponse(path, media_type=media, filename=filename)


# ── API: List Voices ──────────────────────────────────────────────────────────

@app.get("/api/tts/voices", response_model=list[VoiceInfo])
async def api_voices(engine: str = Query(None, description="Filter by engine ID")):
    """List available voices, optionally filtered by engine."""
    voices = []
    for eng in list_engines():
        if engine and eng.engine_id != engine:
            continue
        for v in await eng.list_voices():
            voices.append(VoiceInfo(
                id=v.id, name=v.name, language=v.language,
                gender=v.gender, engine=v.engine,
            ))
    return voices


# ── API: List Engines ─────────────────────────────────────────────────────────

@app.get("/api/engines", response_model=list[EngineInfo])
async def api_engines():
    """List all available TTS engines."""
    result = []
    for eng in list_engines():
        voices = await eng.list_voices()
        result.append(EngineInfo(
            id=eng.engine_id,
            name=eng.engine_name,
            languages=eng.supported_languages,
            voice_count=len(voices),
            config_schema=eng.get_config_schema(),
        ))
    return result


# ── API: Voice Cloning (upload profile) ───────────────────────────────────────

@app.post("/api/profiles/upload", response_model=ProfileResponse)
async def api_upload_profile(
    audio: UploadFile = File(...),
    name: str = Form(...),
    ref_text: str = Form(""),
):
    """Upload a voice sample to create a clone profile for Chatterbox."""
    try:
        engine = get_engine("chatterbox")
    except KeyError:
        raise HTTPException(status_code=400, detail="Chatterbox engine not available")

    audio_data = await audio.read()
    if len(audio_data) < 1000:
        raise HTTPException(status_code=400, detail="Audio file too small")

    # Convert to WAV (handles webm/opus from browser recording, mp3, etc.)
    import io
    import soundfile as sf

    wav_data = None
    # Try direct soundfile read first (works for WAV, FLAC, OGG)
    try:
        data, sr = sf.read(io.BytesIO(audio_data))
        wav_buf = io.BytesIO()
        sf.write(wav_buf, data, sr, format="WAV")
        wav_data = wav_buf.getvalue()
    except Exception:
        pass

    # Fallback: use pydub (handles webm, mp3, m4a via ffmpeg)
    if wav_data is None:
        try:
            from pydub import AudioSegment
            import tempfile
            # Determine format from filename extension
            ext = (audio.filename or "").rsplit(".", 1)[-1].lower() if audio.filename else ""
            if ext not in ("wav", "mp3", "webm", "ogg", "m4a", "flac"):
                ext = "webm"  # Default for browser recordings
            seg = AudioSegment.from_file(io.BytesIO(audio_data), format=ext)
            # Normalize to mono 24kHz for best cloning quality
            seg = seg.set_channels(1).set_frame_rate(24000)
            wav_buf = io.BytesIO()
            seg.export(wav_buf, format="wav")
            wav_data = wav_buf.getvalue()
        except Exception as e:
            logger.exception("Audio conversion failed: %s", e)
            raise HTTPException(
                status_code=400,
                detail=f"Could not decode audio. Make sure ffmpeg is installed. Error: {e}",
            )

    profile_id = engine.add_profile(name, wav_data, ref_text)
    return ProfileResponse(id=profile_id, name=name, engine="chatterbox")


@app.get("/api/profiles")
async def api_list_profiles():
    """List all voice clone profiles."""
    try:
        engine = get_engine("chatterbox")
        return [
            {"id": pid, "name": p["name"], "has_audio": bool(p["audio_path"])}
            for pid, p in engine._profiles.items()
        ]
    except KeyError:
        return []


# ── API: Audio Effects ────────────────────────────────────────────────────────

@app.get("/api/effects")
async def api_effects_catalog():
    """Return available audio effects and presets."""
    try:
        from .effects import get_effects_catalog, BUILT_IN_PRESETS
        return {
            "effects": get_effects_catalog(),
            "presets": {k: {"label": v["label"], "chain": v["chain"]}
                       for k, v in BUILT_IN_PRESETS.items()},
        }
    except ImportError:
        return {"effects": {}, "presets": {}}


@app.post("/api/effects/apply", response_model=EffectsResponse)
async def api_apply_effects(req: EffectsRequest):
    """Apply an effects chain to an existing audio file."""
    from .effects import apply_effects
    import numpy as np
    import soundfile as sf
    import uuid as _uuid

    # Resolve the source audio path
    filename = req.audio_url.split("/")[-1]
    source = OUTPUT_DIR / filename
    if not source.exists():
        source = PREVIEW_DIR / filename
    if not source.exists():
        raise HTTPException(status_code=404, detail="Source audio not found")

    # Load audio
    audio, sr = sf.read(str(source))
    audio = audio.astype(np.float32)

    # Apply effects
    try:
        processed = await asyncio.to_thread(apply_effects, audio, sr, req.effects_chain)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Effects failed: {e}")

    # Save processed audio
    out_name = f"fx_{_uuid.uuid4().hex[:12]}.wav"
    out_path = OUTPUT_DIR / out_name
    sf.write(str(out_path), processed, sr)

    return EffectsResponse(
        audio_url=f"/api/tts/audio/{out_name}",
        format="wav",
    )


# ── Static Files: Web UI ─────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(APP_DIR / "static" / "index.html")
