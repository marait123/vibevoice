"""TTS engine registry — discovers and manages available engines."""

import asyncio
import logging
from .base import TTSEngine

logger = logging.getLogger("vibevoice.engines")

_registry: dict[str, TTSEngine] = {}


def register_engine(engine: TTSEngine):
    _registry[engine.engine_id] = engine
    logger.info("Registered engine: %s (%s)", engine.engine_id, engine.engine_name)


def get_engine(engine_id: str) -> TTSEngine:
    if engine_id not in _registry:
        raise KeyError(f"Engine '{engine_id}' not found. Available: {list(_registry.keys())}")
    return _registry[engine_id]


def list_engines() -> list[TTSEngine]:
    return list(_registry.values())


async def initialize_all():
    """Register engines immediately, initialize them in the background.

    This allows the server to start accepting requests right away.
    Edge-TTS will lazy-load voices on first request.
    VibeVoice model loads in a background task.
    """

    # Register Edge-TTS immediately (voices loaded lazily on first request)
    try:
        from .edge_tts_engine import EdgeTTSEngine
        et = EdgeTTSEngine()
        # Don't await initialize() — it fetches voices over network and may hang.
        # The engine's list_voices() does lazy loading.
        register_engine(et)
    except Exception as e:
        logger.warning("Edge-TTS engine unavailable: %s", e)

    # Register VibeVoice — discover voice presets immediately (local, fast),
    # defer model loading to background task
    try:
        from .vibevoice_engine import VibeVoiceEngine
        vv = VibeVoiceEngine()
        from vibevoice_tts import discover_voices
        vv._voices_cache = discover_voices(vv._voices_dir)
        logger.info("VibeVoice: discovered %d voice presets.", len(vv._voices_cache))
        register_engine(vv)

        # Load the GPU model in background — do NOT use asyncio.create_task
        # during lifespan startup as it can crash the event loop if it fails.
        # Instead, mark the engine as available with voice presets only;
        # model will be loaded on first generate() call if not already loaded.
        logger.info("VibeVoice: model will load on first use (to speed up startup).")
    except Exception as e:
        logger.warning("VibeVoice engine unavailable: %s", e)

    # Register Chatterbox voice cloning (model loads on first use)
    try:
        from .chatterbox_engine import ChatterboxEngine
        cb = ChatterboxEngine()
        await cb.initialize()
        register_engine(cb)
    except Exception as e:
        logger.warning("Chatterbox engine unavailable: %s", e)


async def shutdown_all():
    """Shutdown all engines. Called at FastAPI shutdown."""
    for engine in _registry.values():
        try:
            await engine.shutdown()
        except Exception as e:
            logger.warning("Error shutting down %s: %s", engine.engine_id, e)
    _registry.clear()
