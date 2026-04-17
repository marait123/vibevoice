#!/usr/bin/env python3
"""MCP server for VibeVoice TTS — exposes speech generation tools to Claude Code.

Communicates via stdio transport. Delegates to the FastAPI REST API when the
web server is running (avoids loading the GPU model twice), falls back to
direct engine import otherwise.
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

# Ensure the project root is on the path so we can import app.engines
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vibevoice.mcp")

server = Server("vibevoice-tts")
API_BASE = os.environ.get("VIBEVOICE_API_BASE", "http://127.0.0.1:8770")
OUTPUT_DIR = PROJECT_DIR / "output" / "mcp"


# ── Helpers ───────────────────────────────────────────────────────────────────

async def api_available() -> bool:
    """Check if the FastAPI web server is running."""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=2) as client:
            resp = await client.get(f"{API_BASE}/api/engines")
            return resp.status_code == 200
    except Exception:
        return False


async def call_api(method: str, path: str, body: dict = None) -> dict:
    """Call the FastAPI REST API."""
    import httpx
    async with httpx.AsyncClient(timeout=120) as client:
        if method == "GET":
            resp = await client.get(f"{API_BASE}{path}")
        else:
            resp = await client.post(f"{API_BASE}{path}", json=body)
        resp.raise_for_status()
        return resp.json()


# ── Direct engine fallback (when web server is not running) ───────────────────

_engines_initialized = False


async def ensure_engines():
    """Initialize engines directly if not already done."""
    global _engines_initialized
    if _engines_initialized:
        return
    from app.engines import initialize_all
    await initialize_all()
    _engines_initialized = True


async def direct_generate(args: dict) -> dict:
    """Generate speech directly via engine (no web server)."""
    await ensure_engines()
    from app.engines import get_engine
    from app.engines.base import TTSRequest

    engine_id = args.get("engine", "edge-tts")
    engine = get_engine(engine_id)

    request = TTSRequest(
        text=args["text"],
        voice_id=args.get("voice_id", "ar-SA-HamedNeural"),
        output_format=args.get("output_format", "wav"),
        speed=float(args.get("speed", 1.0)),
        pitch=args.get("pitch", "+0Hz"),
        volume=args.get("volume", "+0%"),
        cfg_scale=float(args.get("cfg_scale", 1.5)),
        ddpm_steps=int(args.get("ddpm_steps", 5)),
        seed=int(args.get("seed", -1)),
    )

    output_dir = Path(args.get("output_dir", str(OUTPUT_DIR)))
    result = await engine.generate(request, output_dir)

    return {
        "audio_path": str(result.audio_path),
        "duration_seconds": result.duration_seconds,
        "generation_time": result.generation_time,
        "format": result.format,
        "sample_rate": result.sample_rate,
    }


async def direct_list_voices(args: dict) -> list:
    """List voices directly via engine."""
    await ensure_engines()
    from app.engines import list_engines as get_all_engines, get_engine

    engine_filter = args.get("engine")
    language_filter = args.get("language", "").lower()
    voices = []

    for eng in get_all_engines():
        if engine_filter and eng.engine_id != engine_filter:
            continue
        for v in await eng.list_voices():
            if language_filter and language_filter not in v.language.lower():
                continue
            voices.append({
                "id": v.id, "name": v.name, "language": v.language,
                "gender": v.gender, "engine": v.engine,
            })
    return voices


async def direct_list_engines() -> list:
    """List engines directly."""
    await ensure_engines()
    from app.engines import list_engines as get_all_engines

    result = []
    for eng in get_all_engines():
        voices = await eng.list_voices()
        result.append({
            "id": eng.engine_id, "name": eng.engine_name,
            "languages": eng.supported_languages,
            "voice_count": len(voices),
        })
    return result


# ── MCP Tool Definitions ─────────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="generate_speech",
            description=(
                "Generate speech audio from text. Supports VibeVoice (English, multilingual) "
                "and edge-tts (400+ voices including 32 Arabic voices across 16 dialects). "
                "Returns the file path of the generated audio."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to convert to speech",
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["vibevoice", "edge-tts"],
                        "default": "edge-tts",
                        "description": "TTS engine. Use 'edge-tts' for Arabic.",
                    },
                    "voice_id": {
                        "type": "string",
                        "default": "ar-SA-HamedNeural",
                        "description": (
                            "Voice ID. Arabic examples: ar-SA-HamedNeural (Saudi male), "
                            "ar-SA-ZariyahNeural (Saudi female), ar-EG-ShakirNeural (Egyptian male). "
                            "English VibeVoice: en-carter_man, en-emma_woman."
                        ),
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["wav", "mp3", "ogg"],
                        "default": "wav",
                        "description": "Audio output format.",
                    },
                    "speed": {
                        "type": "number",
                        "default": 1.0,
                        "description": "Speech speed multiplier (0.25-4.0).",
                    },
                    "pitch": {
                        "type": "string",
                        "default": "+0Hz",
                        "description": "Pitch adjustment (e.g., '+10Hz', '-5Hz'). edge-tts only.",
                    },
                    "volume": {
                        "type": "string",
                        "default": "+0%",
                        "description": "Volume adjustment (e.g., '+20%', '-10%'). edge-tts only.",
                    },
                    "cfg_scale": {
                        "type": "number",
                        "default": 1.5,
                        "description": "CFG scale 0.1-5.0. Higher = more expressive. VibeVoice only.",
                    },
                    "ddpm_steps": {
                        "type": "integer",
                        "default": 5,
                        "description": "DDPM steps 1-20. More = higher quality. VibeVoice only.",
                    },
                    "seed": {
                        "type": "integer",
                        "default": -1,
                        "description": "Random seed. -1 for random. VibeVoice only.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Optional output directory path.",
                    },
                },
                "required": ["text"],
            },
        ),
        types.Tool(
            name="list_voices",
            description=(
                "List available TTS voices. Filter by engine or language. "
                "Use language='Arabic' to see all Arabic voices."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "engine": {
                        "type": "string",
                        "description": "Filter by engine: 'vibevoice' or 'edge-tts'.",
                    },
                    "language": {
                        "type": "string",
                        "description": "Filter by language (e.g., 'Arabic', 'English').",
                    },
                },
            },
        ),
        types.Tool(
            name="list_engines",
            description="List available TTS engines and their capabilities.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    try:
        use_api = await api_available()

        if name == "generate_speech":
            if use_api:
                body = {
                    "text": arguments["text"],
                    "engine": arguments.get("engine", "edge-tts"),
                    "voice_id": arguments.get("voice_id", "ar-SA-HamedNeural"),
                    "output_format": arguments.get("output_format", "wav"),
                    "speed": float(arguments.get("speed", 1.0)),
                    "pitch": arguments.get("pitch", "+0Hz"),
                    "volume": arguments.get("volume", "+0%"),
                    "cfg_scale": float(arguments.get("cfg_scale", 1.5)),
                    "ddpm_steps": int(arguments.get("ddpm_steps", 5)),
                    "seed": int(arguments.get("seed", -1)),
                }
                data = await call_api("POST", "/api/tts/generate", body)
                # Download the audio file locally
                output_dir = Path(arguments.get("output_dir", str(OUTPUT_DIR)))
                output_dir.mkdir(parents=True, exist_ok=True)
                local_path = output_dir / data["filename"]

                import httpx
                async with httpx.AsyncClient(timeout=30) as client:
                    resp = await client.get(f"{API_BASE}{data['audio_url']}")
                    local_path.write_bytes(resp.content)

                data["audio_path"] = str(local_path)
                result = json.dumps(data, indent=2)
            else:
                data = await direct_generate(arguments)
                result = json.dumps(data, indent=2)

        elif name == "list_voices":
            if use_api:
                engine = arguments.get("engine", "")
                url = "/api/tts/voices"
                if engine:
                    url += f"?engine={engine}"
                voices = await call_api("GET", url)
                # Filter by language if specified
                lang = arguments.get("language", "").lower()
                if lang:
                    voices = [v for v in voices if lang in v["language"].lower()]
                result = json.dumps(voices, indent=2)
            else:
                voices = await direct_list_voices(arguments)
                result = json.dumps(voices, indent=2)

        elif name == "list_engines":
            if use_api:
                data = await call_api("GET", "/api/engines")
                result = json.dumps(data, indent=2)
            else:
                data = await direct_list_engines()
                result = json.dumps(data, indent=2)

        else:
            result = json.dumps({"error": f"Unknown tool: {name}"})

    except Exception as e:
        logger.exception("Tool '%s' failed: %s", name, e)
        result = json.dumps({"error": str(e)})

    return [types.TextContent(type="text", text=result)]


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
