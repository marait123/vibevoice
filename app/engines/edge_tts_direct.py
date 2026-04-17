"""Direct Edge TTS WebSocket client — no aiohttp dependency.

Implements the Edge TTS synthesis protocol using `websockets` + `httpx`.
Includes DRM token generation (Sec-MS-GEC) required by Edge TTS v7+.
"""

import asyncio
import hashlib
import logging
import secrets
import uuid
from datetime import datetime, timezone
from typing import Optional

import websockets

logger = logging.getLogger("vibevoice.engine.edge_tts_direct")

# ── Constants (from edge_tts.constants) ───────────────────────────────────────

TRUSTED_CLIENT_TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
CHROMIUM_FULL_VERSION = "143.0.3650.75"
CHROMIUM_MAJOR_VERSION = CHROMIUM_FULL_VERSION.split(".", maxsplit=1)[0]
SEC_MS_GEC_VERSION = f"1-{CHROMIUM_FULL_VERSION}"

BASE_URL = "speech.platform.bing.com/consumer/speech/synthesize/readaloud"
WSS_URL = f"wss://{BASE_URL}/edge/v1?TrustedClientToken={TRUSTED_CLIENT_TOKEN}"

AUDIO_BOUNDARY = b"Path:audio\r\n"
WIN_EPOCH = 11644473600
S_TO_NS = 1e9


# ── DRM Token (from edge_tts.drm, no aiohttp needed) ─────────────────────────

def _generate_sec_ms_gec() -> str:
    """Generate the Sec-MS-GEC authentication token."""
    ticks = datetime.now(timezone.utc).timestamp()
    ticks += WIN_EPOCH
    ticks -= ticks % 300
    ticks *= S_TO_NS / 100
    str_to_hash = f"{ticks:.0f}{TRUSTED_CLIENT_TOKEN}"
    return hashlib.sha256(str_to_hash.encode("ascii")).hexdigest().upper()


def _generate_muid() -> str:
    return secrets.token_hex(16).upper()


def _make_headers() -> dict:
    """Build full WebSocket headers with DRM."""
    sec_ms_gec = _generate_sec_ms_gec()
    muid = _generate_muid()
    return {
        "Pragma": "no-cache",
        "Cache-Control": "no-cache",
        "Origin": "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold",
        "User-Agent": (
            f"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            f" (KHTML, like Gecko) Chrome/{CHROMIUM_MAJOR_VERSION}.0.0.0"
            f" Safari/537.36 Edg/{CHROMIUM_MAJOR_VERSION}.0.0.0"
        ),
        "Accept-Encoding": "gzip, deflate, br, zstd",
        "Accept-Language": "en-US,en;q=0.9",
        "Sec-MS-GEC": sec_ms_gec,
        "Sec-MS-GEC-Version": SEC_MS_GEC_VERSION,
        "Cookie": f"muid={muid};",
    }


# ── SSML Builder ──────────────────────────────────────────────────────────────

def _build_ssml(text: str, voice: str, rate: str = "+0%",
                pitch: str = "+0Hz", volume: str = "+0%") -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="en-US">'
        f'<voice name="{voice}">'
        f'<prosody rate="{rate}" pitch="{pitch}" volume="{volume}">'
        f'{text}'
        '</prosody></voice></speak>'
    )


# ── Synthesize ────────────────────────────────────────────────────────────────

async def synthesize(text: str, voice: str, rate: str = "+0%",
                     pitch: str = "+0Hz", volume: str = "+0%") -> bytes:
    """Synthesize text to MP3 audio bytes using Edge TTS WebSocket API.

    Args:
        text: Text to synthesize.
        voice: Voice ID (e.g. "ar-SA-HamedNeural").
        rate: Speed adjustment (e.g. "+20%", "-10%").
        pitch: Pitch adjustment (e.g. "+5Hz", "-10Hz").
        volume: Volume adjustment (e.g. "+20%", "-10%").

    Returns:
        MP3 audio bytes.
    """
    connection_id = uuid.uuid4().hex
    sec_ms_gec = _generate_sec_ms_gec()
    url = (
        f"{WSS_URL}&ConnectionId={connection_id}"
        f"&Sec-MS-GEC={sec_ms_gec}"
        f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}"
    )
    headers = _make_headers()

    audio_chunks = []

    async with websockets.connect(
        url,
        additional_headers=headers,
        max_size=2**24,
        ping_interval=None,
    ) as ws:
        # 1. Send speech config
        date_str = datetime.now(timezone.utc).strftime(
            "%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)"
        )
        config_msg = (
            f"X-Timestamp:{date_str}\r\n"
            "Content-Type:application/json; charset=utf-8\r\n"
            "Path:speech.config\r\n\r\n"
            '{"context":{"synthesis":{"audio":{"metadataoptions":{'
            '"sentenceBoundaryEnabled":"false",'
            '"wordBoundaryEnabled":"false"},'
            '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}'
        )
        await ws.send(config_msg)

        # 2. Send SSML synthesis request
        ssml = _build_ssml(text, voice, rate, pitch, volume)
        request_id = uuid.uuid4().hex
        ssml_msg = (
            f"X-RequestId:{request_id}\r\n"
            "Content-Type:application/ssml+xml\r\n"
            f"X-Timestamp:{date_str}\r\n"
            "Path:ssml\r\n\r\n"
            f"{ssml}"
        )
        await ws.send(ssml_msg)

        # 3. Receive audio chunks
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=15)
            except asyncio.TimeoutError:
                break

            if isinstance(msg, bytes):
                # Extract audio data after the header section
                idx = msg.find(AUDIO_BOUNDARY)
                if idx >= 0:
                    audio_start = idx + len(AUDIO_BOUNDARY)
                    # Skip any remaining headers until empty line
                    sep = msg.find(b"\r\n", audio_start)
                    if sep >= 0:
                        audio_chunks.append(msg[sep + 2:])
                    else:
                        audio_chunks.append(msg[audio_start:])
            elif isinstance(msg, str):
                if "Path:turn.end" in msg:
                    break

    if not audio_chunks:
        raise RuntimeError("Edge TTS returned no audio data")

    return b"".join(audio_chunks)
