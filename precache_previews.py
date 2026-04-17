#!/usr/bin/env python3
"""Pre-generate preview audio for all Edge-TTS voices.

Run this once to cache all voice previews so they play instantly in the web UI.
Usage: python precache_previews.py
"""

import asyncio
import os
import re
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.engines.edge_tts_direct import synthesize
from app.preview_texts import get_preview_text

VOICE_LIST_URL = (
    "https://speech.platform.bing.com/consumer/speech/synthesize/"
    "readaloud/voices/list?trustedclienttoken="
    "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
)
PREVIEW_DIR = Path(__file__).resolve().parent / "output" / "previews"


async def generate_preview(voice_id: str, engine: str = "edge-tts") -> bool:
    """Generate a single preview, return True if successful."""
    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', voice_id)
    cache_file = PREVIEW_DIR / f"preview_{engine}_{safe_id}.mp3"

    if cache_file.exists() and cache_file.stat().st_size > 0:
        return True  # Already cached

    text = get_preview_text(voice_id)
    try:
        audio = await synthesize(text=text, voice=voice_id)
        cache_file.write_bytes(audio)
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


async def main():
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch all voices
    print("Fetching voice list...")
    resp = httpx.get(VOICE_LIST_URL, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    if resp.status_code != 200:
        print(f"Failed to fetch voices: HTTP {resp.status_code}")
        sys.exit(1)

    voices = resp.json()
    print(f"Found {len(voices)} voices.\n")

    # Count existing cached previews
    existing = len(list(PREVIEW_DIR.glob("preview_edge-tts_*.mp3")))
    print(f"Already cached: {existing}")
    print(f"Remaining: {len(voices) - existing}\n")

    success = 0
    failed = 0
    skipped = 0
    start = time.time()

    for i, v in enumerate(voices, 1):
        voice_id = v.get("ShortName", "")
        locale = v.get("Locale", "")
        gender = v.get("Gender", "")

        safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', voice_id)
        cache_file = PREVIEW_DIR / f"preview_edge-tts_{safe_id}.mp3"

        if cache_file.exists() and cache_file.stat().st_size > 0:
            skipped += 1
            continue

        print(f"[{i}/{len(voices)}] {voice_id} ({locale}, {gender})...", end=" ", flush=True)

        ok = await generate_preview(voice_id)
        if ok:
            size = cache_file.stat().st_size
            print(f"OK ({size} bytes)")
            success += 1
        else:
            failed += 1

        # Small delay to avoid rate limiting
        await asyncio.sleep(0.2)

    elapsed = time.time() - start
    total_cached = len(list(PREVIEW_DIR.glob("preview_edge-tts_*.mp3")))
    print(f"\nDone in {elapsed:.1f}s!")
    print(f"  Generated: {success}")
    print(f"  Skipped (already cached): {skipped}")
    print(f"  Failed: {failed}")
    print(f"  Total cached: {total_cached}/{len(voices)}")


if __name__ == "__main__":
    asyncio.run(main())
