#!/usr/bin/env python3
"""Launch the VibeVoice TTS web application."""

import os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8765,
        reload=False,
        log_level="info",
    )
