"""Audio post-processing effects engine.

Adapted from VoiceBox (MIT license) — uses Spotify's pedalboard library.

8 effect types + 4 built-in presets.
"""

import numpy as np
from typing import Any, Dict, List, Optional

from pedalboard import (
    Pedalboard, Chorus, Reverb, Compressor, Gain,
    HighpassFilter, LowpassFilter, Delay, PitchShift,
)

EFFECT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "chorus": {
        "cls": Chorus, "label": "Chorus / Flanger",
        "description": "Modulated delay for flanging or chorus effects.",
        "params": {
            "rate_hz": {"default": 1.0, "min": 0.01, "max": 20.0, "step": 0.01},
            "depth": {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
            "feedback": {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.01},
            "centre_delay_ms": {"default": 7.0, "min": 0.5, "max": 50.0, "step": 0.1},
            "mix": {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
        },
    },
    "reverb": {
        "cls": Reverb, "label": "Reverb",
        "description": "Room reverb simulation.",
        "params": {
            "room_size": {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
            "damping": {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
            "wet_level": {"default": 0.33, "min": 0.0, "max": 1.0, "step": 0.01},
            "dry_level": {"default": 0.67, "min": 0.0, "max": 1.0, "step": 0.01},
            "width": {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
        },
    },
    "delay": {
        "cls": Delay, "label": "Delay / Echo",
        "description": "Echo / delay line effect.",
        "params": {
            "delay_seconds": {"default": 0.3, "min": 0.01, "max": 2.0, "step": 0.01},
            "feedback": {"default": 0.3, "min": 0.0, "max": 0.95, "step": 0.01},
            "mix": {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01},
        },
    },
    "compressor": {
        "cls": Compressor, "label": "Compressor",
        "description": "Dynamic range compression.",
        "params": {
            "threshold_db": {"default": -20.0, "min": -60.0, "max": 0.0, "step": 0.5},
            "ratio": {"default": 4.0, "min": 1.0, "max": 20.0, "step": 0.1},
            "attack_ms": {"default": 10.0, "min": 0.1, "max": 100.0, "step": 0.1},
            "release_ms": {"default": 100.0, "min": 10.0, "max": 1000.0, "step": 1.0},
        },
    },
    "gain": {
        "cls": Gain, "label": "Gain",
        "description": "Volume adjustment in decibels.",
        "params": {
            "gain_db": {"default": 0.0, "min": -30.0, "max": 30.0, "step": 0.5},
        },
    },
    "highpass": {
        "cls": HighpassFilter, "label": "High-Pass Filter",
        "description": "Removes low frequencies below cutoff.",
        "params": {
            "cutoff_frequency_hz": {"default": 200.0, "min": 20.0, "max": 5000.0, "step": 10.0},
        },
    },
    "lowpass": {
        "cls": LowpassFilter, "label": "Low-Pass Filter",
        "description": "Removes high frequencies above cutoff.",
        "params": {
            "cutoff_frequency_hz": {"default": 5000.0, "min": 200.0, "max": 20000.0, "step": 10.0},
        },
    },
    "pitch_shift": {
        "cls": PitchShift, "label": "Pitch Shift",
        "description": "Shift pitch by semitones.",
        "params": {
            "semitones": {"default": 0.0, "min": -12.0, "max": 12.0, "step": 0.5},
        },
    },
}

BUILT_IN_PRESETS = {
    "robotic": {
        "label": "Robotic",
        "chain": [{"type": "chorus", "enabled": True, "params": {
            "rate_hz": 0.2, "depth": 1.0, "feedback": 0.35, "centre_delay_ms": 3.0, "mix": 0.6,
        }}],
    },
    "radio": {
        "label": "Radio",
        "chain": [
            {"type": "highpass", "enabled": True, "params": {"cutoff_frequency_hz": 300.0}},
            {"type": "lowpass", "enabled": True, "params": {"cutoff_frequency_hz": 3500.0}},
            {"type": "compressor", "enabled": True, "params": {
                "threshold_db": -15.0, "ratio": 6.0, "attack_ms": 5.0, "release_ms": 50.0,
            }},
            {"type": "gain", "enabled": True, "params": {"gain_db": 3.0}},
        ],
    },
    "echo_chamber": {
        "label": "Echo Chamber",
        "chain": [
            {"type": "reverb", "enabled": True, "params": {
                "room_size": 0.85, "damping": 0.3, "wet_level": 0.5, "dry_level": 0.5, "width": 1.0,
            }},
            {"type": "delay", "enabled": True, "params": {
                "delay_seconds": 0.35, "feedback": 0.45, "mix": 0.35,
            }},
        ],
    },
    "deep_voice": {
        "label": "Deep Voice",
        "chain": [
            {"type": "pitch_shift", "enabled": True, "params": {"semitones": -3.0}},
            {"type": "lowpass", "enabled": True, "params": {"cutoff_frequency_hz": 4000.0}},
            {"type": "compressor", "enabled": True, "params": {
                "threshold_db": -18.0, "ratio": 3.0, "attack_ms": 10.0, "release_ms": 100.0,
            }},
        ],
    },
}


def get_effects_catalog() -> dict:
    """Return the full effects catalog for the frontend."""
    catalog = {}
    for etype, info in EFFECT_REGISTRY.items():
        catalog[etype] = {
            "label": info["label"],
            "description": info["description"],
            "params": info["params"],
        }
    return catalog


def apply_effects(audio: np.ndarray, sample_rate: int,
                  effects_chain: List[Dict[str, Any]]) -> np.ndarray:
    """Apply an effects chain to audio data.

    Args:
        audio: 1D numpy float32 array.
        sample_rate: Audio sample rate.
        effects_chain: List of {"type": str, "enabled": bool, "params": dict}.

    Returns:
        Processed audio array.
    """
    board = Pedalboard()

    for effect in effects_chain:
        if not effect.get("enabled", True):
            continue
        etype = effect["type"]
        params = effect.get("params", {})

        if etype not in EFFECT_REGISTRY:
            continue

        cls = EFFECT_REGISTRY[etype]["cls"]
        board.append(cls(**params))

    if len(board) == 0:
        return audio

    # Pedalboard expects (channels, samples) shape
    if audio.ndim == 1:
        audio_2d = audio.reshape(1, -1)
    else:
        audio_2d = audio

    processed = board(audio_2d, sample_rate)

    if audio.ndim == 1:
        return processed.squeeze()
    return processed
