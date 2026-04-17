#!/usr/bin/env python3
"""
VibeVoice TTS — Text-to-Speech Generator using Microsoft VibeVoice
═══════════════════════════════════════════════════════════════════════

A configurable CLI tool for generating high-quality speech audio from text
using Microsoft's VibeVoice Realtime-0.5B model.

Features:
  - Multiple built-in voice presets (English, German, French, Italian, etc.)
  - Multiple output formats (WAV, MP3, OGG, Opus, AAC)
  - YAML config file + CLI overrides + environment variables
  - Reproducible output via seed control
  - Configurable CFG scale for expressiveness control
  - Diffusion inference step control for quality/speed tradeoff

Usage:
  # Basic: generate speech from inline text
  python vibevoice_tts.py "Hello, this is a test."

  # From a file
  python vibevoice_tts.py --input-file script.txt

  # Choose a voice and format
  python vibevoice_tts.py --voice en-Emma_woman --format mp3 "Welcome!"

  # Custom config file
  python vibevoice_tts.py --config my_config.yaml "Use custom settings."

  # List available voices
  python vibevoice_tts.py --list-voices

See README.md for full documentation.
"""

import argparse
import copy
import hashlib
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.yaml"

# Directory containing .pt voice preset files (shipped with the VibeVoice repo)
VOICES_DIR = SCRIPT_DIR / "repo" / "demo" / "voices" / "streaming_model"

SUPPORTED_FORMATS = ["wav", "mp3", "ogg", "opus", "aac", "pcm"]

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


# ═══════════════════════════════════════════════════════════════════════════════
# Voice Discovery
# ═══════════════════════════════════════════════════════════════════════════════

def discover_voices(voices_dir: Path) -> dict:
    """Scan a directory for .pt voice preset files.

    Voice presets are pre-computed KV cache states that encode a speaker's
    characteristics. Each .pt file maps to one voice.

    Args:
        voices_dir: Directory to scan (searched recursively).

    Returns:
        Dict mapping lowercase voice name -> absolute file path.
    """
    presets = {}
    if not voices_dir.exists():
        return presets
    for pt_file in sorted(voices_dir.rglob("*.pt")):
        name = pt_file.stem.lower()
        presets[name] = str(pt_file.resolve())
    return presets


def resolve_voice_path(voice_name: str, voices: dict) -> str:
    """Resolve a voice name to a .pt file path.

    Tries exact match first, then partial/substring match. Falls back to
    the first available voice if no match is found.

    Args:
        voice_name: User-specified voice name (case-insensitive).
        voices: Dict from discover_voices().

    Returns:
        Absolute path to the .pt voice preset file.

    Raises:
        SystemExit: If no voices are available at all.
    """
    if not voices:
        print("Error: No voice presets found. Ensure the repo/demo/voices/ "
              "directory exists.", file=sys.stderr)
        sys.exit(1)

    key = voice_name.lower()

    # Exact match
    if key in voices:
        return voices[key]

    # Partial match (e.g., "carter" matches "en-carter_man")
    matches = [
        (name, path) for name, path in voices.items()
        if key in name or name in key
    ]
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        print(f"Warning: Multiple voices match '{voice_name}': "
              f"{[m[0] for m in matches]}. Using first match.", file=sys.stderr)
        return matches[0][1]

    # No match — use default
    default = list(voices.values())[0]
    default_name = list(voices.keys())[0]
    print(f"Warning: Voice '{voice_name}' not found. Using '{default_name}'.",
          file=sys.stderr)
    return default


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: Path) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary. Returns empty dict if file not found.
    """
    if not config_path.exists():
        logging.warning("Config file not found at %s, using defaults.", config_path)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_nested(d: dict, *keys, default=None):
    """Safely retrieve a nested dictionary value.

    Args:
        d: The dictionary to traverse.
        *keys: Sequence of keys forming the path.
        default: Value returned if any key is missing.

    Returns:
        The value at the nested path, or *default*.
    """
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
    return d


def resolve_env(name: str, fallback=None):
    """Read a VIBEVOICE_ prefixed environment variable.

    Args:
        name: Config key name (e.g. "model_path" -> env var VIBEVOICE_MODEL_PATH).
        fallback: Value if the variable is not set.

    Returns:
        The environment variable value, or *fallback*.
    """
    return os.environ.get(f"VIBEVOICE_{name.upper()}", fallback)


def build_settings(args: argparse.Namespace, config: dict) -> dict:
    """Merge CLI arguments, config file values, and environment variables.

    Priority order (highest to lowest):
      1. CLI arguments (explicit flags)
      2. Environment variables (VIBEVOICE_*)
      3. Config file (config.yaml)
      4. Built-in defaults

    Args:
        args: Parsed CLI arguments.
        config: Loaded YAML config dictionary.

    Returns:
        Flat settings dictionary ready for use.
    """
    def pick(cli_val, env_name: str, *config_keys, default=None):
        """Return the first non-None value in priority order."""
        if cli_val is not None:
            return cli_val
        env = resolve_env(env_name)
        if env is not None:
            return env
        cfg = get_nested(config, *config_keys)
        if cfg is not None:
            return cfg
        return default

    # Resolve local model path if it exists, otherwise use HuggingFace ID
    default_model = str(SCRIPT_DIR / "models" / "VibeVoice-Realtime-0.5B")
    if not Path(default_model).exists():
        default_model = "microsoft/VibeVoice-Realtime-0.5B"

    settings = {
        # Model
        "model_path":      pick(args.model, "MODEL_PATH", "model", "path",
                                default=default_model),
        "device":          pick(args.device, "DEVICE", "model", "device",
                                default="auto"),
        "dtype":           pick(args.dtype, "DTYPE", "model", "dtype",
                                default="bf16"),
        # Voice
        "voice":           pick(args.voice, "VOICE", "voice", "name",
                                default="en-Carter_man"),
        # Generation
        "cfg_scale":       float(pick(args.cfg_scale, "CFG_SCALE",
                                      "generation", "cfg_scale", default=1.5)),
        "seed":            int(pick(args.seed, "SEED",
                                    "generation", "seed", default=-1)),
        "ddpm_steps":      int(pick(args.ddpm_steps, "DDPM_STEPS",
                                    "generation", "ddpm_steps", default=5)),
        # Output
        "output_dir":      pick(args.output_dir, "OUTPUT_DIR",
                                "output", "directory", default="./output"),
        "format":          pick(args.format, "FORMAT",
                                "output", "format", default="wav"),
        "sample_rate":     int(pick(args.sample_rate, "SAMPLE_RATE",
                                    "output", "sample_rate", default=24000)),
        "filename_template": get_nested(config, "output", "filename_template",
                                        default="vibevoice_{voice}_{timestamp}.{format}"),
        # Logging
        "log_level":       pick(args.log_level, "LOG_LEVEL",
                                "logging", "level", default="INFO"),
        "log_file":        get_nested(config, "logging", "file", default=""),
    }

    return settings


# ═══════════════════════════════════════════════════════════════════════════════
# Logging Setup
# ═══════════════════════════════════════════════════════════════════════════════

def setup_logging(level: str, log_file: str = "") -> logging.Logger:
    """Configure application logging.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to a log file. Empty string = console only.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger("vibevoice")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(console)

    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(fh)

    return logger


# ═══════════════════════════════════════════════════════════════════════════════
# Device & Model Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def resolve_device(device_str: str) -> str:
    """Determine the torch device to use.

    Args:
        device_str: "cuda", "cpu", or "auto".

    Returns:
        Resolved device string ("cuda", "mps", or "cpu").
    """
    import torch

    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_str


def load_model_and_processor(model_path: str, device: str, dtype_str: str,
                              ddpm_steps: int, logger: logging.Logger):
    """Load the VibeVoice Realtime model and processor.

    Uses the VibeVoice-specific classes from the vibevoice package.
    The model uses a diffusion head that requires DDPM inference steps
    to be configured after loading.

    Args:
        model_path: HuggingFace model ID or local path to model directory.
        device: Target device ("cuda", "mps", or "cpu").
        dtype_str: Precision string ("bf16", "fp16", "fp32").
        ddpm_steps: Number of DDPM inference steps (fewer = faster, more = higher quality).
        logger: Logger instance.

    Returns:
        Tuple of (model, processor).
    """
    import torch
    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_streaming_processor import (
        VibeVoiceStreamingProcessor,
    )

    # Map dtype string to torch dtype
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }

    # MPS and CPU require float32; CUDA can use bfloat16
    if device in ("mps", "cpu"):
        load_dtype = torch.float32
        attn_impl = "sdpa"
    else:
        load_dtype = dtype_map.get(dtype_str, torch.bfloat16)
        attn_impl = "flash_attention_2"

    logger.info("Loading model from '%s' on %s (dtype=%s, attn=%s)...",
                model_path, device, load_dtype, attn_impl)

    processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)

    # Load model with appropriate device mapping
    try:
        if device == "mps":
            model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path, torch_dtype=load_dtype,
                attn_implementation=attn_impl, device_map=None,
            )
            model.to("mps")
        else:
            model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path, torch_dtype=load_dtype,
                device_map=device, attn_implementation=attn_impl,
            )
    except Exception as e:
        if attn_impl == "flash_attention_2":
            logger.warning("flash_attention_2 failed (%s), falling back to sdpa. "
                           "Audio quality may differ slightly.", e)
            if device == "mps":
                model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    model_path, torch_dtype=load_dtype,
                    attn_implementation="sdpa", device_map=None,
                )
                model.to("mps")
            else:
                model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    model_path, torch_dtype=load_dtype,
                    device_map=device, attn_implementation="sdpa",
                )
        else:
            raise

    model.eval()
    model.set_ddpm_inference_steps(num_steps=ddpm_steps)

    logger.info("Model loaded (DDPM steps=%d).", ddpm_steps)
    return model, processor


# ═══════════════════════════════════════════════════════════════════════════════
# Text Input Handling
# ═══════════════════════════════════════════════════════════════════════════════

def read_input_text(args: argparse.Namespace) -> str:
    """Retrieve the input text from CLI args, a file, or stdin.

    Priority:
      1. --input-file flag  (reads entire file)
      2. Positional text argument
      3. stdin (if piped)

    Args:
        args: Parsed CLI arguments.

    Returns:
        The text string to synthesize.

    Raises:
        SystemExit: If no input text is provided.
    """
    if args.input_file:
        path = Path(args.input_file)
        if not path.exists():
            print(f"Error: Input file not found: {path}", file=sys.stderr)
            sys.exit(1)
        return path.read_text(encoding="utf-8").strip()

    if args.text:
        return " ".join(args.text)

    if not sys.stdin.isatty():
        return sys.stdin.read().strip()

    print("Error: No input text provided. Pass text as an argument, use --input-file,",
          "or pipe text via stdin.", file=sys.stderr)
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# Output Path Generation
# ═══════════════════════════════════════════════════════════════════════════════

def build_output_path(settings: dict, text: str) -> Path:
    """Generate the output file path from the filename template.

    Args:
        settings: Resolved settings dictionary.
        text: Input text (used for the {hash} placeholder).

    Returns:
        Full Path to the output audio file.
    """
    out_dir = Path(settings["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    text_hash = hashlib.sha256(text.encode()).hexdigest()[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    voice_label = Path(settings["voice"]).stem  # strip path, keep name

    filename = settings["filename_template"].format(
        voice=voice_label,
        timestamp=timestamp,
        format=settings["format"],
        hash=text_hash,
    )

    return out_dir / filename


# ═══════════════════════════════════════════════════════════════════════════════
# Core TTS Generation
# ═══════════════════════════════════════════════════════════════════════════════

def generate_speech(model, processor, text: str, voice_path: str,
                    settings: dict, logger: logging.Logger):
    """Run VibeVoice inference to produce audio from text.

    The VibeVoice generation pipeline:
      1. Load the voice preset (.pt file containing pre-computed KV cache)
      2. Process text input with the cached voice prompt
      3. Run model.generate() which uses the LLM + diffusion head
      4. Extract audio waveform from the output

    Args:
        model: Loaded VibeVoiceStreamingForConditionalGenerationInference.
        processor: Loaded VibeVoiceStreamingProcessor.
        text: The input text to synthesize.
        voice_path: Path to the .pt voice preset file.
        settings: Resolved settings dictionary.
        logger: Logger instance.

    Returns:
        Audio tensor (to be saved via processor.save_audio).
    """
    import torch

    device = resolve_device(settings["device"])
    seed = settings["seed"]
    if seed >= 0:
        torch.manual_seed(seed)
        logger.info("Random seed set to %d.", seed)

    # Clean up smart quotes and special characters in the text
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')

    # Step 1: Load voice preset (pre-computed KV cache states)
    logger.info("Loading voice preset: %s", voice_path)
    all_prefilled_outputs = torch.load(
        voice_path, map_location=device, weights_only=False
    )

    # Step 2: Process text input with the cached voice prompt
    logger.info("Processing input text (%d chars)...", len(text))
    inputs = processor.process_input_with_cached_prompt(
        text=text,
        cached_prompt=all_prefilled_outputs,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    # Move all tensors to the target device
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(device)

    # Step 3: Generate audio via the LLM + diffusion head pipeline
    cfg_scale = settings["cfg_scale"]
    logger.info("Generating speech (cfg_scale=%.2f)...", cfg_scale)
    start_time = time.time()

    outputs = model.generate(
        **inputs,
        max_new_tokens=None,
        cfg_scale=cfg_scale,
        tokenizer=processor.tokenizer,
        generation_config={"do_sample": False},
        verbose=True,
        all_prefilled_outputs=copy.deepcopy(all_prefilled_outputs),
    )

    elapsed = time.time() - start_time

    # Step 4: Extract audio from the generation output
    if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
        logger.error("Model produced no audio output.")
        sys.exit(1)

    audio = outputs.speech_outputs[0]

    # Log generation stats
    audio_samples = audio.shape[-1] if len(audio.shape) > 0 else len(audio)
    audio_duration = audio_samples / settings["sample_rate"]
    rtf = elapsed / audio_duration if audio_duration > 0 else float("inf")

    logger.info("Generation completed in %.2fs.", elapsed)
    logger.info("Audio duration: %.2fs (RTF: %.2fx).", audio_duration, rtf)

    return audio


# ═══════════════════════════════════════════════════════════════════════════════
# Audio Output
# ═══════════════════════════════════════════════════════════════════════════════

def save_audio_output(audio, processor, output_path: Path, settings: dict,
                      logger: logging.Logger):
    """Write the generated audio to disk in the requested format.

    For WAV output, uses the VibeVoice processor's built-in save method.
    For compressed formats (MP3, OGG, etc.), first saves as WAV then
    converts via ffmpeg.

    Args:
        audio: Audio tensor from model generation.
        processor: VibeVoiceStreamingProcessor (has save_audio method).
        output_path: Destination file path.
        settings: Resolved settings dictionary.
        logger: Logger instance.
    """
    fmt = settings["format"].lower()

    if fmt == "wav":
        # Use the processor's native save — handles normalization and sample rate
        processor.save_audio(audio, output_path=str(output_path))
        logger.info("Saved WAV: %s", output_path)

    elif fmt == "pcm":
        # Raw 16-bit PCM: save WAV first, then extract raw samples
        import numpy as np
        import tempfile
        tmp_wav = Path(tempfile.mktemp(suffix=".wav"))
        processor.save_audio(audio, output_path=str(tmp_wav))

        import soundfile as sf
        data, _ = sf.read(str(tmp_wav))
        pcm = (data * 32767).astype(np.int16)
        pcm.tofile(str(output_path))
        tmp_wav.unlink(missing_ok=True)
        logger.info("Saved PCM: %s", output_path)

    else:
        # For MP3, OGG, Opus, AAC: save temp WAV then convert via ffmpeg
        import subprocess
        import tempfile

        tmp_wav = Path(tempfile.mktemp(suffix=".wav"))
        processor.save_audio(audio, output_path=str(tmp_wav))

        ffmpeg_bin = os.environ.get("VIBEVOICE_FFMPEG", "ffmpeg")
        cmd = [ffmpeg_bin, "-y", "-i", str(tmp_wav)]

        if fmt == "mp3":
            cmd += ["-codec:a", "libmp3lame", "-q:a", "2"]
        elif fmt == "ogg":
            cmd += ["-codec:a", "libvorbis", "-q:a", "6"]
        elif fmt == "opus":
            cmd += ["-codec:a", "libopus", "-b:a", "128k"]
        elif fmt == "aac":
            cmd += ["-codec:a", "aac", "-b:a", "192k"]

        cmd.append(str(output_path))

        logger.debug("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        tmp_wav.unlink(missing_ok=True)

        if result.returncode != 0:
            logger.error("ffmpeg failed: %s", result.stderr)
            sys.exit(1)

        logger.info("Saved %s: %s", fmt.upper(), output_path)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Argument Parser
# ═══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with all supported options.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        prog="vibevoice_tts",
        description="Generate speech audio from text using Microsoft VibeVoice.",
        epilog="See README.md for full documentation and examples.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Input ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "text",
        nargs="*",
        default=None,
        help="Text to synthesize. Can also be provided via --input-file or stdin.",
    )
    parser.add_argument(
        "-i", "--input-file",
        metavar="FILE",
        help="Read input text from a file.",
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model_group = parser.add_argument_group("Model options")
    model_group.add_argument(
        "--model",
        metavar="PATH",
        help="HuggingFace model ID or local model path "
             "(default: ./models/VibeVoice-Realtime-0.5B or microsoft/VibeVoice-Realtime-0.5B).",
    )
    model_group.add_argument(
        "--device",
        choices=["cuda", "cpu", "mps", "auto"],
        help="Compute device (default: auto — picks CUDA > MPS > CPU).",
    )
    model_group.add_argument(
        "--dtype",
        choices=["bf16", "fp16", "fp32"],
        help="Model weight precision. bf16 for CUDA Ampere+, fp32 for CPU/MPS (default: bf16).",
    )

    # ── Voice ─────────────────────────────────────────────────────────────
    voice_group = parser.add_argument_group("Voice options")
    voice_group.add_argument(
        "-v", "--voice",
        metavar="NAME",
        help="Voice preset name (e.g., en-Carter_man, en-Emma_woman). "
             "Use --list-voices to see all available. (default: en-Carter_man).",
    )
    voice_group.add_argument(
        "--voices-dir",
        metavar="DIR",
        help="Custom directory containing .pt voice preset files.",
    )

    # ── Generation ────────────────────────────────────────────────────────
    gen_group = parser.add_argument_group("Generation options")
    gen_group.add_argument(
        "--cfg-scale",
        type=float,
        metavar="N",
        help="Classifier-Free Guidance scale (default: 1.5). "
             "Lower (1.0) = natural, higher (2.0+) = more expressive.",
    )
    gen_group.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help="Random seed for reproducibility. -1 = random (default: -1).",
    )
    gen_group.add_argument(
        "--ddpm-steps",
        type=int,
        metavar="N",
        help="DDPM diffusion inference steps (default: 5). "
             "More steps = higher quality but slower. Range: 1-20.",
    )

    # ── Output ────────────────────────────────────────────────────────────
    out_group = parser.add_argument_group("Output options")
    out_group.add_argument(
        "-o", "--output-dir",
        metavar="DIR",
        help="Output directory (default: ./output).",
    )
    out_group.add_argument(
        "-f", "--format",
        choices=SUPPORTED_FORMATS,
        help="Audio format (default: wav). MP3/OGG/Opus/AAC require ffmpeg.",
    )
    out_group.add_argument(
        "--sample-rate",
        type=int,
        metavar="HZ",
        help="Output sample rate in Hz (default: 24000).",
    )
    out_group.add_argument(
        "--output-file",
        metavar="FILE",
        help="Explicit output file path (overrides directory + template).",
    )

    # ── General ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--config",
        metavar="FILE",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"Path to config YAML file (default: {DEFAULT_CONFIG_PATH.name}).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List all available voice presets and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show resolved settings without running generation.",
    )

    return parser


# ═══════════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════════

def validate_settings(settings: dict, logger: logging.Logger):
    """Check that the resolved settings are valid before running inference.

    Args:
        settings: Resolved settings dictionary.
        logger: Logger instance.

    Raises:
        SystemExit: On invalid configuration.
    """
    fmt = settings["format"]
    if fmt not in SUPPORTED_FORMATS:
        logger.error("Unsupported format '%s'. Choose from: %s",
                      fmt, ", ".join(SUPPORTED_FORMATS))
        sys.exit(1)

    if settings["cfg_scale"] <= 0:
        logger.error("cfg_scale must be positive, got %s.", settings["cfg_scale"])
        sys.exit(1)

    ddpm = settings["ddpm_steps"]
    if not (1 <= ddpm <= 20):
        logger.error("ddpm_steps must be 1-20, got %s.", ddpm)
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# Pretty Printing
# ═══════════════════════════════════════════════════════════════════════════════

def print_voices(voices: dict):
    """Print a formatted table of discovered voice presets.

    Args:
        voices: Dict mapping voice name -> file path.
    """
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="Available Voice Presets")
        table.add_column("Voice Name", style="cyan bold")
        table.add_column("Language", style="green")
        table.add_column("File", style="dim")
        for name, path in sorted(voices.items()):
            # Infer language from prefix (e.g., "en-Carter_man" -> "English")
            lang_map = {
                "en": "English", "de": "German", "fr": "French",
                "it": "Italian", "jp": "Japanese", "kr": "Korean",
                "in": "Indian English", "nl": "Dutch", "pl": "Polish",
                "pt": "Portuguese", "sp": "Spanish", "zh": "Chinese",
            }
            prefix = name.split("-")[0] if "-" in name else "?"
            lang = lang_map.get(prefix, prefix)
            table.add_row(name, lang, Path(path).name)
        console.print(table)
    except ImportError:
        print("\nAvailable Voice Presets")
        print("=" * 60)
        for name, path in sorted(voices.items()):
            print(f"  {name:<30} {Path(path).name}")
        print()


def print_settings(settings: dict):
    """Print the resolved settings for a dry-run."""
    try:
        from rich.console import Console
        from rich.panel import Panel

        console = Console()
        lines = []
        for k, v in sorted(settings.items()):
            lines.append(f"  [cyan]{k}[/cyan]: {v}")
        console.print(Panel("\n".join(lines), title="Resolved Settings"))
    except ImportError:
        print("\nResolved Settings")
        print("=" * 50)
        for k, v in sorted(settings.items()):
            print(f"  {k}: {v}")
        print()


# ═══════════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Parse arguments, load configuration, and run TTS generation."""
    parser = build_parser()
    args = parser.parse_args()

    # ── Discover available voices ─────────────────────────────────────────
    voices_dir = Path(args.voices_dir) if hasattr(args, "voices_dir") and args.voices_dir else VOICES_DIR
    voices = discover_voices(voices_dir)

    # ── List voices shortcut ──────────────────────────────────────────────
    if args.list_voices:
        print_voices(voices)
        sys.exit(0)

    # ── Load config & merge settings ──────────────────────────────────────
    config = load_config(Path(args.config))
    settings = build_settings(args, config)

    # ── Set up logging ────────────────────────────────────────────────────
    logger = setup_logging(settings["log_level"], settings["log_file"])

    # ── Dry run ───────────────────────────────────────────────────────────
    if args.dry_run:
        print_settings(settings)
        sys.exit(0)

    # ── Read input text ───────────────────────────────────────────────────
    text = read_input_text(args)
    if not text:
        logger.error("Input text is empty.")
        sys.exit(1)

    logger.info("Input text: %d characters.", len(text))
    logger.debug("Text preview: %.200s...", text)

    # ── Validate ──────────────────────────────────────────────────────────
    validate_settings(settings, logger)

    # ── Resolve voice ─────────────────────────────────────────────────────
    voice_path = resolve_voice_path(settings["voice"], voices)
    logger.info("Voice: %s -> %s", settings["voice"], Path(voice_path).name)

    # ── Resolve output path ───────────────────────────────────────────────
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path = build_output_path(settings, text)

    logger.info("Output: %s", output_path)

    # ── Load model ────────────────────────────────────────────────────────
    device = resolve_device(settings["device"])
    model, processor = load_model_and_processor(
        settings["model_path"], device, settings["dtype"],
        settings["ddpm_steps"], logger,
    )

    # ── Generate ──────────────────────────────────────────────────────────
    audio = generate_speech(model, processor, text, voice_path, settings, logger)

    # ── Save output ───────────────────────────────────────────────────────
    save_audio_output(audio, processor, output_path, settings, logger)

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"\nOutput saved to: {output_path}")


if __name__ == "__main__":
    main()
