# VibeVoice TTS

Text-to-speech generator using [Microsoft VibeVoice](https://github.com/microsoft/VibeVoice) — an open-source family of frontier voice AI models for expressive, long-form, multi-speaker audio synthesis.

## Features

- **Single-speaker TTS** — generate natural speech from plain text
- **Multi-speaker dialogue** — synthesize conversations with up to 4 distinct voices
- **Voice cloning** — use a reference audio sample to clone any voice
- **Streaming mode** — low-latency real-time generation with the 0.5B model
- **Multiple output formats** — WAV, MP3, OGG, Opus, AAC, raw PCM
- **Layered configuration** — YAML config file + CLI overrides + environment variables
- **Reproducible output** — seed control for deterministic generation

## Prerequisites

- **Python 3.9+**
- **CUDA-capable NVIDIA GPU** (strongly recommended; CPU works but is very slow)
  - ~8 GB VRAM for the Realtime-0.5B model
  - ~16 GB VRAM for the 1.5B model
- **ffmpeg** (required only for MP3/OGG/Opus/AAC output)

## Installation

```bash
# Clone or navigate to this directory
cd vibevoice

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

Model weights are downloaded automatically from Hugging Face on first run.

## Quick Start

```bash
# Generate speech with default voice (Carter)
python vibevoice_tts.py "Hello, welcome to VibeVoice!"

# Choose a different voice
python vibevoice_tts.py --voice Maya "This is Maya speaking."

# Output as MP3
python vibevoice_tts.py --voice Alice --format mp3 "MP3 output example."

# Read text from a file
python vibevoice_tts.py --input-file script.txt

# Pipe text from another command
echo "Piped input works too." | python vibevoice_tts.py
```

## Usage

```
python vibevoice_tts.py [OPTIONS] [TEXT ...]
```

### Input Options

| Flag | Description |
|------|-------------|
| `TEXT` | Text to synthesize (positional argument) |
| `-i, --input-file FILE` | Read text from a file |
| _(stdin)_ | Pipe text via stdin if no other input is given |

### Model Options

| Flag | Description | Default |
|------|-------------|---------|
| `--model PATH` | Hugging Face model ID or local path | `microsoft/VibeVoice-1.5B` |
| `--device {cuda,cpu,auto}` | Compute device | `auto` |
| `--dtype {bf16,fp16,fp32}` | Weight precision | `bf16` |

### Voice Options

| Flag | Description | Default |
|------|-------------|---------|
| `-v, --voice NAME` | Speaker voice name | `Carter` |
| `--multi-speakers NAME [NAME ...]` | Speakers for multi-speaker scripts | _(none)_ |
| `--reference-audio FILE` | WAV file for voice cloning | _(none)_ |

### Generation Options

| Flag | Description | Default |
|------|-------------|---------|
| `--cfg-scale N` | Classifier-Free Guidance (expressiveness) | `1.5` |
| `--temperature N` | Sampling temperature | `1.0` |
| `--top-p N` | Nucleus sampling threshold | `0.95` |
| `--seed N` | Random seed (-1 = random) | `-1` |
| `--max-tokens N` | Max generation tokens (-1 = model default) | `-1` |

### Output Options

| Flag | Description | Default |
|------|-------------|---------|
| `-o, --output-dir DIR` | Output directory | `./output` |
| `-f, --format FMT` | Audio format: wav, mp3, ogg, opus, aac, pcm | `wav` |
| `--sample-rate HZ` | Output sample rate | `24000` |
| `--output-file FILE` | Explicit output path (overrides dir + template) | _(auto)_ |

### Streaming Options

| Flag | Description | Default |
|------|-------------|---------|
| `--streaming` | Enable streaming (requires Realtime-0.5B) | `false` |
| `--chunk-size N` | Streaming chunk size in tokens | `256` |

### General Options

| Flag | Description |
|------|-------------|
| `--config FILE` | Path to YAML config file (default: `config.yaml`) |
| `--log-level LEVEL` | DEBUG, INFO, WARNING, or ERROR |
| `--list-voices` | Print built-in voices and exit |
| `--dry-run` | Show resolved settings without generating |

## Configuration

Settings are resolved in this priority order (highest wins):

1. **CLI arguments** — explicit flags on the command line
2. **Environment variables** — prefixed with `VIBEVOICE_` (e.g., `VIBEVOICE_VOICE=Maya`)
3. **Config file** — `config.yaml` (or custom path via `--config`)
4. **Built-in defaults**

### Config File

Edit `config.yaml` to set your preferred defaults. Every option is documented inline with comments. Example:

```yaml
model:
  path: "microsoft/VibeVoice-1.5B"
  device: "auto"
  dtype: "bf16"

voice:
  name: "Maya"

generation:
  cfg_scale: 1.5
  temperature: 1.0

output:
  directory: "./output"
  format: "wav"
```

### Environment Variables

Any setting can be overridden via environment variables:

| Variable | Maps to |
|----------|---------|
| `VIBEVOICE_MODEL_PATH` | `model.path` |
| `VIBEVOICE_DEVICE` | `model.device` |
| `VIBEVOICE_DTYPE` | `model.dtype` |
| `VIBEVOICE_VOICE` | `voice.name` |
| `VIBEVOICE_REFERENCE_AUDIO` | `voice.reference_audio` |
| `VIBEVOICE_CFG_SCALE` | `generation.cfg_scale` |
| `VIBEVOICE_TEMPERATURE` | `generation.temperature` |
| `VIBEVOICE_TOP_P` | `generation.top_p` |
| `VIBEVOICE_SEED` | `generation.seed` |
| `VIBEVOICE_MAX_TOKENS` | `generation.max_tokens` |
| `VIBEVOICE_OUTPUT_DIR` | `output.directory` |
| `VIBEVOICE_FORMAT` | `output.format` |
| `VIBEVOICE_SAMPLE_RATE` | `output.sample_rate` |
| `VIBEVOICE_FFMPEG` | Path to ffmpeg binary |
| `VIBEVOICE_LOG_LEVEL` | `logging.level` |

## Built-in Voices

| Voice | Description |
|-------|-------------|
| **Alice** | English, female — warm and clear |
| **Carter** | English, male — confident narrator |
| **Frank** | English, male — calm and steady |
| **Maya** | English, female — expressive and lively |
| **Mary** | English, female — soft, with ambient background |
| **Andrew** | English, male — neutral and professional |
| **Wayne** | English, male — experimental, deep tone |

Run `python vibevoice_tts.py --list-voices` to see this list in the terminal.

## Multi-Speaker Scripts

For dialogue generation, write a script file with `Speaker Name: text` on each line:

```text
Maya: Hey everyone, welcome to our first episode!
Carter: Oh man, this is exciting.
Maya: I've been looking forward to this for weeks.
Frank: Let's get started!
```

Then run:

```bash
python vibevoice_tts.py --input-file dialogue.txt --multi-speakers Maya Carter Frank
```

The model can handle up to 4 distinct speakers and generate up to ~90 minutes of audio in a single pass.

## Voice Cloning

Prepare a reference audio sample (30-60 seconds of clean speech):

```bash
# Convert to 24kHz mono WAV if needed
ffmpeg -i recording.m4a -ar 24000 -ac 1 reference.wav

# Generate with cloned voice
python vibevoice_tts.py --reference-audio reference.wav "This will sound like the reference."
```

## Streaming Mode

For low-latency output (~200-300ms to first audio), use the Realtime model:

```bash
python vibevoice_tts.py \
  --model microsoft/VibeVoice-Realtime-0.5B \
  --streaming \
  --voice Carter \
  "Real-time speech generation!"
```

Streaming writes audio chunks to disk as they are generated.

## Available Models

| Model | Parameters | Max Duration | Best For |
|-------|-----------|-------------|----------|
| `microsoft/VibeVoice-1.5B` | ~3B total | ~90 min | Long-form, multi-speaker |
| `microsoft/VibeVoice-Realtime-0.5B` | 0.5B | ~10 min | Real-time streaming, low latency |

## Examples

```bash
# Dry run: see all resolved settings
python vibevoice_tts.py --dry-run "test"

# Reproducible output with a fixed seed
python vibevoice_tts.py --seed 42 --voice Frank "Deterministic output."

# High expressiveness
python vibevoice_tts.py --cfg-scale 2.5 --voice Maya "Very expressive!"

# Quiet, natural tone
python vibevoice_tts.py --cfg-scale 1.0 --temperature 0.8 "Calm and natural."

# Save to a specific file
python vibevoice_tts.py --output-file presentation.mp3 --format mp3 "For my presentation."

# Debug logging
python vibevoice_tts.py --log-level DEBUG "Verbose output for troubleshooting."
```

## Troubleshooting

**"CUDA out of memory"** — Try `--dtype fp16` or use the smaller `--model microsoft/VibeVoice-Realtime-0.5B`. You can also set `--device cpu` for CPU-only inference (much slower).

**"ffmpeg not found"** — Install ffmpeg or set `VIBEVOICE_FFMPEG` to its path. Only needed for MP3/OGG/Opus/AAC output; WAV and PCM work without it.

**Model download fails** — Ensure you have internet access and enough disk space (~6 GB for the 1.5B model). Weights are cached in `~/.cache/huggingface/`.

## License

This tool is provided as-is. Microsoft VibeVoice is released under the [MIT License](https://github.com/microsoft/VibeVoice/blob/main/LICENSE). Note that VibeVoice is intended for research and development purposes — review Microsoft's usage guidelines before commercial deployment.
