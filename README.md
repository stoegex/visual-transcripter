# Visual Transcripter

Desktop GUI tool that parses Premiere Pro FCP7 XMEML exports, extracts video clip segments via FFmpeg, and analyzes each clip visually using AI vision models. Outputs structured JSON for automatic story cutting.

## Features

- **Parse FCP7 XMEML** — handles mixed timebases (25/100fps), Time Remap effects, URI-encoded paths
- **Two AI backends:**
  - **Gemini Flash 2.5** (cloud) — full video + audio analysis, detects `vo_space`, camera movement
  - **Qwen2.5-VL 7B** (local) — runs fully offline via HuggingFace Transformers + CUDA
- **3 quality presets:** `speed` (1 frame, 448px), `balanced` (2 frames, 560px), `quality` (2 frames, 672px)
- **GPU-accelerated** — NVENC/AMF/QSV encoding, Flash Attention (SDPA), CUDA inference
- **Smart caching** — SHA-256 keyed on source + frame range + backend + preset
- **customtkinter GUI** — file picker, backend/preset dropdowns, live progress, elapsed timer

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Or double-click `start.bat`.

### Requirements

- Python 3.11+
- FFmpeg in PATH
- NVIDIA GPU with CUDA (for Qwen backend)
- [Qwen2.5-VL model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) — auto-downloaded on first run (~16 GB)
- Google API key (for Gemini backend) — free tier available at [aistudio.google.com](https://aistudio.google.com)

## Usage

1. Export timeline from Premiere Pro as **FCP7 XML**
2. Launch Visual Transcripter
3. Select XML file via **Browse**
4. Choose backend: **Qwen2.5-VL 7B (HF)** or **Gemini Flash 2.5**
5. Select preset: **speed** / **balanced** / **quality**
6. Click **Start Analysis**
7. Click **Save Results** to export JSON

## Output Format

```json
{
  "sequence": { "fps": 25 },
  "clips": [
    {
      "clip_id": "clipitem-1",
      "start": 0,
      "end": 80,
      "summary": "A person measures another person's head with a device.",
      "shot": "closeup",
      "movement": "static",
      "mood": "neutral"
    }
  ]
}
```

## Performance

| Preset | Backend | Time (10 clips) | Frames |
|--------|---------|-----------------|--------|
| speed | Gemini | ~20s | 1 per clip |
| balanced | Gemini | ~20s | 2 per clip |
| speed | Qwen (cold) | ~2:20 | 1 per clip |
| balanced | Qwen (warm) | ~1:40 | 2 per clip |

**Gemini vs Qwen:** Gemini is ~20× faster and produces richer descriptions with audio-aware `vo_space`. Qwen runs fully offline with no API costs.

## Project Structure

```
├── main.py              # GUI entry point
├── gui.py               # customtkinter UI, logging, timer
├── models.py            # Pydantic schemas + dataclasses
├── parser.py            # FCP7 XMEML XML parser
├── pipeline.py          # Async orchestration (cache → extract → analyze)
├── ffmpeg.py            # FFmpeg subprocess wrapper
├── cache.py             # SHA-256 cache read/write
├── config.py            # Runtime configuration
├── analyzer/
│   ├── base.py          # VideoAnalyzer ABC
│   ├── gemini.py        # Gemini Flash 2.5 backend
│   ├── qwen.py          # Qwen2.5-VL 7B backend (local)
│   └── factory.py       # Backend factory
├── tests/               # pytest-based tests
└── start.bat            # Windows launcher
```

## License

MIT
