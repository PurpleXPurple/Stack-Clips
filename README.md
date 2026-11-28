# Stack-Clips

Private speech-to-text that runs entirely on your own computer. Stack-Clips cleans up the audio, cuts the ums, uhs and ehs, trims dead air, and then hands the result to OpenAI's Whisper large-v3-turbo model. Nothing is uploaded anywhere.

![The Stack-Clips page next to a Lighthouse report](interface-data.svg)

*The page on the left, with Lighthouse results for it on the right. The original screenshot is in [docs/interface-screenshot.png](docs/interface-screenshot.png).*

## What it does

- Transcribes audio and video files, or a recording made with your microphone.
- Reduces background noise and evens out the volume.
- Cuts the filler words **um, uh and eh** (and close variants such as umm, uhh, ehm, er) out of the audio before the main transcription.
- Trims silence right after the fillers are cut.
- Lets you download the transcript and the cleaned-up audio.
- Runs the web page and the model on your machine only. The server listens on `127.0.0.1`, so nothing outside your computer can reach it.

## Requirements

- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/download.html)
- The Whisper large-v3-turbo model (about 1.6 GB). If you already have it, put its folder next to `Server.py`. If not, Stack-Clips offers to download it.
- A GPU is optional. An NVIDIA GPU with 4 GB of memory or more works, Apple GPUs work, and the CPU works but is slow.

## Install

```bash
git clone https://github.com/PurpleXPurple/Stack-Clips.git
cd Stack-Clips
pip install -r requirements.txt
```

`requirements.txt` installs `torch`, `transformers`, `accelerate`, `numpy`, `orjson`, `fastapi`, `uvicorn` and `python-multipart`. Do not `pip install wave`: that module ships with Python.

For GPU speed on NVIDIA cards, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first, then run the command above.

### The model

Stack-Clips scans the folder you run it from, and the folders inside it (three levels deep), for a Whisper model. A folder counts as a model when it has a Whisper `config.json`, the weights (`model.safetensors`), and the tokenizer and preprocessor files. If several are found, the one with "turbo" in its name wins.

If none is found, it asks for a Hugging Face token. Press Enter to skip it and download without one. The files are saved in a `whisper-large-v3-turbo` folder in the project, so later runs are offline.

### ffmpeg

Stack-Clips looks for ffmpeg in this order and uses the first match:

1. The `FFMPEG_PATH` environment variable (the path to `ffmpeg.exe`, or the folder that contains it).
2. Your `PATH`.
3. A scan of the current folder, the project folder, and the folders listed in `EXTRA_FFMPEG_DIRS` in `Loader.py`.

The quickest fix on Windows is to copy `ffmpeg.exe` into the project folder.

## Run

```bash
python Server.py
```

`Server.py` is always the file you run. It loads the model onto your device first, then starts the web server and opens your browser at `http://127.0.0.1:8765`. When the badge on the page says "Model ready", you can use it.

## Use it

1. Drop an audio or video file onto the page, or press the box to browse.
2. Pick what to clean up:
   - **Reduce background noise**
   - **Cut um, uh and eh** (takes an extra pass, so it is slower)
   - **Trim silence**
3. Press **Transcribe**.
4. Copy or download the text, or play and download the cleaned audio.

The **Voice menu** page records from your microphone, transcribes when you stop, and holds the settings: spoken language (or automatic detection), the three switches above, and an optional update check. Settings are saved in your browser.

## How it works

```
file ─▶ load (ffmpeg, mono 16 kHz)
     ─▶ denoise ─▶ normalize
     ─▶ find fillers with word timestamps ─▶ cut them
     ─▶ trim silence
     ─▶ Whisper ─▶ transcript
```

With filler removal on, the model runs twice: once to find where the fillers are, and once on the cleaned audio. Whisper normally leaves hesitations out of its transcripts, so the first pass uses a short prompt that contains "um, uh, eh" to make it write them down.

## Project layout

| Path | Purpose |
| --- | --- |
| `Server.py` | Entry point. Loads the model, then serves the API and `Static/` |
| `AI.py` | Finds and loads the model, runs both transcription passes |
| `Loader.py` | ffmpeg lookup, denoise, normalize, filler cutting, silence trimming |
| `Optimizer.py` | Picks the device, precision and batch size; reads `config.json` |
| `config.json` | Model configuration for whisper-large-v3-turbo (reference copy) |
| `Static/index.html` | Landing page, transcription tool and short terms |
| `Static/voicemenu.html` | Microphone recording and settings |
| `Static/ToS.html` | Full terms and the MIT license |
| `Static/main.js` | Settings, status badge, transcription, recording |
| `Static/server.js` | The browser's calls to `Server.py` |
| `Static/updater.js` | Optional update check against GitHub |
| `Static/*.css` | `appletoolkit.css` (controls), `main.css` (layout), `animations.css` |
| `interface-data.svg`, `docs/` | Images used in this README |

## API

All endpoints are local to `http://127.0.0.1:8765`.

| Method and path | Description |
| --- | --- |
| `GET /api/status` | `ready`, `version`, `device`, `model` and model info |
| `POST /api/transcribe` | Multipart form: `file`, `language` (`auto` or a code such as `en`), `denoise`, `fillers`, `silence`. Returns `id`, `text`, `segments` and `stats` |
| `GET /api/audio/{id}` | The cleaned audio as WAV |

## Developer notes

**Filler words.** The pattern is in `Loader.FILLER_RE`: um/umm, uh/uhh/uhm, eh/ehh/ehm and er/erm. Nothing else is cut. Cuts use the word timestamps from Whisper, with 8 ms fades at each edge to avoid clicks.

**Silence.** `trim_silence` marks 20 ms frames as silent when they are 35 dB below the loud parts of the recording (never lower than -65 dB). Every silent gap longer than `MIN_SILENCE_S` (0.15 s) is cut down to about `2 * KEEP_PAD_S` (0.12 s) so words do not run together. Change the three constants at the top of `Loader.py` to tune it.

**Denoise.** A spectral gate written with numpy: the quietest 10% of frames define the noise, and frequency bins below that are turned down by up to 20 dB. There is no extra dependency, but it is simple. Heavy or changing noise needs a better tool.

**Privacy.** The server binds to `127.0.0.1` and the pages load no outside scripts, fonts or images. The only optional outside request is the GitHub update check in `updater.js`, which is off by default. Downloading the model (first run, only if no local copy exists) is the only other time Stack-Clips uses the network.

**Concurrency.** One transcription runs at a time (a lock in `AI.Transcriber`). Other requests wait.

**Precision.** The model runs in float16 on GPUs and float32 on the CPU. `AI.py` passes `dtype`, and falls back to the older `torch_dtype` name for older `transformers` versions.

### Known limits

- Filler removal has not been tested against a wide range of real recordings yet. If Whisper does not write a filler down, it cannot be found and cut.
- Denoise builds large arrays in memory. Very long files (roughly an hour or more) can use several GB of RAM. Turn denoise off or split the file.
- On a 4 GB GPU the model fits, but it is slow with filler removal on, because the model runs twice.
- Each upload is read fully into memory before it is processed.

### Ideas

- Single-pass mode that finds fillers in the final transcript instead of running the model twice.
- Chunked denoise for long files.
- Tests for `Loader.py` (filler matching, cut ranges, silence trimming).

## Troubleshooting

| Problem | Fix |
| --- | --- |
| "ffmpeg was not found" | Copy `ffmpeg.exe` into the project folder, or set `FFMPEG_PATH`. On Windows, `PATH` needs the folder that holds `ffmpeg.exe` (often `...\ffmpeg\bin`), and you must open a new terminal after changing it |
| It starts downloading the model although you have it | The model folder needs `config.json`, `model.safetensors`, the tokenizer files and `preprocessor_config.json`. Put the folder next to `Server.py` |
| `pip install wave` fails | You do not need it. `wave` is part of Python |
| Out of GPU memory | Turn off **Cut um, uh and eh**, or close other GPU programs |
| Microphone does not work | Open the page at `http://127.0.0.1:8765` and allow microphone access in the browser |

## License

MIT. Copyright (c) 2026 PurpleXPurple. See [LICENSE](LICENSE).
