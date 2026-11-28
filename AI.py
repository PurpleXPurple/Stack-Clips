# main AI model app
import getpass
import os
import threading
from pathlib import Path

import orjson

import Loader, Optimizer

MODEL_ID = "openai/whisper-large-v3-turbo"
ROOT = Path(__file__).parent
DOWNLOAD_DIR = ROOT / "whisper-large-v3-turbo"   # where a fallback download is saved
OUTPUT_DIR = ROOT / "outputs"
SKIP_DIRS = {"__pycache__", "Static", "outputs", ".git", "node_modules", ".venv", "venv"}


def _is_whisper_dir(d: Path) -> bool:
    """A usable model folder has a whisper config, weights, and the tokenizer/feature-extractor files."""
    try:
        cfg = orjson.loads((d / "config.json").read_bytes())
    except (OSError, orjson.JSONDecodeError):
        return False
    has_weights = (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()
    return (cfg.get("model_type") == "whisper" and has_weights
            and (d / "preprocessor_config.json").exists()
            and ((d / "tokenizer.json").exists() or (d / "vocab.json").exists()))


def find_local_model(max_depth: int = 3):
    """Scan the current folder (and the folders inside it) for an existing Whisper model."""
    candidates = []
    for base in {Path.cwd(), ROOT}:
        for dirpath, dirnames, _ in os.walk(base):
            depth = len(Path(dirpath).relative_to(base).parts)
            dirnames[:] = [n for n in dirnames if n not in SKIP_DIRS] if depth < max_depth else []
            if _is_whisper_dir(Path(dirpath)):
                candidates.append(Path(dirpath))
    if not candidates:
        return None
    # prefer the turbo model when several are present
    candidates.sort(key=lambda p: ("turbo" not in p.name.lower(), len(p.parts)))
    return candidates[0]


def download_model() -> Path:
    """Fallback: download from Hugging Face. A token is optional; blank means anonymous."""
    from huggingface_hub import snapshot_download

    print(f"\nNo local Whisper model was found, so {MODEL_ID} will be downloaded (about 1.6 GB).")
    token = getpass.getpass("Hugging Face token (press Enter to skip and download without one): ").strip() or None
    print("Downloading ...")
    path = snapshot_download(
        MODEL_ID, local_dir=DOWNLOAD_DIR, token=token,
        allow_patterns=["*.json", "*.txt", "model.safetensors"])   # local_dir avoids Windows symlink problems
    return Path(path)

# Whisper normally leaves hesitations out of its transcripts. A prompt that contains
# them makes it write them down, so Loader can find and cut them.
FILLER_PROMPT = "Um, so, uh, I think, eh, we should, umm, start with this."


class Transcriber:
    def __init__(self):
        self.pipe = None
        self.runtime = None
        self.lock = threading.Lock()   # one transcription at a time

    # ------------------------------------------------------------------ setup
    def load(self):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        self.runtime = rt = Optimizer.pick_runtime()
        source = find_local_model()
        if source:
            print(f"Found local model: {source}")
        else:
            source = download_model()
        print(f"Loading it on {rt.label} ...")

        def build(kw):
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                str(source), low_cpu_mem_usage=True, use_safetensors=(source / "model.safetensors").exists(),
                local_files_only=True, **kw)
            model.to(rt.device)
            processor = AutoProcessor.from_pretrained(str(source), local_files_only=True)
            pipe = pipeline(
                "automatic-speech-recognition", model=model,
                tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor,
                device=rt.device, chunk_length_s=30, batch_size=rt.batch_size, **kw)
            return pipe

        try:
            self.pipe = build({"dtype": rt.dtype})            # newer transformers
        except TypeError:
            self.pipe = build({"torch_dtype": rt.dtype})      # older transformers
        print("Model ready.")

    @property
    def ready(self) -> bool:
        return self.pipe is not None

    # ------------------------------------------------------------- inference
    def _generate_kwargs(self, language, with_prompt):
        kw = {"task": "transcribe"}
        if language and language != "auto":
            kw["language"] = language
        if with_prompt:
            tok = self.pipe.tokenizer
            kw["prompt_ids"] = tok.get_prompt_ids(FILLER_PROMPT, return_tensors="pt").to(self.runtime.device)
        return kw

    def _words(self, audio, language):
        """Word-level timestamps, used to find the fillers."""
        data = {"raw": audio, "sampling_rate": Loader.SAMPLE_RATE}
        try:
            out = self.pipe(data, return_timestamps="word",
                            generate_kwargs=self._generate_kwargs(language, True))
        except Exception:  # some library versions reject prompts together with chunking
            out = self.pipe(data, return_timestamps="word",
                            generate_kwargs=self._generate_kwargs(language, False))
        words = []
        for c in out["chunks"]:
            start, end = c["timestamp"]
            if start is not None and end is not None:
                words.append({"text": c["text"], "start": start, "end": end})
        return words

    def transcribe(self, path, job_id, language="auto", denoise=True, fillers=True, silence=True):
        if not self.ready:
            raise RuntimeError("The model is still loading.")
        with self.lock:
            prepared = Loader.prepare(
                path,
                find_words=(lambda a: self._words(a, language)) if fillers else None,
                do_denoise=denoise, do_fillers=fillers, do_silence=silence)

            out = self.pipe({"raw": prepared.audio, "sampling_rate": Loader.SAMPLE_RATE},
                            return_timestamps=True,
                            generate_kwargs=self._generate_kwargs(language, False))

        OUTPUT_DIR.mkdir(exist_ok=True)
        Loader.save_wav(OUTPUT_DIR / f"{job_id}.wav", prepared.audio)
        segments = [{"start": c["timestamp"][0], "end": c["timestamp"][1], "text": c["text"].strip()}
                    for c in out.get("chunks", [])]
        return {"id": job_id, "text": out["text"].strip(), "segments": segments, "stats": prepared.stats}
