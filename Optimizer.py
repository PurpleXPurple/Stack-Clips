"""Optimizer: picks the fastest safe way to run the model on this device."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "config.json"


@dataclass
class Runtime:
    device: str       # "cuda:0", "mps" or "cpu"
    dtype: object     # torch dtype
    batch_size: int
    label: str        # shown in the web UI


def model_info() -> dict:
    """Read config.json (whisper-large-v3-turbo)."""
    cfg = json.loads(CONFIG_PATH.read_text())
    return {
        "encoder_layers": cfg["encoder_layers"],
        "decoder_layers": cfg["decoder_layers"],
        "mel_bins": cfg["num_mel_bins"],
        "dtype": cfg.get("torch_dtype", "float16"),
    }


def pick_runtime() -> Runtime:
    import torch

    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        batch = 16 if gb >= 12 else 8 if gb >= 6 else 4
        torch.backends.cuda.matmul.allow_tf32 = True
        return Runtime("cuda:0", torch.float16, batch, f"GPU: {torch.cuda.get_device_name(0)}")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return Runtime("mps", torch.float16, 8, "Apple GPU")
    torch.set_num_threads(os.cpu_count() or 4)
    return Runtime("cpu", torch.float32, 4, "CPU (slower, works everywhere)")
