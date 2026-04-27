import threading

import torch
from transformers import pipeline as hf_pipeline

_pipeline = None
_pipeline_lock = threading.Lock()


def _select_device() -> int:
    """Return 0 (GPU) if CUDA is available, otherwise -1 (CPU)."""
    try:
        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    return -1


def get_audio_pipeline() -> tuple:
    global _pipeline
    if _pipeline is None:
        device = _select_device()
        print(f"[model] Loading audio pipeline on {'GPU' if device == 0 else 'CPU'}")
        _pipeline = hf_pipeline(
            "audio-classification",
            model="superb/wav2vec2-base-superb-er",
            device=device,
        )
    return _pipeline, _pipeline_lock
