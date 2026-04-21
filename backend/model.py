import threading

from transformers import pipeline as hf_pipeline

_pipeline = None
_pipeline_lock = threading.Lock()


def get_audio_pipeline() -> tuple:
    global _pipeline
    if _pipeline is None:
        _pipeline = hf_pipeline(
            "audio-classification",
            model="superb/wav2vec2-base-superb-er",
            device=0,
        )
    return _pipeline, _pipeline_lock
