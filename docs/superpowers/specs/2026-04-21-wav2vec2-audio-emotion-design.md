# wav2vec2 Audio Emotion Detection — Design Spec

**Date:** 2026-04-21
**Status:** Approved

## Goal

Add real-time speech emotion recognition alongside the existing facial analysis, using `superb/wav2vec2-base-superb-er`. Both pipelines run fully independently — no shared state, no coordination.

---

## Architecture & Data Flow

Two separate pipelines, each with its own WebSocket endpoint:

```
Video pipeline (existing)
  Webcam → JPEG frames → /ws/analyze → MediaPipe → face emotion + landmarks

Audio pipeline (new)
  Mic → AudioWorklet → Float32 PCM (3s) → /ws/audio → wav2vec2 → speech emotion
```

The wav2vec2 model is loaded once at backend startup into GPU memory (device=0) via a module-level singleton and shared across all `/ws/audio` connections. No reload per connection.

---

## Binary Frame Protocol (frontend → backend)

Each WebSocket message is a binary frame with the following layout:

| Bytes | Field       | Type              |
|-------|-------------|-------------------|
| 0–3   | chunk_id    | uint32 little-endian |
| 4–7   | sample_rate | uint32 little-endian (browser native, usually 48000) |
| 8…    | PCM samples | float32 little-endian (3 × sample_rate floats) |

## Response JSON (backend → frontend)

```json
{
  "chunk_id": 42,
  "status": "ok",
  "emotion": "hap",
  "scores": { "neu": 0.05, "hap": 0.87, "ang": 0.03, "sad": 0.05 }
}
```

Error response:
```json
{ "chunk_id": 42, "status": "error", "error": "..." }
```

---

## Backend Components

### `backend/model.py` (new)

Module-level singleton that holds the wav2vec2 pipeline and a `threading.Lock` to serialize GPU inference calls across concurrent connections:

```python
import threading

_pipeline = None
_pipeline_lock = threading.Lock()

def get_audio_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = pipeline("audio-classification",
                             model="superb/wav2vec2-base-superb-er",
                             device=0)
    return _pipeline, _pipeline_lock
```

`AudioAnalyzer.submit_chunk` acquires `_pipeline_lock` before calling the pipeline inside the executor, so concurrent connections serialize GPU inference rather than racing.

### `backend/audio_analyzer.py` (new)

`AudioAnalyzer` class — mirrors `ConnectionAnalyzer` pattern:

- `__init__(loop)` — stores the event loop and asyncio queue (maxsize=4), gets the shared pipeline
- `submit_chunk(chunk_id, pcm_float32, sample_rate)` — resamples 48 kHz → 16 kHz via `scipy.signal.resample`, schedules inference in `run_in_executor` (non-blocking, GPU)
- `_on_result(chunk_id, result)` — builds payload dict, calls `loop.call_soon_threadsafe(_push_payload)`
- `_push_payload(payload)` — same drop-oldest logic as `ConnectionAnalyzer`
- `get_payload()` — `await self.queue.get()`
- `close()` — no-op (model is a singleton, not owned by this instance)

Inference runs in the default thread pool executor. The pipeline call signature:
```python
result = pipeline(pcm_16k_numpy_array, sampling_rate=16000)
# returns list of {"label": "hap", "score": 0.87}, sorted by score
```

### `backend/main.py` additions

- `@app.on_event("startup")`: calls `get_audio_pipeline()` to warm the model before any connection arrives
- `@app.websocket("/ws/audio")`: same structure as `analyze_socket`
  - Accept → create `AudioAnalyzer(loop)` → spawn `sender_task` → receive binary frames in loop → `finally` cleanup
  - Binary parsing: `chunk_id = int.from_bytes(data[0:4], 'little')`, `sample_rate = int.from_bytes(data[4:8], 'little')`, `pcm = np.frombuffer(data[8:], dtype=np.float32)`

### `backend/requirements.txt` additions

```
transformers
torch
scipy
```

---

## Frontend Components

### `frontend/src/audioProcessor.js` (new)

AudioWorklet processor registered as an inline Blob URL (no separate static file needed):

- Class extends `AudioWorkletProcessor`
- Accumulates `Float32Array` samples from `process()` until 3 × `sampleRate` samples buffered
- Posts the complete buffer to the main thread via `this.port.postMessage(buffer)`
- Registered under the name `"audio-chunk-processor"`

### `frontend/src/useAudioAnalyzer.js` (new)

Custom React hook — owns the entire audio pipeline:

**State returned:**
- `audioEmotion` — latest emotion label string (e.g. `"hap"`) or `null`
- `audioStatus` — `"connecting" | "connected" | "reconnecting" | "disconnected" | "mic_error"`
- `audioMessage` — human-readable status string

**Internal flow:**
1. Request mic via `getUserMedia({ audio: true })`
2. Create `AudioContext`, register worklet from Blob URL, connect mic → worklet node
3. Open WebSocket to `ws://localhost:8000/ws/audio` with `RECONNECT_DELAYS` (same as video)
4. On each buffer from worklet port: pack binary frame (chunk_id uint32 + sample_rate uint32 + float32 PCM), send over WebSocket
5. `onmessage`: parse JSON, update `audioEmotion`
6. Cleanup on unmount: close AudioContext, close WebSocket, clear timers

### `frontend/src/App.js` changes

- Call `useAudioAnalyzer()` at top of `App`, destructure `{ audioEmotion, audioStatus, audioMessage }`
- Add one `MetricCard` in the dashboard grid: icon=`Mic`, label=`"Voice Emotion"`, value=`formatEmotion(audioEmotion)`
- Add mic error to the existing error notice block: `cameraError || audioStatus === "mic_error"`

---

## Error Handling

| Scenario | Handling |
|----------|----------|
| Mic permission denied | `audioStatus = "mic_error"`, shown in error notice |
| WebSocket disconnect | Same reconnect logic as video (1s → 2s → 5s delays) |
| Backend inference error | Response `status: "error"`, frontend shows last known emotion |
| Chunk too short / corrupt | Backend returns error payload, silently skipped on frontend |
| Model not loaded yet | `startup` event pre-warms; first connection waits if needed |

---

## File Summary

| File | Change |
|------|--------|
| `backend/model.py` | New — wav2vec2 singleton |
| `backend/audio_analyzer.py` | New — `AudioAnalyzer` class |
| `backend/main.py` | Add startup event + `/ws/audio` endpoint |
| `backend/requirements.txt` | Add `transformers`, `torch`, `scipy` |
| `frontend/src/audioProcessor.js` | New — AudioWorklet processor |
| `frontend/src/useAudioAnalyzer.js` | New — custom hook |
| `frontend/src/App.js` | Call hook, add one MetricCard, extend error notice |
