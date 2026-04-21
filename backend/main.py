import asyncio
import base64
import math
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from audio_analyzer import AudioAnalyzer
from model import get_audio_pipeline


BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
MAX_PENDING_FRAMES = 30
LOOKING_THRESHOLD_DEGREES = 5.5
EMOTION_THRESHOLD = 0.20


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_audio_pipeline)
    yield


app = FastAPI(title="Interview AI Facial Analysis", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def make_point(x: float, y: float) -> dict[str, float]:
    return {"x": round(float(x), 4), "y": round(float(y), 4)}


def extract_base64_payload(data_url: str) -> str:
    if "," in data_url:
        return data_url.split(",", 1)[1]
    return data_url


def decode_base64_frame(image_data: str) -> np.ndarray:
    try:
        encoded_bytes = base64.b64decode(extract_base64_payload(image_data))
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    frame_buffer = np.frombuffer(encoded_bytes, dtype=np.uint8)
    bgr_frame = cv2.imdecode(frame_buffer, cv2.IMREAD_COLOR)
    if bgr_frame is None:
        raise ValueError("Could not decode JPEG frame with OpenCV.")
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


def safe_blendshape_score(blendshapes: dict[str, float], name: str) -> float:
    return float(blendshapes.get(name, 0.0))


def _avg(blendshapes: dict[str, float], *names: str) -> float:
    return sum(safe_blendshape_score(blendshapes, n) for n in names) / len(names)


def pick_dominant_emotion(blendshapes: dict[str, float]) -> str:
    bs = blendshapes
    emotion_scores = {
        # Upward mouth corners
        "joy": _avg(bs, "mouthSmileLeft", "mouthSmileRight"),
        # Inner brow rise + jaw drop
        "surprise": _avg(bs, "browInnerUp", "jawOpen"),
        # Brow furrow + nose wrinkle — distinguishes anger from sadness
        "anger": _avg(bs, "browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight"),
        # Nose wrinkle + mouth corners down
        "disgust": _avg(bs, "noseSneerLeft", "noseSneerRight", "mouthFrownLeft", "mouthFrownRight"),
        # Wide eyes + inner brow up (no jaw drop → not surprise)
        "fear": _avg(bs, "eyeWideLeft", "eyeWideRight", "browInnerUp"),
        # Mouth corners down + inner brow rise
        "sadness": _avg(bs, "mouthFrownLeft", "mouthFrownRight", "browInnerUp"),
        # Inner brow rise + eye squint (brow up but eyes narrow)
        "confusion": _avg(bs, "browInnerUp", "eyeSquintLeft", "eyeSquintRight"),
    }
    label, score = max(emotion_scores.items(), key=lambda item: item[1])
    return label if score >= EMOTION_THRESHOLD else "neutral"


def _iris_gaze(iris: Any, outer: Any, inner: Any, top: Any, bottom: Any) -> tuple[float, float]:
    eye_w = max(abs(inner.x - outer.x), 1e-6)
    eye_h = max(abs(bottom.y - top.y), 1e-6)
    h = (iris.x - min(outer.x, inner.x)) / eye_w - 0.5
    v = (iris.y - min(top.y, bottom.y)) / eye_h - 0.5
    return h, v


def calculate_head_pose(landmarks: list[Any]) -> tuple[float, float]:
    # Iris centres (indices 468 = left, 473 = right in the 478-landmark model)
    left_iris = landmarks[468]
    right_iris = landmarks[473]

    # Eye bounding landmarks
    left_outer, left_inner = landmarks[33], landmarks[133]
    right_inner, right_outer = landmarks[362], landmarks[263]
    left_top, left_bottom = landmarks[159], landmarks[145]
    right_top, right_bottom = landmarks[386], landmarks[374]

    lh, lv = _iris_gaze(left_iris, left_outer, left_inner, left_top, left_bottom)
    rh, rv = _iris_gaze(right_iris, right_inner, right_outer, right_top, right_bottom)

    # Average both eyes; scale gaze ratio [-0.5, 0.5] → degrees [-45, 45]
    yaw = ((lh + rh) / 2.0) * 90.0
    pitch = ((lv + rv) / 2.0) * 90.0
    return yaw, pitch


def build_overlay(landmarks: list[Any], yaw: float, pitch: float) -> dict[str, Any]:
    left_iris = landmarks[468]
    right_iris = landmarks[473]
    mid_x = (left_iris.x + right_iris.x) / 2.0
    mid_y = (left_iris.y + right_iris.y) / 2.0

    yaw_offset = math.sin(math.radians(yaw)) * 0.12
    pitch_offset = math.sin(math.radians(pitch)) * 0.08

    return {
        "landmarks": [make_point(point.x, point.y) for point in landmarks],
        "pose_line": {
            "from": make_point(mid_x, mid_y),
            "to": make_point(
                clamp(mid_x + yaw_offset, 0.0, 1.0),
                clamp(mid_y - pitch_offset, 0.0, 1.0),
            ),
        },
    }


def build_no_face_payload(frame_id: int | None) -> dict[str, Any]:
    return {
        "frame_id": frame_id,
        "status": "no_face",
        "is_looking_at_screen": False,
        "dominant_emotion": "neutral",
        "yaw": None,
        "pitch": None,
        "overlay": {"landmarks": [], "pose_line": None},
    }


def build_error_payload(frame_id: int | None, message: str) -> dict[str, Any]:
    return {
        "frame_id": frame_id,
        "status": "error",
        "error": message,
        "is_looking_at_screen": False,
        "dominant_emotion": "neutral",
        "yaw": None,
        "pitch": None,
        "overlay": {"landmarks": [], "pose_line": None},
    }


def analyze_result(result: FaceLandmarkerResult, frame_id: int | None) -> dict[str, Any]:
    if not result.face_landmarks:
        return build_no_face_payload(frame_id)

    landmarks = result.face_landmarks[0]
    yaw, pitch = calculate_head_pose(landmarks)
    is_looking_at_screen = (
        abs(yaw) <= LOOKING_THRESHOLD_DEGREES and abs(pitch) <= LOOKING_THRESHOLD_DEGREES
    )

    blendshape_scores: dict[str, float] = {}
    if result.face_blendshapes:
        blendshape_scores = {
            category.category_name: float(category.score)
            for category in result.face_blendshapes[0]
        }

    return {
        "frame_id": frame_id,
        "status": "ok",
        "is_looking_at_screen": is_looking_at_screen,
        "dominant_emotion": pick_dominant_emotion(blendshape_scores),
        "yaw": round(float(yaw), 2),
        "pitch": round(float(pitch), 2),
        "overlay": build_overlay(landmarks, yaw, pitch),
    }


class ConnectionAnalyzer:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing MediaPipe model at {MODEL_PATH}. "
                "Download face_landmarker.task into backend/models/."
            )

        self.loop = loop
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
        self._pending_frames: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._pending_lock = threading.Lock()
        self._last_timestamp = -1

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=RunningMode.LIVE_STREAM,
            num_faces=1,
            output_face_blendshapes=True,
            result_callback=self._on_result,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

    def _push_payload(self, payload: dict[str, Any]) -> None:
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.queue.put_nowait(payload)

    def _normalize_timestamp(self, timestamp_ms: int) -> int:
        normalized = int(timestamp_ms)
        if normalized <= self._last_timestamp:
            normalized = self._last_timestamp + 1
        self._last_timestamp = normalized
        return normalized

    def submit_frame(self, frame_id: int, timestamp_ms: int, rgb_frame: np.ndarray) -> None:
        normalized_timestamp = self._normalize_timestamp(timestamp_ms)
        with self._pending_lock:
            self._pending_frames[normalized_timestamp] = {"frame_id": frame_id}
            while len(self._pending_frames) > MAX_PENDING_FRAMES:
                self._pending_frames.popitem(last=False)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.landmarker.detect_async(mp_image, normalized_timestamp)

    def _take_frame_meta(self, timestamp_ms: int) -> dict[str, Any] | None:
        with self._pending_lock:
            return self._pending_frames.pop(timestamp_ms, None)

    def _on_result(
        self,
        result: FaceLandmarkerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        del output_image
        frame_meta = self._take_frame_meta(timestamp_ms) or {}
        frame_id = frame_meta.get("frame_id")

        try:
            payload = analyze_result(result, frame_id)
        except Exception as exc:
            payload = build_error_payload(frame_id, f"Analysis error: {exc}")

        self.loop.call_soon_threadsafe(self._push_payload, payload)

    async def get_payload(self) -> dict[str, Any]:
        return await self.queue.get()

    def close(self) -> None:
        self.landmarker.close()


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "message": "Real-time facial analysis backend is running.",
        "model_path": str(MODEL_PATH),
        "model_ready": MODEL_PATH.exists(),
    }


@app.websocket("/ws/audio")
async def audio_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    analyzer = AudioAnalyzer(loop)

    async def sender() -> None:
        try:
            while True:
                payload = await analyzer.get_payload()
                await websocket.send_json(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    sender_task = asyncio.create_task(sender())

    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) <= 8:
                continue
            chunk_id = int.from_bytes(data[0:4], "little")
            sample_rate = int.from_bytes(data[4:8], "little")
            pcm = np.frombuffer(data[8:], dtype=np.float32).copy()
            analyzer.submit_chunk(chunk_id, pcm, sample_rate)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"chunk_id": None, "status": "error", "error": f"WebSocket error: {exc}"})
        except Exception:
            pass
    finally:
        sender_task.cancel()
        try:
            await sender_task
        except (asyncio.CancelledError, Exception):
            pass
        analyzer.close()
        try:
            await websocket.close()
        except Exception:
            pass


@app.websocket("/ws/analyze")
async def analyze_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()

    try:
        analyzer = ConnectionAnalyzer(loop)
    except Exception as exc:
        await websocket.send_json(build_error_payload(None, str(exc)))
        await websocket.close(code=1011)
        return

    async def sender() -> None:
        try:
            while True:
                payload = await analyzer.get_payload()
                await websocket.send_json(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    sender_task = asyncio.create_task(sender())

    try:
        while True:
            message = await websocket.receive_json()
            frame_id = message.get("frame_id")
            try:
                timestamp_ms = int(message["timestamp_ms"])
                image_data = message["image"]
                rgb_frame = decode_base64_frame(image_data)
                analyzer.submit_frame(frame_id, timestamp_ms, rgb_frame)
            except Exception as exc:
                await websocket.send_json(
                    build_error_payload(frame_id, f"Frame processing failed: {exc}")
                )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json(build_error_payload(None, f"WebSocket error: {exc}"))
        except Exception:
            pass
    finally:
        sender_task.cancel()
        try:
            await sender_task
        except (asyncio.CancelledError, Exception):
            pass
        analyzer.close()
        try:
            await websocket.close()
        except Exception:
            pass
