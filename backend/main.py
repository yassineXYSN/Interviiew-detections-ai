import asyncio
import base64
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware


BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
MAX_PENDING_FRAMES = 30
LOOKING_THRESHOLD_DEGREES = 15.0
EMOTION_THRESHOLD = 0.20


app = FastAPI(title="Interview AI Facial Analysis")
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


def pick_dominant_emotion(blendshapes: dict[str, float]) -> str:
    emotion_scores = {
        "joy": (
            safe_blendshape_score(blendshapes, "mouthSmileLeft")
            + safe_blendshape_score(blendshapes, "mouthSmileRight")
        )
        / 2.0,
        "surprise": (
            safe_blendshape_score(blendshapes, "browInnerUp")
            + safe_blendshape_score(blendshapes, "jawOpen")
        )
        / 2.0,
        "stress/sadness": (
            safe_blendshape_score(blendshapes, "browDownLeft")
            + safe_blendshape_score(blendshapes, "browDownRight")
        )
        / 2.0,
    }
    label, score = max(emotion_scores.items(), key=lambda item: item[1])
    return label if score >= EMOTION_THRESHOLD else "neutral"


def calculate_head_pose(landmarks: list[Any]) -> tuple[float, float]:
    nose = landmarks[1]
    chin = landmarks[152]
    left_eye = landmarks[33]
    right_eye = landmarks[263]

    eye_mid_x = (left_eye.x + right_eye.x) / 2.0
    eye_mid_y = (left_eye.y + right_eye.y) / 2.0
    inter_eye_distance = max(abs(right_eye.x - left_eye.x), 1e-6)
    chin_distance = max(abs(chin.y - eye_mid_y), 1e-6)

    horizontal_offset = nose.x - eye_mid_x
    frontal_nose_ratio = 0.38
    vertical_ratio = (nose.y - eye_mid_y) / chin_distance
    vertical_offset = vertical_ratio - frontal_nose_ratio

    yaw = math.degrees(math.atan2(horizontal_offset, inter_eye_distance / 2.0))
    # Negate pitch so positive values mean "looking up" in the UI/overlay.
    pitch = -math.degrees(math.atan2(vertical_offset, 0.35))
    return yaw, pitch


def build_overlay(landmarks: list[Any], yaw: float, pitch: float) -> dict[str, Any]:
    nose = landmarks[1]
    yaw_offset = math.sin(math.radians(yaw)) * 0.18
    pitch_offset = math.sin(math.radians(pitch)) * 0.18

    return {
        "landmarks": [make_point(point.x, point.y) for point in landmarks],
        "pose_line": {
            "from": make_point(nose.x, nose.y),
            "to": make_point(
                clamp(nose.x + yaw_offset, 0.0, 1.0),
                clamp(nose.y - pitch_offset, 0.0, 1.0),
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
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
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
        while True:
            payload = await analyzer.get_payload()
            await websocket.send_json(payload)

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
        except asyncio.CancelledError:
            pass
        analyzer.close()
        try:
            await websocket.close()
        except Exception:
            pass
