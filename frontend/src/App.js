import React, { useEffect, useMemo, useRef, useState } from "react";
import Webcam from "react-webcam";
import {
  Activity,
  AlertCircle,
  Gauge,
  ScanFace,
  SmilePlus,
  Wifi,
  WifiOff,
} from "lucide-react";

const WS_URL = "ws://localhost:8000/ws/analyze";
const TARGET_FPS = 12;
const FRAME_INTERVAL_MS = 1000 / TARGET_FPS;
const SEND_TIMEOUT_MS = 250;
const RECONNECT_DELAYS = [1000, 2000, 5000];

const VIDEO_CONSTRAINTS = {
  facingMode: "user",
  aspectRatio: 4 / 3,
  width: { ideal: 960 },
  height: { ideal: 720 },
};

const EMPTY_ANALYSIS = {
  frame_id: null,
  status: "no_face",
  is_looking_at_screen: false,
  dominant_emotion: "neutral",
  yaw: null,
  pitch: null,
  overlay: {
    landmarks: [],
    pose_line: null,
  },
};

const FACE_CONTOURS = [
  [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152],
  [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
  [70, 63, 105, 66, 107],
  [336, 296, 334, 293, 300],
  [33, 160, 158, 133, 153, 144, 33],
  [362, 385, 387, 263, 373, 380, 362],
  [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
  [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
];

function formatAngle(value) {
  return typeof value === "number" ? `${value.toFixed(1)} deg` : "--";
}

function formatEmotion(value) {
  if (!value) {
    return "Neutral";
  }

  return value.replace("/", " / ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function getAttentionScore(yaw, pitch) {
  if (typeof yaw !== "number" || typeof pitch !== "number") {
    return 0;
  }

  const magnitude = Math.max(Math.abs(yaw), Math.abs(pitch));
  return Math.round(100 - Math.min(100, (magnitude / 30) * 100));
}

function getCoverPlacement(sourceWidth, sourceHeight, viewportWidth, viewportHeight) {
  const scale = Math.max(viewportWidth / sourceWidth, viewportHeight / sourceHeight);
  const drawWidth = sourceWidth * scale;
  const drawHeight = sourceHeight * scale;

  return {
    viewportWidth,
    viewportHeight,
    drawWidth,
    drawHeight,
    offsetX: (viewportWidth - drawWidth) / 2,
    offsetY: (viewportHeight - drawHeight) / 2,
  };
}

function projectPoint(point, placement) {
  return {
    x: point.x * placement.drawWidth + placement.offsetX,
    y: point.y * placement.drawHeight + placement.offsetY,
  };
}

function getProjectedBounds(landmarks, placement) {
  if (!landmarks?.length) {
    return null;
  }

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  landmarks.forEach((point) => {
    const projected = projectPoint(point, placement);
    minX = Math.min(minX, projected.x);
    minY = Math.min(minY, projected.y);
    maxX = Math.max(maxX, projected.x);
    maxY = Math.max(maxY, projected.y);
  });

  return {
    x: minX,
    y: minY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

function drawContours(ctx, landmarks, placement) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, placement.viewportWidth, placement.viewportHeight);
  ctx.clip();
  ctx.strokeStyle = "rgba(79, 209, 197, 0.95)";
  ctx.lineWidth = Math.max(1.8, placement.viewportWidth / 360);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.shadowColor = "rgba(79, 209, 197, 0.35)";
  ctx.shadowBlur = 10;

  FACE_CONTOURS.forEach((path) => {
    if (!path.every((index) => landmarks[index])) {
      return;
    }

    ctx.beginPath();
    path.forEach((index, pathIndex) => {
      const point = projectPoint(landmarks[index], placement);
      if (pathIndex === 0) {
        ctx.moveTo(point.x, point.y);
      } else {
        ctx.lineTo(point.x, point.y);
      }
    });
    ctx.stroke();
  });

  ctx.fillStyle = "rgba(255, 246, 178, 0.9)";
  landmarks.forEach((point, index) => {
    if (index % 8 !== 0) {
      return;
    }

    const projected = projectPoint(point, placement);
    ctx.beginPath();
    ctx.arc(
      projected.x,
      projected.y,
      Math.max(1.2, placement.viewportWidth / 320),
      0,
      Math.PI * 2,
    );
    ctx.fill();
  });

  if (landmarks[1]) {
    const nose = projectPoint(landmarks[1], placement);
    ctx.beginPath();
    ctx.fillStyle = "rgba(255, 122, 89, 0.98)";
    ctx.arc(nose.x, nose.y, Math.max(3, placement.viewportWidth / 180), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawFaceBounds(ctx, landmarks, placement) {
  const bounds = getProjectedBounds(landmarks, placement);
  if (!bounds || bounds.width <= 0 || bounds.height <= 0) {
    return;
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, placement.viewportWidth, placement.viewportHeight);
  ctx.clip();
  ctx.strokeStyle = "rgba(128, 242, 178, 0.98)";
  ctx.lineWidth = Math.max(2, placement.viewportWidth / 260);
  ctx.setLineDash([10, 8]);
  ctx.shadowColor = "rgba(128, 242, 178, 0.25)";
  ctx.shadowBlur = 14;
  ctx.strokeRect(bounds.x, bounds.y, bounds.width, bounds.height);
  ctx.restore();
}

function drawPoseLine(ctx, poseLine, placement) {
  if (!poseLine) {
    return;
  }

  const from = projectPoint(poseLine.from, placement);
  const to = projectPoint(poseLine.to, placement);

  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, placement.viewportWidth, placement.viewportHeight);
  ctx.clip();
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.strokeStyle = "rgba(255, 122, 89, 0.98)";
  ctx.lineWidth = Math.max(2.5, placement.viewportWidth / 240);
  ctx.shadowColor = "rgba(255, 122, 89, 0.45)";
  ctx.shadowBlur = 14;
  ctx.stroke();
  ctx.restore();
}

function MetricCard({ icon: Icon, label, value, tone = "default" }) {
  return (
    <div className={`metric-card metric-card--${tone}`}>
      <div className="metric-card__label">
        <Icon size={16} />
        <span>{label}</span>
      </div>
      <div className="metric-card__value">{value}</div>
    </div>
  );
}

function AttentionGauge({ score, looking }) {
  const gradient = `conic-gradient(
    ${looking ? "#80f2b2" : "#ff7a59"} ${score * 3.6}deg,
    rgba(255, 255, 255, 0.12) ${score * 3.6}deg 360deg
  )`;

  return (
    <div className="attention-gauge">
      <div className="attention-gauge__ring" style={{ background: gradient }}>
        <div className="attention-gauge__inner">
          <span className="attention-gauge__value">{score}%</span>
          <span className="attention-gauge__label">{looking ? "Focused" : "Off-screen"}</span>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);
  const videoShellRef = useRef(null);
  const websocketRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const animationFrameRef = useRef(null);
  const frameIdRef = useRef(0);
  const lastSentAtRef = useRef(0);
  const lastTimestampRef = useRef(0);
  const frameInFlightRef = useRef(false);
  const inFlightStartedAtRef = useRef(0);

  const [analysis, setAnalysis] = useState(EMPTY_ANALYSIS);
  const [connectionState, setConnectionState] = useState("connecting");
  const [socketMessage, setSocketMessage] = useState("Connecting to the analysis server...");
  const [cameraError, setCameraError] = useState("");
  const [overlayVersion, setOverlayVersion] = useState(0);
  const [framesSent, setFramesSent] = useState(0);
  const [framesReceived, setFramesReceived] = useState(0);

  const attentionScore = useMemo(
    () => getAttentionScore(analysis.yaw, analysis.pitch),
    [analysis.yaw, analysis.pitch],
  );

  useEffect(() => {
    let isDisposed = false;
    let reconnectAttempt = 0;

    const clearReconnectTimer = () => {
      if (reconnectTimeoutRef.current) {
        window.clearTimeout(reconnectTimeoutRef.current);
        reconnectTimeoutRef.current = null;
      }
    };

    const scheduleReconnect = () => {
      if (isDisposed) {
        return;
      }

      clearReconnectTimer();
      const delay = RECONNECT_DELAYS[Math.min(reconnectAttempt, RECONNECT_DELAYS.length - 1)];
      reconnectAttempt += 1;
      setConnectionState("reconnecting");
      setSocketMessage(`Connection lost. Retrying in ${Math.round(delay / 1000)}s...`);
      reconnectTimeoutRef.current = window.setTimeout(connectSocket, delay);
    };

    const connectSocket = () => {
      if (isDisposed) {
        return;
      }

      setConnectionState(reconnectAttempt === 0 ? "connecting" : "reconnecting");
      setSocketMessage(
        reconnectAttempt === 0
          ? "Connecting to the analysis server..."
          : "Reconnecting to the analysis server...",
      );

      const socket = new WebSocket(WS_URL);
      websocketRef.current = socket;

      socket.onopen = () => {
        reconnectAttempt = 0;
        frameInFlightRef.current = false;
        setConnectionState("connected");
        setSocketMessage("Live analysis active.");
      };

      socket.onmessage = (event) => {
        frameInFlightRef.current = false;

        try {
          const payload = JSON.parse(event.data);
          setFramesReceived((count) => count + 1);
          setAnalysis((previous) => ({
            ...previous,
            ...payload,
            overlay: payload.overlay || previous.overlay,
          }));

          if (payload.status === "error") {
            setSocketMessage(payload.error || "Backend error received.");
            return;
          }

          if (payload.status === "no_face") {
            setSocketMessage("No face detected. Move back into frame.");
            return;
          }

          setSocketMessage("Live analysis active.");
        } catch (error) {
          setSocketMessage(`Invalid server payload: ${error.message}`);
        }
      };

      socket.onerror = () => {
        setSocketMessage("WebSocket error. Waiting to reconnect...");
      };

      socket.onclose = () => {
        websocketRef.current = null;
        if (!isDisposed) {
          setConnectionState("disconnected");
          scheduleReconnect();
        }
      };
    };

    connectSocket();

    return () => {
      isDisposed = true;
      clearReconnectTimer();
      if (websocketRef.current) {
        websocketRef.current.close();
      }
    };
  }, []);

  useEffect(() => {
    const videoShell = videoShellRef.current;
    if (!videoShell || typeof ResizeObserver === "undefined") {
      return undefined;
    }

    const observer = new ResizeObserver(() => {
      setOverlayVersion((version) => version + 1);
    });

    observer.observe(videoShell);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const renderOverlay = () => {
      const canvas = canvasRef.current;
      const video = webcamRef.current?.video;
      const videoShell = videoShellRef.current;
      if (!canvas || !video || !videoShell) {
        return;
      }

      const sourceWidth = video.videoWidth || 0;
      const sourceHeight = video.videoHeight || 0;
      const viewportWidth = videoShell.clientWidth || 0;
      const viewportHeight = videoShell.clientHeight || 0;
      if (!sourceWidth || !sourceHeight || !viewportWidth || !viewportHeight) {
        return;
      }

      const dpr = window.devicePixelRatio || 1;
      const desiredWidth = Math.round(viewportWidth * dpr);
      const desiredHeight = Math.round(viewportHeight * dpr);
      if (canvas.width !== desiredWidth || canvas.height !== desiredHeight) {
        canvas.width = desiredWidth;
        canvas.height = desiredHeight;
      }

      canvas.style.width = `${viewportWidth}px`;
      canvas.style.height = `${viewportHeight}px`;

      const context = canvas.getContext("2d");
      if (!context) {
        return;
      }

      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.clearRect(0, 0, viewportWidth, viewportHeight);

      const placement = getCoverPlacement(
        sourceWidth,
        sourceHeight,
        viewportWidth,
        viewportHeight,
      );

      if (analysis.overlay?.landmarks?.length) {
        drawFaceBounds(context, analysis.overlay.landmarks, placement);
        drawContours(context, analysis.overlay.landmarks, placement);
      }

      if (analysis.overlay?.pose_line) {
        drawPoseLine(context, analysis.overlay.pose_line, placement);
      }
    };

    renderOverlay();
  }, [analysis, overlayVersion]);

  useEffect(() => {
    const captureFrame = (timestamp) => {
      const socket = websocketRef.current;
      const webcam = webcamRef.current;
      const videoReady = webcam?.video?.readyState === 4;

      if (
        socket?.readyState === WebSocket.OPEN &&
        videoReady &&
        timestamp - lastSentAtRef.current >= FRAME_INTERVAL_MS &&
        socket.bufferedAmount < 65536 &&
        (!frameInFlightRef.current || timestamp - inFlightStartedAtRef.current > SEND_TIMEOUT_MS)
      ) {
        const image = webcam.getScreenshot();
        if (image) {
          frameIdRef.current += 1;
          const monotonicTimestamp = Math.max(
            lastTimestampRef.current + 1,
            Math.round(performance.now()),
          );

          socket.send(
            JSON.stringify({
              frame_id: frameIdRef.current,
              timestamp_ms: monotonicTimestamp,
              image,
            }),
          );

          setFramesSent((count) => count + 1);
          lastSentAtRef.current = timestamp;
          lastTimestampRef.current = monotonicTimestamp;
          frameInFlightRef.current = true;
          inFlightStartedAtRef.current = timestamp;
        }
      }

      animationFrameRef.current = window.requestAnimationFrame(captureFrame);
    };

    animationFrameRef.current = window.requestAnimationFrame(captureFrame);

    return () => {
      if (animationFrameRef.current) {
        window.cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, []);

  const borderState = analysis.is_looking_at_screen ? "attentive" : "away";
  const statusTone =
    connectionState === "connected"
      ? "connected"
      : connectionState === "reconnecting"
        ? "warning"
        : "offline";

  return (
    <>
      <style>{`
        :root {
          color-scheme: dark;
          --bg: #08121d;
          --panel: rgba(10, 25, 39, 0.84);
          --panel-strong: rgba(12, 29, 45, 0.96);
          --line: rgba(148, 193, 208, 0.15);
          --text: #eef6fb;
          --muted: #9fb6c5;
          --teal: #4fd1c5;
          --green: #80f2b2;
          --red: #ff7a59;
          --gold: #ffd166;
        }

        * {
          box-sizing: border-box;
        }

        body {
          margin: 0;
          min-height: 100vh;
          font-family: "Trebuchet MS", "Segoe UI", sans-serif;
          color: var(--text);
          background:
            radial-gradient(circle at top left, rgba(79, 209, 197, 0.12), transparent 30%),
            radial-gradient(circle at bottom right, rgba(255, 122, 89, 0.12), transparent 26%),
            linear-gradient(135deg, #071019 0%, #0a1a2b 58%, #0d1620 100%);
        }

        #root {
          min-height: 100vh;
        }

        .app-shell {
          min-height: 100vh;
          padding: 24px;
        }

        .app-grid {
          display: grid;
          gap: 24px;
          grid-template-columns: minmax(0, 1.45fr) minmax(320px, 0.9fr);
          max-width: 1400px;
          margin: 0 auto;
          align-items: start;
        }

        .hero-panel,
        .dashboard-panel {
          position: relative;
          overflow: hidden;
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 28px;
          backdrop-filter: blur(20px);
          box-shadow: 0 18px 55px rgba(0, 0, 0, 0.28);
        }

        .hero-panel {
          padding: 24px;
        }

        .hero-panel::before,
        .dashboard-panel::before {
          content: "";
          position: absolute;
          inset: 0;
          pointer-events: none;
          background:
            linear-gradient(180deg, rgba(255, 255, 255, 0.04), transparent 20%),
            linear-gradient(135deg, rgba(79, 209, 197, 0.08), transparent 40%);
        }

        .hero-copy {
          display: flex;
          justify-content: space-between;
          gap: 16px;
          margin-bottom: 20px;
        }

        .eyebrow {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 8px 12px;
          border-radius: 999px;
          background: rgba(79, 209, 197, 0.12);
          color: var(--teal);
          font-size: 0.84rem;
          letter-spacing: 0.04em;
          text-transform: uppercase;
        }

        .hero-title {
          margin: 14px 0 10px;
          font-size: clamp(2rem, 3vw, 3.6rem);
          line-height: 0.98;
          letter-spacing: -0.04em;
          max-width: 12ch;
        }

        .hero-text {
          margin: 0;
          max-width: 58ch;
          color: var(--muted);
          line-height: 1.6;
        }

        .status-pill {
          display: inline-flex;
          align-items: center;
          gap: 10px;
          height: fit-content;
          padding: 10px 14px;
          border-radius: 999px;
          border: 1px solid rgba(255, 255, 255, 0.08);
          background: rgba(255, 255, 255, 0.03);
          white-space: nowrap;
        }

        .status-pill--connected {
          color: var(--green);
        }

        .status-pill--warning {
          color: var(--gold);
        }

        .status-pill--offline {
          color: var(--red);
        }

        .video-shell {
          position: relative;
          width: 100%;
          aspect-ratio: 4 / 3;
          border-radius: 24px;
          overflow: hidden;
          background: #040b13;
          border: 4px solid rgba(255, 255, 255, 0.08);
          transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
        }

        .video-shell--attentive {
          border-color: rgba(128, 242, 178, 0.95);
          box-shadow: 0 0 0 8px rgba(128, 242, 178, 0.12);
        }

        .video-shell--away {
          border-color: rgba(255, 122, 89, 0.95);
          box-shadow: 0 0 0 8px rgba(255, 122, 89, 0.10);
        }

        .webcam,
        .video-shell video,
        .overlay-canvas {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          display: block;
        }

        .webcam,
        .video-shell video {
          object-fit: cover;
          z-index: 1;
        }

        .overlay-canvas {
          pointer-events: none;
          z-index: 2;
        }

        .debug-hud {
          position: absolute;
          top: 14px;
          left: 14px;
          z-index: 3;
          display: grid;
          gap: 6px;
          min-width: 180px;
          padding: 12px 14px;
          border-radius: 16px;
          background: rgba(6, 17, 28, 0.74);
          border: 1px solid rgba(255, 255, 255, 0.12);
          backdrop-filter: blur(12px);
          box-shadow: 0 14px 30px rgba(0, 0, 0, 0.22);
          font-size: 0.82rem;
        }

        .debug-hud__row {
          display: flex;
          justify-content: space-between;
          gap: 12px;
          color: var(--muted);
        }

        .debug-hud__row strong {
          color: var(--text);
          font-weight: 600;
        }

        .video-caption {
          display: flex;
          justify-content: space-between;
          gap: 12px;
          padding: 14px 6px 4px;
          color: var(--muted);
          font-size: 0.95rem;
        }

        .dashboard-panel {
          padding: 24px;
          display: grid;
          gap: 18px;
        }

        .dashboard-header h2 {
          margin: 0;
          font-size: 1.4rem;
          letter-spacing: -0.03em;
        }

        .dashboard-header p {
          margin: 8px 0 0;
          color: var(--muted);
          line-height: 1.6;
        }

        .attention-gauge {
          display: grid;
          place-items: center;
          padding: 6px 0 2px;
        }

        .attention-gauge__ring {
          display: grid;
          place-items: center;
          width: min(260px, 58vw);
          aspect-ratio: 1;
          padding: 16px;
          border-radius: 50%;
          box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.08);
        }

        .attention-gauge__inner {
          width: 100%;
          height: 100%;
          display: grid;
          place-items: center;
          align-content: center;
          gap: 6px;
          border-radius: 50%;
          background:
            radial-gradient(circle at 30% 30%, rgba(79, 209, 197, 0.14), transparent 35%),
            linear-gradient(180deg, rgba(5, 16, 26, 0.98), rgba(9, 24, 36, 0.96));
          border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .attention-gauge__value {
          font-size: clamp(2.4rem, 4vw, 3.4rem);
          font-weight: 700;
          letter-spacing: -0.05em;
        }

        .attention-gauge__label {
          color: var(--muted);
          text-transform: uppercase;
          letter-spacing: 0.12em;
          font-size: 0.78rem;
        }

        .metric-grid {
          display: grid;
          gap: 14px;
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        .metric-card {
          position: relative;
          padding: 18px;
          border-radius: 22px;
          background: var(--panel-strong);
          border: 1px solid rgba(255, 255, 255, 0.06);
          min-height: 114px;
        }

        .metric-card--accent {
          background:
            linear-gradient(180deg, rgba(79, 209, 197, 0.14), rgba(15, 31, 44, 0.96));
        }

        .metric-card__label {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          color: var(--muted);
          font-size: 0.92rem;
        }

        .metric-card__value {
          margin-top: 14px;
          font-size: 1.65rem;
          line-height: 1.2;
          letter-spacing: -0.04em;
          font-weight: 700;
        }

        .notice {
          display: flex;
          align-items: flex-start;
          gap: 12px;
          padding: 16px;
          border-radius: 18px;
          background: rgba(255, 122, 89, 0.08);
          border: 1px solid rgba(255, 122, 89, 0.14);
          color: #ffd8c8;
        }

        .notice p {
          margin: 0;
          line-height: 1.5;
        }

        @media (max-width: 980px) {
          .app-grid {
            grid-template-columns: 1fr;
          }

          .hero-copy {
            flex-direction: column;
          }

          .metric-grid {
            grid-template-columns: 1fr;
          }
        }

        @media (max-width: 640px) {
          .app-shell {
            padding: 16px;
          }

          .hero-panel,
          .dashboard-panel {
            border-radius: 22px;
            padding: 18px;
          }

          .video-shell {
            border-radius: 18px;
          }
        }
      `}</style>

      <main className="app-shell">
        <div className="app-grid">
          <section className="hero-panel">
            <div className="hero-copy">
              <div>
                <div className="eyebrow">
                  <ScanFace size={16} />
                  Real-Time Interview Presence
                </div>
                <h1 className="hero-title">Read focus and emotion as the conversation happens.</h1>
                <p className="hero-text">
                  Webcam frames stream to FastAPI over WebSockets for MediaPipe face analysis.
                  Attention, expression, and a live landmark overlay update continuously on-screen.
                </p>
              </div>

              <div className={`status-pill status-pill--${statusTone}`}>
                {connectionState === "connected" ? <Wifi size={18} /> : <WifiOff size={18} />}
                <span>{socketMessage}</span>
              </div>
            </div>

            <div ref={videoShellRef} className={`video-shell video-shell--${borderState}`}>
              <Webcam
                ref={webcamRef}
                audio={false}
                className="webcam"
                mirrored
                screenshotFormat="image/jpeg"
                screenshotQuality={0.82}
                forceScreenshotSourceSize
                videoConstraints={VIDEO_CONSTRAINTS}
                onUserMedia={() => setOverlayVersion((version) => version + 1)}
                onUserMediaError={(error) => setCameraError(error.message)}
              />
              <canvas ref={canvasRef} className="overlay-canvas" />
              <div className="debug-hud">
                <div className="debug-hud__row">
                  <span>Status</span>
                  <strong>{analysis.status}</strong>
                </div>
                <div className="debug-hud__row">
                  <span>Landmarks</span>
                  <strong>{analysis.overlay?.landmarks?.length ?? 0}</strong>
                </div>
                <div className="debug-hud__row">
                  <span>Frames</span>
                  <strong>{framesSent} / {framesReceived}</strong>
                </div>
                <div className="debug-hud__row">
                  <span>Frame Id</span>
                  <strong>{analysis.frame_id ?? "--"}</strong>
                </div>
              </div>
            </div>

            <div className="video-caption">
              <span>
                {analysis.is_looking_at_screen ? "Attention border: green" : "Attention border: red"}
              </span>
              <span>Capture: ~{TARGET_FPS} FPS</span>
            </div>
          </section>

          <aside className="dashboard-panel">
            <div className="dashboard-header">
              <h2>Status Dashboard</h2>
              <p>
                The gauge reflects how close the current yaw and pitch stay to a centered,
                screen-facing pose.
              </p>
            </div>

            <AttentionGauge score={attentionScore} looking={analysis.is_looking_at_screen} />

            <div className="metric-grid">
              <MetricCard
                icon={Gauge}
                label="Attention"
                value={analysis.is_looking_at_screen ? "Looking at screen" : "Looking away"}
                tone="accent"
              />
              <MetricCard
                icon={SmilePlus}
                label="Emotion"
                value={formatEmotion(analysis.dominant_emotion)}
              />
              <MetricCard icon={Activity} label="Yaw" value={formatAngle(analysis.yaw)} />
              <MetricCard icon={ScanFace} label="Pitch" value={formatAngle(analysis.pitch)} />
            </div>

            {(cameraError || analysis.status === "error") && (
              <div className="notice">
                <AlertCircle size={18} />
                <p>{cameraError || socketMessage}</p>
              </div>
            )}
          </aside>
        </div>
      </main>
    </>
  );
}
