import { useEffect, useRef, useState } from "react";
import { AUDIO_WORKLET_CODE, AUDIO_WORKLET_NAME } from "./audioProcessor.js";

const WS_AUDIO_URL = "ws://localhost:8000/ws/audio";
const RECONNECT_DELAYS = [1000, 2000, 5000];

export default function useAudioAnalyzer() {
  const [audioEmotion, setAudioEmotion] = useState(null);
  const [audioStatus, setAudioStatus] = useState("connecting");
  const [audioMessage, setAudioMessage] = useState("Requesting microphone access...");

  const websocketRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const chunkIdRef = useRef(0);
  const audioContextRef = useRef(null);
  const blobUrlRef = useRef(null);

  useEffect(() => {
    let isDisposed = false;
    let reconnectAttempt = 0;

    const clearReconnectTimer = () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
        reconnectTimeoutRef.current = null;
      }
    };

    const scheduleReconnect = () => {
      if (isDisposed) return;
      clearReconnectTimer();
      const delay = RECONNECT_DELAYS[Math.min(reconnectAttempt, RECONNECT_DELAYS.length - 1)];
      reconnectAttempt += 1;
      setAudioStatus("reconnecting");
      setAudioMessage(`Connection lost. Retrying in ${Math.round(delay / 1000)}s...`);
      reconnectTimeoutRef.current = setTimeout(connectSocket, delay);
    };

    const connectSocket = () => {
      if (isDisposed) return;
      setAudioStatus(reconnectAttempt === 0 ? "connecting" : "reconnecting");
      setAudioMessage(
        reconnectAttempt === 0
          ? "Connecting to audio analysis server..."
          : "Reconnecting to audio analysis server...",
      );

      const socket = new WebSocket(WS_AUDIO_URL);
      websocketRef.current = socket;

      socket.onopen = () => {
        reconnectAttempt = 0;
        setAudioStatus("connected");
        setAudioMessage("Audio analysis active.");
      };

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.status === "ok") {
            setAudioEmotion(payload.emotion);
            setAudioMessage("Audio analysis active.");
          } else if (payload.status === "error") {
            setAudioMessage(payload.error || "Backend audio error.");
          }
        } catch {
          // ignore malformed payloads
        }
      };

      socket.onerror = () => {
        setAudioMessage("WebSocket error. Waiting to reconnect...");
      };

      socket.onclose = () => {
        websocketRef.current = null;
        if (!isDisposed) {
          setAudioStatus("disconnected");
          scheduleReconnect();
        }
      };
    };

    const setupAudio = async () => {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (err) {
        if (!isDisposed) {
          setAudioStatus("mic_error");
          setAudioMessage(err.message || "Microphone access denied.");
        }
        return;
      }

      if (isDisposed) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      const ctx = new AudioContext();
      audioContextRef.current = ctx;

      const blob = new Blob([AUDIO_WORKLET_CODE], { type: "application/javascript" });
      const blobUrl = URL.createObjectURL(blob);
      blobUrlRef.current = blobUrl;

      await ctx.audioWorklet.addModule(blobUrl);

      const source = ctx.createMediaStreamSource(stream);
      const workletNode = new AudioWorkletNode(ctx, AUDIO_WORKLET_NAME);

      workletNode.port.onmessage = (e) => {
        const { samples, sampleRate } = e.data;
        const ws = websocketRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN || !samples.byteLength) return;

        chunkIdRef.current += 1;

        const header = new ArrayBuffer(8);
        const view = new DataView(header);
        view.setUint32(0, chunkIdRef.current, true);
        view.setUint32(4, sampleRate, true);

        const frame = new Uint8Array(8 + samples.buffer.byteLength);
        frame.set(new Uint8Array(header), 0);
        frame.set(new Uint8Array(samples.buffer), 8);

        ws.send(frame);
      };

      source.connect(workletNode);
      // intentionally not connected to destination — no mic playback

      connectSocket();
    };

    setupAudio();

    return () => {
      isDisposed = true;
      clearReconnectTimer();
      if (websocketRef.current) {
        websocketRef.current.close();
        websocketRef.current = null;
      }
      if (audioContextRef.current) {
        audioContextRef.current.close();
        audioContextRef.current = null;
      }
      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current);
        blobUrlRef.current = null;
      }
    };
  }, []);

  return { audioEmotion, audioStatus, audioMessage };
}
