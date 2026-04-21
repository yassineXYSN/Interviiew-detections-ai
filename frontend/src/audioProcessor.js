export const AUDIO_WORKLET_NAME = "audio-chunk-processor";

export const AUDIO_WORKLET_CODE = `
class AudioChunkProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetSamples = Math.round(sampleRate * 3);
    this._buffer = new Float32Array(this._targetSamples + 256);
    this._writePos = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;

    this._buffer.set(channel, this._writePos);
    this._writePos += channel.length;

    if (this._writePos >= this._targetSamples) {
      const chunk = this._buffer.slice(0, this._targetSamples);
      this.port.postMessage({ samples: chunk, sampleRate }, [chunk.buffer]);
      const overflow = this._writePos - this._targetSamples;
      if (overflow > 0) this._buffer.copyWithin(0, this._targetSamples, this._writePos);
      this._writePos = overflow;
    }

    return true;
  }
}

registerProcessor("audio-chunk-processor", AudioChunkProcessor);
`;
