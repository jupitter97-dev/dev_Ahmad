class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetSampleRate = 16000;
    this.chunkSize = 1600; // 100ms at 16kHz
    this.outBuffer = new Int16Array(this.chunkSize);
    this.outOffset = 0;
    this.srcPos = 0;
    this.prevSample = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel || channel.length === 0) return true;

    if (sampleRate === this.targetSampleRate) {
      for (let i = 0; i < channel.length; i++) {
        const clamped = Math.max(-1, Math.min(1, channel[i]));
        this.outBuffer[this.outOffset++] =
          clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
        if (this.outOffset >= this.chunkSize) {
          const copy = this.outBuffer.slice();
          this.port.postMessage(copy.buffer, [copy.buffer]);
          this.outOffset = 0;
        }
      }
      return true;
    }

    const ratio = sampleRate / this.targetSampleRate;
    const len = channel.length;

    while (this.srcPos < len) {
      const idx0 = Math.floor(this.srcPos);
      const frac = this.srcPos - idx0;
      const s0 = idx0 < 0 ? this.prevSample : channel[idx0];
      const idx1 = idx0 + 1;
      const sample =
        idx1 < len ? s0 * (1 - frac) + channel[idx1] * frac : s0;

      const clamped = Math.max(-1, Math.min(1, sample));
      this.outBuffer[this.outOffset++] =
        clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

      if (this.outOffset >= this.chunkSize) {
        const copy = this.outBuffer.slice();
        this.port.postMessage(copy.buffer, [copy.buffer]);
        this.outOffset = 0;
      }

      this.srcPos += ratio;
    }

    this.prevSample = channel[len - 1];
    this.srcPos -= len;

    return true;
  }
}

registerProcessor('pcm-capture-processor', PcmCaptureProcessor);
