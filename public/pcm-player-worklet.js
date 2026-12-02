class PcmPlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = Math.max(24000 * 20, Math.floor(sampleRate * 20));
    this.buffer = new Float32Array(this.capacity);
    this.readIndex = 0;
    this.writeIndex = 0;
    this.available = 0;
    this.initialPrebufferSamples = Math.floor(sampleRate * 0.12);
    this.rebufferSamples = Math.floor(sampleRate * 0.12);
    this.prebufferSamples = this.initialPrebufferSamples;
    this.isBuffering = true;
    this.isPlaying = false;
    this.lastSample = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;

      if (msg.type === 'clear') {
        this.readIndex = 0;
        this.writeIndex = 0;
        this.available = 0;
        this.prebufferSamples = this.initialPrebufferSamples;
        this.isBuffering = true;
        this.lastSample = 0;
        if (this.isPlaying) {
          this.isPlaying = false;
          this.port.postMessage({ type: 'idle' });
        }
        return;
      }

      if (msg.type === 'flush') {
        if (this.available > 0 && this.isBuffering) {
          this.isBuffering = false;
        }
        return;
      }

      if (msg.type === 'audio' && msg.samples instanceof Float32Array) {
        const samples = msg.samples;
        const len = samples.length;
        if (len === 0) return;

        if (len > this.capacity - this.available) {
          const overflow = len - (this.capacity - this.available);
          this.readIndex = (this.readIndex + overflow) % this.capacity;
          this.available -= overflow;
        }

        for (let i = 0; i < len; i++) {
          this.buffer[this.writeIndex] = samples[i];
          this.writeIndex = (this.writeIndex + 1) % this.capacity;
        }
        this.available += len;

        if (this.isBuffering && this.available >= this.prebufferSamples) {
          this.isBuffering = false;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const channel = output[0];
    const frameCount = channel.length;

    if (this.isBuffering || this.available === 0) {
      for (let i = 0; i < frameCount; i++) {
        this.lastSample *= 0.9;
        channel[i] = this.lastSample;
      }
      if (this.available === 0) {
        this.isBuffering = true;
        if (this.isPlaying) {
          this.isPlaying = false;
          this.port.postMessage({ type: 'idle' });
        }
      }
      return true;
    }

    if (!this.isPlaying) {
      this.isPlaying = true;
      this.port.postMessage({ type: 'playing' });
    }

    const toCopy = Math.min(frameCount, this.available);
    for (let i = 0; i < toCopy; i++) {
      const sample = this.buffer[this.readIndex];
      this.readIndex = (this.readIndex + 1) % this.capacity;
      channel[i] = sample;
      this.lastSample = sample;
    }
    this.available -= toCopy;

    if (toCopy < frameCount) {
      for (let i = toCopy; i < frameCount; i++) {
        this.lastSample *= 0.9;
        channel[i] = this.lastSample;
      }
      this.prebufferSamples = this.rebufferSamples;
      this.isBuffering = true;
      if (this.isPlaying) {
        this.isPlaying = false;
        this.port.postMessage({ type: 'idle' });
      }
    }

    return true;
  }
}

registerProcessor('pcm-player-processor', PcmPlayerProcessor);
