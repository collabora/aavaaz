class MeetingAudio extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(2048);
    this.offset = 0;
    this.running = true;
    this.port.onmessage = ({ data }) => {
      if (data === "flush") {
        this.running = false;
        this.emit();
        this.port.postMessage("flushed");
      }
    };
  }

  emit() {
    if (!this.offset) return;
    const pcm = this.buffer.slice(0, this.offset);
    this.port.postMessage(pcm.buffer, [pcm.buffer]);
    this.offset = 0;
  }

  process(inputs) {
    if (!this.running) return true;
    const channel = inputs[0][0];
    if (!channel) return true;
    for (const sample of channel) {
      this.buffer[this.offset++] = sample;
      if (this.offset === this.buffer.length) this.emit();
    }
    return true;
  }
}

registerProcessor("meeting-audio", MeetingAudio);
