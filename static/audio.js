export function concatUint8Arrays(chunks) {
  let total = 0;
  for (const c of chunks) {
    total += c.length;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

export function encodePcm16ToWav(pcmBytes, sampleRate) {
  const evenLen = pcmBytes.length - (pcmBytes.length % 2);
  const buffer = new ArrayBuffer(44 + evenLen);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + evenLen, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, evenLen, true);

  new Uint8Array(buffer, 44).set(pcmBytes.subarray(0, evenLen));
  return new Blob([buffer], { type: "audio/wav" });
}

export async function createPlayableAudioBlob(blob, format, sampleRate) {
  if (!blob) return null;
  if (String(format || "wav").toLowerCase() === "wav") {
    return blob;
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  return encodePcm16ToWav(bytes, sampleRate || 48000);
}

export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const idx = result.indexOf(",");
      resolve(idx >= 0 ? result.slice(idx + 1) : result);
    };
    reader.onerror = () => reject(reader.error || new Error("Không đọc được file audio."));
    reader.readAsDataURL(blob);
  });
}

export class WaveformVisualizer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.analyser = null;
    this.rafId = null;
    this._data = null;
    this._accentColor = "#0f9d58";
    this._borderColor = "#999";
    this.refreshColors();
    this.drawIdle();
  }

  refreshColors() {
    const styles = getComputedStyle(document.documentElement);
    this._accentColor = styles.getPropertyValue("--accent").trim() || "#0f9d58";
    this._borderColor = styles.getPropertyValue("--border-strong").trim() || "#999";
  }

  attachAnalyser(analyser) {
    this.analyser = analyser;
    this._data = new Uint8Array(analyser.frequencyBinCount);
    this.refreshColors();
    if (!this.rafId) {
      this._loop();
    }
  }

  detach() {
    this.analyser = null;
    this._data = null;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.drawIdle();
  }

  drawIdle() {
    const { canvas, ctx } = this;
    if (!ctx) return;
    this.refreshColors();
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = this._borderColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, Math.floor(height / 2) + 0.5);
    ctx.lineTo(width, Math.floor(height / 2) + 0.5);
    ctx.stroke();
  }

  drawFromPcm16(pcmBytes) {
    const { canvas, ctx } = this;
    if (!ctx) return;
    if (!pcmBytes || pcmBytes.length < 2) {
      this.drawIdle();
      return;
    }
    this.refreshColors();

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = this._accentColor;

    const sampleCount = Math.floor(pcmBytes.length / 2);
    const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, sampleCount * 2);
    const bars = 64;
    const samplesPerBar = Math.max(1, Math.floor(sampleCount / bars));
    const barW = Math.max(2, Math.floor(width / bars) - 2);
    // Stride inside large clips so scanning long audio stays within <2ms
    const stride = Math.max(1, Math.floor(samplesPerBar / 64));

    for (let i = 0; i < bars; i++) {
      let peak = 0;
      const start = i * samplesPerBar;
      const end = Math.min(sampleCount, start + samplesPerBar);
      for (let j = start; j < end; j += stride) {
        const amp = Math.abs(view.getInt16(j * 2, true)) / 32768;
        if (amp > peak) peak = amp;
      }
      const barH = Math.max(3, Math.round(peak * (height - 8)));
      const x = Math.round((i / bars) * width);
      const y = Math.round((height - barH) / 2);
      ctx.fillRect(x, y, barW, barH);
    }
  }

  async drawFromBlob(blob, format = "wav") {
    if (!blob) {
      this.drawIdle();
      return;
    }
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let pcm = bytes;
    const isWav =
      String(format).toLowerCase() === "wav" ||
      (bytes.length >= 12 &&
        bytes[0] === 0x52 &&
        bytes[1] === 0x49 &&
        bytes[2] === 0x46 &&
        bytes[3] === 0x46);
    if (isWav && bytes.length > 44) {
      pcm = bytes.subarray(44);
    }
    this.drawFromPcm16(pcm);
  }

  _loop() {
    if (!this.analyser || !this.ctx || !this._data) {
      this.rafId = null;
      return;
    }
    const { canvas, ctx, analyser } = this;
    const bufferLen = this._data.length;
    analyser.getByteTimeDomainData(this._data);

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = this._accentColor;

    const bars = 64;
    const step = Math.max(1, Math.floor(bufferLen / bars));
    const barW = Math.max(2, Math.floor(width / bars) - 2);

    for (let i = 0; i < bars; i++) {
      let peak = 0;
      const start = i * step;
      for (let j = 0; j < step && start + j < bufferLen; j++) {
        const amp = Math.abs(this._data[start + j] - 128) / 128;
        if (amp > peak) peak = amp;
      }
      const barH = Math.max(3, Math.round(peak * (height - 8)));
      const x = Math.round((i / bars) * width);
      const y = Math.round((height - barH) / 2);
      ctx.fillRect(x, y, barW, barH);
    }

    this.rafId = requestAnimationFrame(() => this._loop());
  }
}

export class RealtimePcmPlayer {
  constructor(sampleRate, visualizer = null) {
    this.sampleRate = sampleRate;
    this.visualizer = visualizer;
    this.chunks = [];
    this.totalBytes = 0;
    this.carry = null;
    this.stopped = false;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx({ sampleRate });
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.analyser.connect(this.ctx.destination);
    this.nextTime = this.ctx.currentTime + 0.03;

    if (this.visualizer) {
      this.visualizer.attachAnalyser(this.analyser);
    }
  }

  async resume() {
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
  }

  pushPcmChunk(rawBytes) {
    if (this.stopped || !rawBytes || rawBytes.length === 0) return;

    let bytes = rawBytes;
    if (this.carry !== null) {
      const joined = new Uint8Array(1 + rawBytes.length);
      joined[0] = this.carry;
      joined.set(rawBytes, 1);
      bytes = joined;
      this.carry = null;
    }
    if (bytes.length % 2 !== 0) {
      this.carry = bytes[bytes.length - 1];
      bytes = bytes.subarray(0, bytes.length - 1);
    }
    if (bytes.length === 0) return;

    const copy = new Uint8Array(bytes.length);
    copy.set(bytes);
    this.chunks.push(copy);
    this.totalBytes += copy.length;

    const sampleCount = copy.length / 2;
    const view = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
    const buffer = this.ctx.createBuffer(1, sampleCount, this.sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < sampleCount; i++) {
      channel[i] = view.getInt16(i * 2, true) / 32768.0;
    }

    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.analyser);
    src.onended = () => {
      try {
        src.disconnect();
      } catch {
        // Ignore already disconnected node
      }
    };
    const startAt = Math.max(this.ctx.currentTime + 0.01, this.nextTime);
    src.start(startAt);
    this.nextTime = startAt + buffer.duration;
  }

  remainingMs() {
    if (this.stopped || !this.ctx) return 0;
    return Math.max(0, (this.nextTime - this.ctx.currentTime) * 1000);
  }

  toWavBlob() {
    return encodePcm16ToWav(concatUint8Arrays(this.chunks), this.sampleRate);
  }

  toRawPcmBlob() {
    return new Blob([concatUint8Arrays(this.chunks)], { type: "audio/pcm" });
  }

  durationSec() {
    return this.totalBytes / (this.sampleRate * 2);
  }

  async stop() {
    this.stopped = true;
    this.chunks = [];
    this.carry = null;
    if (this.visualizer) {
      this.visualizer.detach();
      this.visualizer = null;
    }
    try {
      if (this.analyser) {
        this.analyser.disconnect();
      }
    } catch {
      // Ignore disconnect errors
    }
    try {
      await this.ctx.close();
    } catch {
      // Ignore close errors
    }
  }
}

export class MicRecorder {
  constructor() {
    this.stream = null;
    this.ctx = null;
    this.source = null;
    this.processor = null;
    this.buffers = [];
    this.sampleRate = 48000;
    this.recording = false;
    this._timerId = null;
    this._startedAt = 0;
  }

  async start({ onTick } = {}) {
    this.buffers = [];
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();
    this.sampleRate = this.ctx.sampleRate;
    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.processor = this.ctx.createScriptProcessor(4096, 1, 1);
    this.processor.onaudioprocess = (ev) => {
      if (!this.recording) return;
      const input = ev.inputBuffer.getChannelData(0);
      this.buffers.push(new Float32Array(input));
    };
    this.source.connect(this.processor);
    this.processor.connect(this.ctx.destination);
    this.recording = true;
    this._startedAt = performance.now();
    if (typeof onTick === "function") {
      onTick(0);
      this._timerId = setInterval(() => {
        if (!this.recording) return;
        onTick((performance.now() - this._startedAt) / 1000);
      }, 200);
    }
  }

  async stop() {
    this.recording = false;
    if (this._timerId) {
      clearInterval(this._timerId);
      this._timerId = null;
    }
    try {
      if (this.processor) {
        this.processor.onaudioprocess = null;
        this.processor.disconnect();
      }
      if (this.source) this.source.disconnect();
      if (this.stream) {
        for (const track of this.stream.getTracks()) track.stop();
      }
      if (this.ctx) await this.ctx.close();
    } catch {
      // Ignore cleanup errors
    } finally {
      this.processor = null;
      this.source = null;
      this.stream = null;
      this.ctx = null;
    }

    let total = 0;
    for (const b of this.buffers) total += b.length;
    const pcmBytes = new Uint8Array(total * 2);
    const view = new DataView(pcmBytes.buffer);
    let offset = 0;
    for (const b of this.buffers) {
      for (let i = 0; i < b.length; i++) {
        const clamped = Math.max(-1, Math.min(1, b[i]));
        view.setInt16(offset, Math.round(clamped * 32767), true);
        offset += 2;
      }
    }
    this.buffers = [];
    return encodePcm16ToWav(pcmBytes, this.sampleRate);
  }
}
