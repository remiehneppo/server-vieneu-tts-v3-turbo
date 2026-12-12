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
    this._peaks = null;
    this._progress = 0;
    this._accentColor = "#e05a1b";
    this._unplayedColor = "#b8bec6";
    this._borderColor = "#999";
    this.refreshColors();
    this.drawIdle();
  }

  refreshColors() {
    const resolve = (varName, fallback) => {
      const target = this.canvas;
      if (!target || !target.isConnected) return fallback;
      const prev = target.style.color;
      target.style.color = `var(${varName})`;
      const resolved = getComputedStyle(target).color;
      target.style.color = prev;
      return resolved || fallback;
    };
    this._accentColor = resolve("--accent", "#c2410c");
    this._unplayedColor = resolve("--bar-unplayed", "#a1a1aa");
    this._borderColor = resolve("--border-strong", "#71717a");
  }

  attachAnalyser(analyser) {
    this.analyser = analyser;
    this._data = new Uint8Array(analyser.frequencyBinCount);
    this._peaks = null;
    this._progress = 0;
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
    this.redraw();
  }

  setProgress(ratio) {
    const clamped = Math.max(0, Math.min(1, Number(ratio) || 0));
    if (Math.abs(clamped - this._progress) < 0.002 && this._peaks) return;
    this._progress = clamped;
    if (!this.analyser && this._peaks) {
      this.renderStaticPeaks();
    }
  }

  redraw() {
    if (this.analyser) return;
    if (this._peaks) {
      this.renderStaticPeaks();
    } else {
      this.drawIdle();
    }
  }

  drawIdle() {
    const { canvas, ctx } = this;
    if (!ctx) return;
    this._peaks = null;
    this._progress = 0;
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

  renderStaticPeaks() {
    const { canvas, ctx, _peaks } = this;
    if (!ctx || !_peaks) return;
    this.refreshColors();
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const bars = _peaks.length;
    const barW = Math.max(3, Math.floor(width / bars) - 3);
    for (let i = 0; i < bars; i++) {
      const peak = _peaks[i];
      const barH = Math.max(3, Math.round(peak * (height - 6)));
      const x = Math.round((i / bars) * width);
      const y = Math.round((height - barH) / 2);
      ctx.fillStyle = this._progress > 0 && i / bars <= this._progress
        ? this._accentColor
        : this._unplayedColor;
      ctx.fillRect(x, y, barW, barH);
    }

    if (this._progress > 0 && this._progress < 1) {
      const playheadX = Math.round(width * this._progress);
      ctx.fillStyle = this._accentColor;
      ctx.fillRect(playheadX, 0, 2, height);
    }
  }

  drawFromPcm16(pcmBytes) {
    const { canvas, ctx } = this;
    if (!ctx) return;
    if (!pcmBytes || pcmBytes.length < 2) {
      this.drawIdle();
      return;
    }

    const sampleCount = Math.floor(pcmBytes.length / 2);
    const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, sampleCount * 2);
    const bars = 72;
    const samplesPerBar = Math.max(1, Math.floor(sampleCount / bars));
    // Stride inside large clips so scanning long audio stays within <2ms
    const stride = Math.max(1, Math.floor(samplesPerBar / 64));
    const peaks = new Float32Array(bars);

    for (let i = 0; i < bars; i++) {
      let peak = 0;
      const start = i * samplesPerBar;
      const end = Math.min(sampleCount, start + samplesPerBar);
      for (let j = start; j < end; j += stride) {
        const amp = Math.abs(view.getInt16(j * 2, true)) / 32768;
        if (amp > peak) peak = amp;
      }
      peaks[i] = peak;
    }
    this._peaks = peaks;
    this._progress = 0;
    this.renderStaticPeaks();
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

const TRANSPORT_RATES = [1.0, 1.25, 1.5, 0.75];

function fmtClock(sec) {
  const safe = Math.max(0, Math.floor(Number(sec) || 0));
  const mins = String(Math.floor(safe / 60)).padStart(2, "0");
  const secs = String(safe % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

export class AudioTransportController {
  constructor({
    audioEl,
    playBtn,
    playIcon,
    waveformWrap,
    canvas,
    timeEl,
    rateBtn,
    downloadLink,
    pcmNoteEl,
    onBeforePlay,
  }) {
    this.audioEl = audioEl;
    this.playBtn = playBtn;
    this.playIcon = playIcon;
    this.waveformWrap = waveformWrap;
    this.visualizer = canvas ? new WaveformVisualizer(canvas) : null;
    this.timeEl = timeEl;
    this.rateBtn = rateBtn;
    this.downloadLink = downloadLink;
    this.pcmNoteEl = pcmNoteEl;
    this.onBeforePlay = onBeforePlay || null;
    this._rateIdx = 0;

    this._bindEvents();
    this.updatePlayVisual(false);
    this.updateTime();
  }

  _bindEvents() {
    const audio = this.audioEl;
    if (!audio) return;

    this.playBtn?.addEventListener("click", async () => {
      if (!audio.src) return;
      if (audio.paused) {
        if (this.onBeforePlay) await this.onBeforePlay();
        audio.play().catch(() => {});
      } else {
        audio.pause();
      }
    });

    audio.addEventListener("play", () => this.updatePlayVisual(true));
    audio.addEventListener("pause", () => this.updatePlayVisual(false));
    audio.addEventListener("ended", () => {
      this.updatePlayVisual(false);
      this.updateTime();
    });
    audio.addEventListener("loadedmetadata", () => this.updateTime());
    audio.addEventListener("timeupdate", () => this.updateTime());

    this.waveformWrap?.addEventListener("click", (ev) => {
      if (!audio.src) return;
      const rect = this.waveformWrap.getBoundingClientRect();
      if (rect.width <= 0) return;
      this.scrubToRatio((ev.clientX - rect.left) / rect.width);
    });

    this.waveformWrap?.addEventListener("keydown", (ev) => {
      if (!audio.src || !Number.isFinite(audio.duration) || audio.duration <= 0) return;
      const curRatio = audio.currentTime / audio.duration;
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        this.scrubToRatio(curRatio + 0.05);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        this.scrubToRatio(curRatio - 0.05);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        this.scrubToRatio(0);
      } else if (ev.key === "End") {
        ev.preventDefault();
        this.scrubToRatio(1);
      }
    });

    this.rateBtn?.addEventListener("click", () => {
      this._rateIdx = (this._rateIdx + 1) % TRANSPORT_RATES.length;
      const r = TRANSPORT_RATES[this._rateIdx];
      this.rateBtn.textContent = `${r}×`;
      audio.playbackRate = r;
    });
  }

  scrubToRatio(ratio) {
    const audio = this.audioEl;
    if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) return;
    const clamped = Math.max(0, Math.min(1, ratio));
    audio.currentTime = clamped * audio.duration;
    this.updateTime();
  }

  updatePlayVisual(playing) {
    if (this.playBtn) {
      this.playBtn.setAttribute("aria-label", playing ? "Tạm dừng audio" : "Phát audio");
    }
    if (this.playIcon) {
      this.playIcon.innerHTML = playing
        ? '<rect x="3.5" y="3" width="3.2" height="10" rx="0.8" /><rect x="9.3" y="3" width="3.2" height="10" rx="0.8" />'
        : '<path d="M4.5 3.2l8 4.8-8 4.8V3.2z" />';
    }
  }

  updateTime() {
    const audio = this.audioEl;
    if (!audio) return;
    const cur = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
    const dur = Number.isFinite(audio.duration) ? audio.duration : 0;
    const text = `${fmtClock(cur)} / ${fmtClock(dur)}`;
    if (this.timeEl) this.timeEl.textContent = text;
    const pct = dur > 0 ? Math.min(1, Math.max(0, cur / dur)) : 0;
    this.visualizer?.setProgress(pct);
    if (this.waveformWrap) {
      this.waveformWrap.setAttribute("aria-valuenow", String(Math.round(pct * 100)));
      this.waveformWrap.setAttribute("aria-valuetext", text);
    }
  }

  setPlayable(enabled) {
    if (this.playBtn) this.playBtn.disabled = !enabled;
  }

  async load({ playbackUrl, downloadUrl, downloadName, format = "wav", blob = null, autoplay = false } = {}) {
    if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.src = playbackUrl || "";
      this.audioEl.playbackRate = TRANSPORT_RATES[this._rateIdx];
    }
    if (this.pcmNoteEl) {
      this.pcmNoteEl.hidden = format !== "pcm";
    }
    if (this.downloadLink) {
      if (downloadUrl) {
        this.downloadLink.href = downloadUrl;
        if (downloadName) this.downloadLink.download = downloadName;
        this.downloadLink.setAttribute("aria-disabled", "false");
      } else {
        this.downloadLink.href = "#";
        this.downloadLink.setAttribute("aria-disabled", "true");
      }
    }
    this.setPlayable(Boolean(playbackUrl));
    this.updatePlayVisual(false);
    this.updateTime();
    if (this.visualizer && blob) {
      await this.visualizer.drawFromBlob(blob, format);
    }
    if (autoplay && this.audioEl && playbackUrl) {
      this.audioEl.play().catch(() => {});
    }
  }

  reset() {
    if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.removeAttribute("src");
      this.audioEl.load();
    }
    if (this.pcmNoteEl) this.pcmNoteEl.hidden = true;
    if (this.downloadLink) {
      this.downloadLink.href = "#";
      this.downloadLink.setAttribute("aria-disabled", "true");
    }
    this.setPlayable(false);
    this.updatePlayVisual(false);
    this.visualizer?.drawIdle();
    this.updateTime();
  }
}
