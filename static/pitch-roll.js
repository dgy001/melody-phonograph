// A view of the existing transcription. Audio and exported MIDI are untouched.
class MelodyPitchRoll {
  constructor(container) {
    this.container = container;
    this.canvas = container.querySelector('canvas');
    this.ctx = this.canvas.getContext('2d');
    this.noteLabel = container.querySelector('#roll-note');
    this.caption = container.querySelector('#roll-caption');
    this.width = 0;
    this.height = 0;
    this.result = null;
    this.time = 0;
    this.pitch = null;
    new ResizeObserver(() => this.resize()).observe(container);
  }

  noteName(pitch) {
    const note = Math.round(pitch);
    return ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][((note % 12) + 12) % 12] + (Math.floor(note / 12) - 1);
  }

  resize() {
    this.width = this.container.clientWidth;
    this.height = this.container.clientHeight;
    if (!this.width || !this.height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 3);
    this.canvas.width = Math.round(this.width * ratio);
    this.canvas.height = Math.round(this.height * ratio);
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.draw();
  }

  update(result, continuous, time, pitch, caption) {
    if (result !== this.result || continuous !== this.continuous) {
      this.result = result;
      this.continuous = continuous;
      this.notes = result.regular_notes || result.notes || [];
      this.points = result.pitch || [];
      let low = Infinity, high = -Infinity;
      const pitches = continuous ? this.points.map(point => point[1]) : this.notes.map(note => note.pitch);
      for (const value of pitches) {
        if (Number.isFinite(value)) { low = Math.min(low, value); high = Math.max(high, value); }
      }
      if (!Number.isFinite(low)) { low = 60; high = 72; }
      const middle = (low + high) / 2;
      this.low = Math.floor(Math.min(low - 2, middle - 6));
      this.high = Math.ceil(Math.max(high + 2, middle + 6));
    }
    this.time = time;
    this.pitch = Number.isFinite(pitch) ? pitch : null;
    const name = this.pitch === null ? '—' : this.noteName(this.pitch);
    if (this.noteLabel.textContent !== name) this.noteLabel.textContent = name;
    this.caption.textContent = this.pitch === null ? caption : '当前音高';
    this.container.setAttribute('aria-label', `音高轨迹，${name === '—' ? caption : '当前音高 ' + name}`);
    this.draw();
  }

  // Binary search keeps a three-minute contour as cheap to draw as a short one.
  firstAt(items, time, getTime) {
    let low = 0, high = items.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (getTime(items[mid]) < time) low = mid + 1;
      else high = mid;
    }
    return low;
  }

  draw() {
    if (!this.result || !this.width || !this.height || this.container.hidden) return;
    const ctx = this.ctx, w = this.width, h = this.height;
    const left = w < 500 ? 40 : 52, right = w - 8;
    const top = h < 220 ? 56 : 74, bottom = h - 28;
    const plotWidth = right - left, plotHeight = bottom - top;
    if (plotWidth <= 0 || plotHeight <= 0) return;
    const row = plotHeight / (this.high - this.low + 1);
    const span = Math.max(4, Math.min(9, plotWidth / 105));
    const start = this.time - span * .26;
    const finish = start + span;
    const x = time => left + (time - start) / span * plotWidth;
    const y = pitch => top + (this.high - pitch + .5) * row;
    const head = x(this.time);
    const activeNote = this.pitch === null ? null : Math.round(this.pitch);
    this.container.style.setProperty('--playhead', `${head}px`);
    ctx.clearRect(0, 0, w, h);
    ctx.textBaseline = 'middle';
    ctx.font = '11px "Avenir Next", "PingFang SC", sans-serif';

    // Quiet keyboard rows provide a pitch reference without an extra panel.
    for (let note = this.low; note <= this.high; note++) {
      const center = y(note), black = [1,3,6,8,10].includes(((note % 12) + 12) % 12);
      ctx.fillStyle = note === activeNote ? '#ed694c10' : black ? '#59634c05' : '#fffef83d';
      ctx.fillRect(left, center - row / 2, plotWidth, row);
      ctx.strokeStyle = note % 12 === 0 ? '#c9cfbd' : '#dfe2d580';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(left, center + row / 2); ctx.lineTo(right, center + row / 2); ctx.stroke();
      if (row >= 15 || note % 12 === 0 || note === activeNote) {
        ctx.fillStyle = note === activeNote ? '#c94732' : black ? '#9a9e91' : '#747d69';
        ctx.textAlign = 'right';
        ctx.fillText(this.noteName(note), left - 12, center);
      }
      if (black && row >= 9) {
        ctx.fillStyle = note === activeNote ? '#ed694c' : '#b4baa7';
        ctx.fillRect(left - 5, center - Math.min(2, row * .12), 3, Math.min(4, row * .24));
      }
    }

    // Seconds, not beats: the recording has not been quantized.
    const tick = plotWidth / span < 65 ? 2 : 1;
    ctx.textAlign = 'center';
    for (let time = Math.max(0, Math.ceil(start / tick) * tick); time <= Math.min(finish, this.result.duration); time += tick) {
      const xx = x(time);
      ctx.strokeStyle = '#cfd5c74d';
      ctx.beginPath(); ctx.moveTo(xx, top); ctx.lineTo(xx, bottom); ctx.stroke();
      ctx.fillStyle = '#929987';
      ctx.fillText(`${Math.floor(time / 60)}:${String(time % 60).padStart(2, '0')}`, xx, bottom + 17);
    }

    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, plotWidth, plotHeight); ctx.clip();
    if (this.continuous) {
      const first = Math.max(0, this.firstAt(this.points, start, point => point[0]) - 1);
      ctx.lineWidth = Math.max(2, Math.min(3, row * .25));
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      // Separate past and future at the playhead; gaps stay gaps.
      for (const past of [true, false]) {
        ctx.save(); ctx.beginPath();
        ctx.rect(past ? left : head, top, past ? head - left : right - head, plotHeight); ctx.clip();
        ctx.strokeStyle = past ? '#dc9c85' : '#db7356';
        ctx.beginPath();
        let connected = false, previousTime = -Infinity;
        for (let i = first; i < this.points.length; i++) {
          const [time, pitch] = this.points[i];
          if (Number.isFinite(pitch)) {
            if (connected && time - previousTime < .03) ctx.lineTo(x(time), y(pitch));
            else ctx.moveTo(x(time), y(pitch));
            connected = true;
          } else connected = false;
          previousTime = time;
          if (time > finish) break;
        }
        ctx.stroke(); ctx.restore();
      }
    } else {
      const first = this.firstAt(this.notes, start, note => note.end);
      for (let i = first; i < this.notes.length; i++) {
        const note = this.notes[i];
        if (note.start > finish) break;
        const xx = x(note.start), width = x(note.end) - xx;
        const height = Math.max(2, Math.min(24, row * .7));
        const active = this.time >= note.start && this.time < note.end;
        ctx.fillStyle = active ? '#e86649' : note.end <= this.time ? '#ddb6a5' : '#efb293';
        ctx.beginPath(); ctx.roundRect(xx, y(note.pitch) - height / 2, Math.max(1, width), height, Math.min(4, width / 2, height / 2)); ctx.fill();
        // Onsets remain visible even when adjacent notes share a pitch.
        if (width > 5) { ctx.fillStyle = active ? '#c94732' : '#d28d71'; ctx.fillRect(xx, y(note.pitch) - height / 2, 2, height); }
        if (width > 39 && height >= 14) {
          ctx.save(); ctx.beginPath(); ctx.rect(xx + 3, y(note.pitch) - height / 2, width - 6, height); ctx.clip();
          ctx.fillStyle = active ? '#fffdf7' : '#7e4d3c'; ctx.textAlign = 'left';
          ctx.fillText(this.noteName(note.pitch), Math.max(left + 4, xx + 8), y(note.pitch));
          ctx.restore();
        }
      }
    }
    ctx.restore();

    ctx.strokeStyle = '#ed694c'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(head, top - 8); ctx.lineTo(head, bottom + 2); ctx.stroke();
    ctx.fillStyle = '#ed694c';
    ctx.beginPath(); ctx.moveTo(head - 4, top - 10); ctx.lineTo(head + 4, top - 10); ctx.lineTo(head, top - 5); ctx.fill();
    if (this.pitch !== null) {
      ctx.beginPath(); ctx.arc(head, y(this.pitch), 5, 0, Math.PI * 2);
      ctx.fillStyle = '#fffef8'; ctx.fill(); ctx.lineWidth = 2.5; ctx.stroke();
    }
  }
}
