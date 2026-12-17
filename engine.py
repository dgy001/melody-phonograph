"""Single-voice transcription. Time is measured in seconds, never quantized to beats."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable
import io
import math
import subprocess

import librosa
import mido
import numpy as np
import onnxruntime as ort
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

ROOT = Path(__file__).parent
SR = 16000
HOP = 160
DT = HOP / SR
BEND_RANGE = 12
MAX_SECONDS = 180
INSTRUMENTS = {"piano": (0, "钢琴"), "guitar": (24, "吉他"), "violin": (40, "小提琴")}
Progress = Callable[[float, str], None]


def instrument_asset(asset: str, instrument: str) -> str:
    if instrument not in INSTRUMENTS:
        raise ValueError("未知音色")
    if instrument == "piano" or asset == "source.wav":
        return asset
    path = Path(asset)
    return f"{path.stem}-{instrument}{path.suffix}"


def decode_audio(path: Path) -> np.ndarray:
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
             "-i", str(path), "-t", str(MAX_SECONDS + 1), "-vn", "-ac", "1", "-ar", str(SR),
             "-f", "f32le", "pipe:1"], capture_output=True, timeout=45,
        )
    except FileNotFoundError as exc:
        raise ValueError("找不到音频解码工具，请重新运行启动文件。") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("这段文件读取时间过长，请换成 WAV 或 MP3 再试。") from exc
    if result.returncode or not result.stdout:
        raise ValueError("无法读取这个音频文件，请试试 WAV、MP3、M4A 或 WebM。")
    y = np.frombuffer(result.stdout, dtype="<f4").copy()
    if len(y) > MAX_SECONDS * SR:
        raise ValueError(f"音频超过 {MAX_SECONDS // 60} 分钟，请先截取需要的片段。")
    if len(y) < SR * .2:
        raise ValueError("录音太短了，请录至少半秒。")
    if not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-5:
        raise ValueError("这段录音没有声音，请检查麦克风后重试。")
    return y


@lru_cache(maxsize=1)
def model_session() -> ort.InferenceSession:
    model = ROOT / "models/rmvpe.onnx"
    if not model.exists():
        raise ValueError("音高识别文件缺失，请重新运行启动文件。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def pitch_centers(salience: np.ndarray) -> np.ndarray:
    """Follow salience peaks over time instead of flipping between harmonics.

    Real jumps remain possible when their acoustic evidence exceeds the finite
    transition cost. Unvoiced gaps reset the path; no musical scale is imposed.
    """
    chosen = salience.argmax(axis=1)
    confidence = salience.max(axis=1)
    for left, right in regions(confidence >= .1):
        candidates, links, cost = [], [], None
        for row in salience[left:right]:
            peaks = find_peaks(row, height=max(.01, float(row.max())*.02), distance=4)[0]
            peaks = np.unique(np.r_[peaks, row.argmax()])
            keys = peaks[np.argsort(row[peaks])[-8:]]
            emission = -np.log(np.maximum(row[keys], 1e-7))
            if cost is None:
                cost = emission
                parents = np.zeros(len(keys), dtype=int)
            else:
                # RMVPE bins are 20 cents apart. Cap the jump cost so strong
                # acoustic evidence can retain an intentional octave leap.
                transition = np.minimum(abs(candidates[-1][:, None]-keys[None, :])*.16, 4.)
                paths = cost[:, None]+transition
                parents = paths.argmin(axis=0)
                cost = emission+paths[parents, np.arange(len(keys))]
            candidates.append(keys)
            links.append(parents)
        state = int(cost.argmin())
        for i in range(right-left-1, -1, -1):
            chosen[left+i] = candidates[i][state]
            state = int(links[i][state])
    return chosen


def extract_pitch(y: np.ndarray, method: str, progress: Progress) -> tuple[np.ndarray, np.ndarray]:
    if method == "pyin":
        # pYIN estimates the waveform period directly and uses temporal continuity.
        progress(.18, "正在分析声音的振动周期…")
        f0, voiced, confidence = librosa.pyin(
            y, sr=SR, fmin=65.4, fmax=2093, frame_length=2048,
            hop_length=HOP, fill_na=0,
        )
        return f0, confidence

    # RMVPE: 128 HTK mel bands, log magnitude, 10 ms hop. Match the
    # published inference convention (centered, reflect-padded STFT).
    session = model_session()
    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP, pad_mode="reflect"))
    basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
    mel = np.log(np.maximum(basis @ spec, 1e-5)).astype(np.float32)
    frame_count = mel.shape[1]
    chunks = []
    # Bounded memory with overlapping context. Discard context outputs to avoid
    # duplicate frames and artificial note boundaries at chunk joins.
    block, context = 800, 64
    for start in range(0, frame_count, block):
        left, right = max(0, start-context), min(frame_count, start+block+context)
        chunk = mel[:, left:right]
        padded = np.pad(chunk, ((0, 0), (0, (-chunk.shape[1]) % 32)), mode="reflect")
        hidden = session.run(None, {session.get_inputs()[0].name: padded[None]})[0][0]
        chunks.append(hidden[start-left:min(start+block, frame_count)-left])
        progress(.18+.53*min(start+block, frame_count)/frame_count, "正在追踪旋律的音高变化…")
    salience = np.concatenate(chunks)
    centers = pitch_centers(salience)
    # Out-of-range weights are zero, rather than repeatedly counting edge bins.
    padded = np.pad(salience, ((0, 0), (4, 4)))
    indices = centers[:, None] + np.arange(9)[None, :]
    weights = np.take_along_axis(padded, indices, axis=1)
    cents_map = np.pad(20*np.arange(360)+1997.3794084376191, (4, 4))
    cents = (weights*cents_map[indices]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-8)
    confidence = salience.max(axis=1)
    f0 = 10*2**(cents/1200)
    f0[confidence < .1] = 0
    # RMVPE sometimes misses low, nearly sinusoidal instruments. Fall back to
    # high-confidence waveform periodicity only in those unvoiced regions.
    # Run the reference estimator on short gaps with context, not the full file.
    missing = confidence < .1
    candidates = []
    for a, b in regions(missing):
        if b-a >= 5:
            left, right = max(0, a-24), min(len(f0), b+24)
            if candidates and left <= candidates[-1][1]:
                candidates[-1] = (candidates[-1][0], right)
            else:
                candidates.append((left, right))
    for left, right in candidates:
        clip = y[left*HOP:min(len(y), right*HOP)]
        if len(clip) < 1024 or np.max(np.abs(clip)) < .015:
            continue
        direct, voiced, probability = librosa.pyin(
            clip, sr=SR, fmin=65.4, fmax=2093, frame_length=2048,
            hop_length=HOP, fill_na=0,
        )
        count = min(right-left, len(direct))
        indexes = np.arange(left, left+count)
        accept = missing[indexes] & (probability[:count] >= .8) & (direct[:count] > 0)
        f0[indexes[accept]] = direct[:count][accept]
    return f0, confidence


def regions(mask: np.ndarray):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def describe_notes(f0: np.ndarray, rms: np.ndarray, duration: float) -> tuple[list[dict], np.ndarray]:
    count = min(len(f0), len(rms), int(math.ceil(duration/DT)))
    f0, rms = f0[:count].copy(), rms[:count]
    peak = max(float(np.quantile(rms, .98)), 1e-7)
    mask = (f0 > 0) & (rms > max(1e-5, peak*.008))
    pitch = np.full(count, np.nan)
    pitch[mask] = librosa.hz_to_midi(f0[mask])
    # Only bridge tiny estimator dropouts with compatible endpoints. Real rests
    # and pitch jumps remain separate; no global grid or pitch correction.
    for a, b in list(regions(~mask)):
        if 0 < a < b < count and b-a <= 2 and abs(pitch[a-1]-pitch[b]) < .7 and np.min(rms[a:b]) > peak*.02:
            pitch[a:b] = np.linspace(pitch[a-1], pitch[b], b-a+2)[1:-1]
            mask[a:b] = True
    notes = []
    for a, b in regions(mask):
        if b-a < 5:
            pitch[a:b] = np.nan
            continue
        p = pitch[a:b]
        # Three frames reject isolated glitches without flattening vibrato.
        if len(p) >= 3:
            p = median_filter(p, size=3, mode="nearest")
        pitch[a:b] = p
        delta = np.abs(np.diff(p, prepend=p[0]))
        changes, _ = find_peaks(delta, height=.65, distance=7, prominence=.45)
        cuts = [a]
        for offset in changes:
            i = a+int(offset)
            if i-a >= 5 and b-i >= 5:
                before = np.median(p[max(0, offset-4):offset])
                after = np.median(p[offset:min(len(p), offset+4)])
                if abs(after-before) > .8:
                    cuts.append(i)
        # Repeated notes at the same pitch need a renewed attack, not a pitch jump.
        env = rms[a:b]
        minima, _ = find_peaks(-env, distance=8, prominence=max(peak*.04, 1e-5))
        for offset in minima:
            if offset < 5 or len(env)-offset < 5:
                continue
            before = np.max(env[max(0, offset-8):offset])
            after = np.max(env[offset+1:min(len(env), offset+9)])
            if env[offset] < min(before, after)*.42:
                cuts.append(a+int(offset))
        cuts = sorted(set(cuts + [b]))
        for left, right in zip(cuts, cuts[1:]):
            # Rare, very wide continuous glides need another anchor to stay
            # within the explicitly declared pitch-bend sensitivity.
            subcuts = [left]
            anchor = float(pitch[left])
            for i in range(left+1, right):
                if abs(pitch[i]-anchor) > BEND_RANGE-1 and i-subcuts[-1] >= 5:
                    subcuts.append(i)
                    anchor = float(pitch[i])
            subcuts.append(right)
            for l, r in zip(subcuts, subcuts[1:]):
                values = pitch[l:r]
                base = int(np.clip(round(float(np.median(values))), 0, 127))
                if np.max(np.abs(values-base)) >= BEND_RANGE:
                    base = int(np.clip(round((float(values.min())+float(values.max()))/2), 0, 127))
                note_rms = float(np.quantile(rms[l:r], .85))
                # A single global amplitude scale keeps quiet notes quiet.
                velocity = int(np.clip(round(110*(note_rms/peak)**.55), 25, 120))
                expression = np.clip(np.round(115*rms[l:r]/max(note_rms, 1e-7)), 0, 127).astype(int)
                notes.append({
                    "start": round(l*DT, 5), "end": round(min(r*DT, duration), 5),
                    "pitch": base, "velocity": velocity,
                    "curve": [[round((l+k)*DT, 5), round(float(v), 4), int(expression[k])] for k, v in enumerate(values)],
                })
    # Quiet, short, remote-pitch fragments near a much stronger phrase are
    # commonly accompaniment leaking through a pause. Keep sustained phrases
    # and nearby grace notes; discard only fragments meeting all three tests.
    strong = [n for n in notes if n["end"]-n["start"] >= .35 and n["velocity"] >= 85]
    kept = []
    for note in notes:
        nearby = [n for n in strong if min(abs(n["start"]-note["end"]), abs(note["start"]-n["end"])) < .65]
        reject = note["end"]-note["start"] < .3 and note["velocity"] < 65 and nearby and min(abs(note["pitch"]-n["pitch"]) for n in nearby) >= 12
        if reject:
            pitch[round(note["start"]/DT):round(note["end"]/DT)] = np.nan
        else:
            kept.append(note)
    return kept, pitch


def discrete_notes(notes: list[dict]) -> list[dict]:
    """Represent the full pitch trajectory using ordinary note on/off events.

    A centered 70 ms median rejects brief pitch spikes without delaying the
    melody. It is applied within each detected attack, never across rests or
    repeated notes. Hysteresis prevents chatter at a semitone boundary. Times
    remain on the original curve; expression is folded into note velocity.
    """
    result = []
    for note in notes:
        curve = note.get("curve") or [[note["start"], note["pitch"], 127]]
        pitches = np.asarray([frame[1] for frame in curve])
        # A centered median preserves a directional glide, unlike merging
        # whole phrases into their loudest or most frequent key.
        pitches = median_filter(pitches, size=min(7, len(curve)//2*2+1), mode="nearest")
        current = int(np.clip(round(pitches[0]), 0, 127))
        cuts = [(0, current)]
        for i, pitch in enumerate(pitches[1:], 1):
            target = int(np.clip(round(pitch), 0, 127))
            if target != current and abs(pitch-current) > .6:
                cuts.append((i, target))
                current = target
        for index, (left, pitch) in enumerate(cuts):
            right = cuts[index+1][0] if index+1 < len(cuts) else len(curve)
            start = note["start"] if left == 0 else curve[left][0]
            end = curve[right][0] if right < len(curve) else note["end"]
            if end <= start:
                continue
            expression = float(np.quantile([frame[2] for frame in curve[left:right]], .85))/127
            velocity = int(np.clip(round(note["velocity"]*expression**(1/1.8)), 1, 127))
            result.append({"start": start, "end": end, "pitch": pitch, "velocity": velocity})
    return result


def write_midi(notes: list[dict], path: Path, duration: float, expressive: bool = True) -> list[dict]:
    notes = notes if expressive else discrete_notes(notes)
    midi = mido.MidiFile(type=0, ticks_per_beat=960)
    track = mido.MidiTrack(); midi.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Melody - original timing", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    events = []
    def event(seconds, priority, msg):
        events.append((max(0, round(seconds*1920)), priority, msg))
    event(0, 0, mido.Message("program_change", program=INSTRUMENTS["piano"][0]))
    event(0, 1, mido.Message("control_change", control=7, value=100))
    for control in (91, 93):
        event(0, 1, mido.Message("control_change", control=control, value=0))
    if expressive:
        # Registered parameter 0 sets pitch-bend sensitivity in semitones/cents.
        for c, v in [(101, 0), (100, 0), (6, BEND_RANGE), (38, 0), (101, 127), (100, 127)]:
            event(0, 2, mido.Message("control_change", control=c, value=v))
    else:
        event(0, 2, mido.Message("pitchwheel", pitch=0))
        event(0, 2, mido.Message("control_change", control=11, value=127))
    for note in notes:
        start, end = note["start"], note["end"]
        event(end, 3, mido.Message("note_off", note=note["pitch"], velocity=0))
        event(start, 6, mido.Message("note_on", note=note["pitch"], velocity=note["velocity"]))
        last_bend, last_expr = None, None
        frames = note["curve"] if expressive else []
        for t, pitch, expr in frames:
            bend = int(np.clip(round((pitch-note["pitch"])/BEND_RANGE*8192), -8192, 8191))
            if bend != last_bend:
                event(t, 4, mido.Message("pitchwheel", pitch=bend)); last_bend = bend
            if expr != last_expr:
                event(t, 5, mido.Message("control_change", control=11, value=expr)); last_expr = expr
    # Reset after all notes have stopped, including when the last note ends at EOF.
    event(duration+.01, 7, mido.Message("pitchwheel", pitch=0))
    event(duration+.01, 8, mido.Message("control_change", control=123, value=0))
    last = 0
    for tick, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        track.append(msg.copy(time=tick-last)); last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.save(path)
    return notes


def midi_controls(path: Path, duration: float, sample_rate: int = 22050):
    """Decode the saved MIDI itself. Preview and exported file share the same events."""
    n = int((duration+.15)*sample_rate)
    freq = np.zeros(n, dtype=np.float64)
    amplitude = np.zeros(n, dtype=np.float64)
    current_note = None
    bend = 0; expression = 127; velocity = 0; sensitivity = 2
    rpn_msb = rpn_lsb = 127
    cursor = 0; seconds = 0.; attacks = []
    for msg in mido.MidiFile(path):
        seconds += msg.time
        end = min(n, round(seconds*sample_rate))
        if current_note is not None and end > cursor:
            freq[cursor:end] = 440*2**((current_note+bend/8192*sensitivity-69)/12)
            amplitude[cursor:end] = (velocity/127)**1.8*(expression/127)
        cursor = end
        if msg.type == "note_on" and msg.velocity:
            current_note, velocity = msg.note, msg.velocity
            attacks.append(end)
        elif msg.type == "note_off" or (msg.type == "note_on" and not msg.velocity):
            if msg.note == current_note:
                current_note = None
        elif msg.type == "pitchwheel":
            bend = msg.pitch
        elif msg.type == "control_change":
            if msg.control == 101: rpn_msb = msg.value
            elif msg.control == 100: rpn_lsb = msg.value
            elif msg.control == 6 and (rpn_msb, rpn_lsb) == (0, 0): sensitivity = msg.value
            elif msg.control == 11: expression = msg.value
            elif msg.control == 123: current_note = None
    return freq, amplitude, attacks


def set_midi_instrument(source: Path, target: Path, instrument: str):
    """Change only the instrument; preserve the melody, dynamics and timing."""
    midi = mido.MidiFile(source)
    for track in midi.tracks:
        for message in track:
            if message.type == "program_change":
                message.program = INSTRUMENTS[instrument][0]
    midi.save(target)


def render_midi(path: Path, duration: float) -> np.ndarray:
    """Play the exported MIDI through a sampled instrument, without added FX."""
    from tinysoundfont import Synth
    sr = 22050
    synth = Synth(samplerate=sr, gain=-6)
    sfid = synth.sfload(str(ROOT/"soundfonts/Melody-GS.sf2"), max_voices=64)
    # The bundled bank retains the piano samples but uses a shorter damper
    # release. TinySoundFont adds no reverb or chorus. The actual exported
    # MIDI supplies every note, velocity and pitch bend used in this preview.
    audio = np.zeros((int((duration+.35)*sr), 2), dtype=np.float32)
    cursor = 0
    seconds = 0.
    try:
        for msg in mido.MidiFile(path):
            seconds += msg.time
            end = min(len(audio), round(seconds*sr))
            if end > cursor:
                audio[cursor:end] = np.frombuffer(synth.generate(end-cursor), dtype=np.float32).reshape(-1, 2)
                cursor = end
            if msg.type == "program_change":
                synth.program_change(msg.channel, msg.program)
            elif msg.type == "note_on":
                synth.noteon(msg.channel, msg.note, msg.velocity) if msg.velocity else synth.noteoff(msg.channel, msg.note)
            elif msg.type == "note_off":
                synth.noteoff(msg.channel, msg.note)
            elif msg.type == "pitchwheel":
                synth.pitchbend(msg.channel, msg.pitch+8192)
            elif msg.type == "control_change":
                synth.control_change(msg.channel, msg.control, msg.value)
        if cursor < len(audio):
            audio[cursor:] = np.frombuffer(synth.generate(len(audio)-cursor), dtype=np.float32).reshape(-1, 2)
    finally:
        synth.sfunload(sfid)
    return audio


def transcribe(y: np.ndarray, directory: Path, method: str = "rmvpe", progress: Progress = lambda *_: None) -> dict:
    duration = len(y)/SR
    # Peak normalization helps quiet recordings without changing relative dynamics.
    normalized = (y/max(float(np.max(np.abs(y))), 1e-6)*.85).astype(np.float32)
    f0, confidence = extract_pitch(normalized, method, progress)
    rms = librosa.feature.rms(y=normalized, frame_length=640, hop_length=HOP, center=True)[0]
    notes, pitch = describe_notes(f0, rms, duration)
    if not notes:
        raise ValueError("没有找到稳定的旋律。可以靠近麦克风，哼一段更清楚的旋律再试。")
    progress(.78, "正在保留滑音、停顿和强弱…")
    write_midi(notes, directory/"melody.mid", duration, expressive=True)
    regular_notes = write_midi(notes, directory/"notes.mid", duration, expressive=False)
    progress(.89, "正在生成 MIDI 试听…")
    import soundfile as sf
    for i, instrument in enumerate(INSTRUMENTS):
        for midi_name, preview_name in [("melody.mid", "preview.wav"), ("notes.mid", "notes-preview.wav")]:
            midi_path = directory/instrument_asset(midi_name, instrument)
            if instrument != "piano":
                set_midi_instrument(directory/midi_name, midi_path, instrument)
            sf.write(directory/instrument_asset(preview_name, instrument), render_midi(midi_path, duration), 22050)
        progress(.89+.03*i, "正在准备"+INSTRUMENTS[instrument][1]+"试听…")
    sf.write(directory/"source.wav", y, SR)
    # Compact, actual waveform and pitch data for the interface.
    wave = [float(np.max(np.abs(x))) for x in np.array_split(y, min(600, len(y))) if len(x)]
    visible = [[round(i*DT, 3), round(float(p), 3) if np.isfinite(p) else None] for i,p in enumerate(pitch)]
    return {
        "duration": duration, "note_count": len(notes), "method": method,
        "notes": [{k:v for k,v in note.items() if k != "curve"} for note in notes],
        "regular_notes": regular_notes,
        "pitch": visible, "waveform": wave,
        "voiced_ratio": round(float(np.isfinite(pitch).mean()), 3),
    }
