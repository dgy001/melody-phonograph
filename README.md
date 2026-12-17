# 🎵 Melody Phonograph (`旋律留声`)

> **Hum a tune into your microphone, watch your continuous pitch trajectory come alive, and synthesize expressive piano, guitar, or violin MIDI—complete with continuous pitch bends.**
>
> *哼唱一段旋律，实时看见音高轨迹，并转成带连续滑音（Pitch Bend）的钢琴 / 吉他 / 小提琴 MIDI。*

Standard audio-to-MIDI tools aggressively quantize everything onto a rigid piano grid—killing vibrato, slides, and human expression. **Melody Phonograph** measures time in continuous seconds and maps continuous vocal pitch contours via **RMVPE** into expressive multi-instrument MIDI with `±12`-semitone pitch bends.

---

### ✨ Highlights

* **Browser Mic Recording or Audio Import:** Supports WAV, MP3, M4A, and WebM (up to 3 minutes / 60 MB via `ffmpeg`).
* **Continuous Pitch Trajectory Roll:** Custom HTML5 pitch-roll & Web Worker visualizer showing raw pitch contour alongside extracted notes.
* **Three Built-In Instruments:** Switch seamlessly between Piano, Guitar, and Violin rendering.

---

### 🚀 Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

#### Model & SoundFont Setup
Large model weights and SoundFonts are excluded from git (`>40 MB`):
1. Place the RMVPE ONNX pitch-tracking model at `models/rmvpe.onnx`.
2. *(Optional for local WAV rendering)* Place a GeneralUser-GS compatible SoundFont at `soundfonts/GeneralUser-GS.sf2`.
3. Ensure `ffmpeg` is installed on your `PATH`.
