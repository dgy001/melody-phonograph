# 旋律留声 · Melody Phonograph

Turn a sung melody into editable MIDI. Compare plain notes with an expressive export that preserves pitch bends, then audition the result on piano, guitar or violin.

![Pitch roll generated from the included synthetic melody](docs/preview.webp)

## First run

Use Python 3.11–3.13 with `ffmpeg` on your PATH. Some systems require a C++ compiler to build TinySoundFont. From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-rendering.txt
python scripts/prepare_assets.py --download
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

打开 [本机页面](http://127.0.0.1:8000/)，从右上角「更多选项」选择「试试示例 · 合成旋律」。等待音高轨迹出现，再试听并保存 MIDI。整个示例无需麦克风。

## What gets installed

The [asset helper](scripts/prepare_assets.py) downloads about 394 MB from the original publishers only when given `--download`. It verifies SHA-256 checksums and builds the modified piano bank locally. Files already in place are checked before use. An unexpected version stops the process.

| Local path | Role |
| --- | --- |
| `models/rmvpe.onnx` | Pitch tracking |
| `soundfonts/GeneralUser-GS.sf2` | Original reference bank |
| `soundfonts/Melody-GS.sf2` | Generated bank used by the preview renderer |

For an offline install, place the first two files at those paths and run `python scripts/prepare_assets.py` without the download flag. See [sources and licenses](THIRD_PARTY.md) for versions and attribution. The original bank stays untouched.

## Verify

Run `python -m pytest -q` after setup. The full suite exercises pitch estimation, note timing, MIDI export, the three preview instruments and upload handling. For a quick check without model files, run `python -m pytest -q tests/test_cloud.py`.
