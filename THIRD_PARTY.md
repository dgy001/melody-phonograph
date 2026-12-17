# Sources and attribution

## Pitch estimation

- RMVPE: *A Robust Model for Vocal Pitch Estimation in Polyphonic Music*, Dream-High/RMVPE, https://github.com/Dream-High/RMVPE, https://arxiv.org/abs/2306.15412 . Original reference implementation: Apache-2.0. This app implements its own NumPy/librosa preprocessing and ONNX inference wrapper; no Applio/RVC Python source is bundled.
- Pretrained ONNX model: https://huggingface.co/lj1995/VoiceConversionWebUI/blob/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.onnx . The Hugging Face repository declares MIT. SHA-256: `5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd`.
- pYIN implementation: librosa, https://librosa.org/doc/latest/generated/librosa.pyin.html . pYIN: Mauch and Dixon (2014), *pYIN: A fundamental frequency estimator using probabilistic threshold distributions*.
- Dependencies are separately licensed; their license files remain in the installed distributions.

## Instrument playback

- TinySoundFont Python bindings 0.3.7: https://github.com/nwhitehead/tinysoundfont-pybind , MIT. We use offline `Synth.generate()`; PyAudio and audio-device drivers are not used. License notices are bundled in `soundfonts/LICENSE-TinySoundFont.txt` and the installed wheel.
- GeneralUser GS 2.0.3, S. Christian Collins: https://github.com/mrbumpy409/GeneralUser-GS , under `soundfonts/LICENSE-GeneralUser-GS.txt`. The unmodified reference bank `GeneralUser-GS.sf2` has SHA-256 `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe`.
- `soundfonts/Melody-GS.sf2` is an app-specific derivative: the 36 release-envelope generators in bank 0, preset 0 are reduced by 2400 timecents (a quarter of the original release time). Samples, held-note envelopes, tuning and other presets are unchanged. This modification reduces overlapping piano releases in single-melody playback.
- Selected General MIDI programs (zero-based): Grand Piano 0, Nylon Guitar 24, Violin 40. Previews render the corresponding exported MIDI. No reverb/chorus effect is added. Other players may use different instrument banks and release envelopes.

## Validation audio

- The bundled `static/demo.wav` is an original synthetic fixture: six notes, vibrato, a continuous slide and amplitude changes. It is not a human recording and is labelled accordingly in the app.
- External real trumpet recording used only for validation: Mihai Sorohan, `sorohanro_-_solo-trumpet-06.ogg`, distributed in the librosa example audio collection at https://librosa.org/data/audio/ . It is not bundled as the product demo.
- External accompanied singing used only for validation: Karissa Hobbs, *Let's Go Fishin'*, 12-second excerpt from 00:15, CC-BY 3.0. Source: https://freemusicarchive.org/music/Karissa_Hobbs/Age_of_Flowers/09_Lets_Go_Fishin . Downloaded from the librosa example collection. Not bundled as the product demo.

The model's use does not send recordings to Hugging Face or any other external service.
