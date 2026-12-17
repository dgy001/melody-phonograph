"""Instrument changes must preserve MIDI and produce the intended audible pitch."""
import sys
from pathlib import Path
import librosa
import mido
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import ROOT, INSTRUMENTS, render_midi, set_midi_instrument, write_midi


def measured_pitch(audio, start, end):
    clip=audio[round(start*22050):round(end*22050)].mean(axis=1)
    f=librosa.yin(clip, sr=22050, fmin=150, fmax=600, frame_length=1024, center=False)
    return float(librosa.hz_to_midi(np.median(f)))


def test_three_instruments_preserve_melody_and_have_distinct_audio(tmp_path):
    note={'start':.1,'end':1.4,'pitch':60,'velocity':100,'curve':[[.1,60,127]]}
    original=tmp_path/'base.mid'
    write_midi([note],original,1.5,expressive=False)
    baseline=[m for m in mido.MidiFile(original) if m.type!='program_change']
    audio=[]
    for instrument,(program,_) in INSTRUMENTS.items():
        path=tmp_path/(instrument+'.mid')
        set_midi_instrument(original,path,instrument)
        messages=list(mido.MidiFile(path))
        assert [m.program for m in messages if m.type=='program_change']==[program]
        assert [m for m in messages if m.type!='program_change']==baseline
        y=render_midi(path,1.5)
        assert y.shape==(int(1.85*22050),2)
        assert np.isfinite(y).all() and .01<float(np.max(np.abs(y)))<.99
        assert not y[:int(.09*22050)].any()
        assert abs(measured_pitch(y,.35,.95)-60)<.35
        audio.append(y)
    for i in range(3):
        for j in range(i):
            assert abs(np.corrcoef(audio[i].ravel(),audio[j].ravel())[0,1])<.95


def test_sampled_violin_honors_wide_pitch_bend_range(tmp_path):
    times=np.arange(.1,1.7,.01)
    pitches=np.interp(times,[.1,.35,.9,1.7],[60,60,66,66])
    note={'start':.1,'end':1.7,'pitch':60,'velocity':100,
          'curve':[[float(t),float(p),127] for t,p in zip(times,pitches)]}
    write_midi([note],tmp_path/'base.mid',1.9)
    set_midi_instrument(tmp_path/'base.mid',tmp_path/'violin.mid','violin')
    audio=render_midi(tmp_path/'violin.mid',1.9)
    assert abs(measured_pitch(audio,1.05,1.5)-66)<.35


def test_piano_release_changes_without_altering_attack_or_other_instruments():
    from tinysoundfont import Synth
    for program in (0,24,40):
        renders=[]
        for name in ('GeneralUser-GS.sf2','Melody-GS.sf2'):
            synth=Synth(samplerate=22050,gain=-6)
            bank=synth.sfload(str(ROOT/'soundfonts'/name))
            synth.program_change(0,program)
            synth.noteon(0,51,95)
            held=np.frombuffer(synth.generate(6615),dtype=np.float32).copy()
            synth.noteoff(0,51)
            tail=np.frombuffer(synth.generate(11025),dtype=np.float32).copy()
            renders.append((held,tail))
            synth.sfunload(bank)
        assert np.array_equal(renders[0][0],renders[1][0])
        if program==0:
            # 100–200 ms after key release: at least 20 dB less overlap.
            original=np.mean(renders[0][1][4410:8820]**2)
            shorter=np.mean(renders[1][1][4410:8820]**2)
            assert shorter<original*.01
        else:
            assert np.array_equal(renders[0][1],renders[1][1])
