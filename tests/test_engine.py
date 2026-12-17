"""Tests of musical information preservation, not just file creation."""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import pytest
import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import SR, DT, decode_audio, transcribe, midi_controls, write_midi, pitch_centers


def fixture_audio(accompanied=False):
    rng = np.random.default_rng(17)
    t = np.arange(6*SR)/SR
    pitch = np.full(len(t), 60.)
    amp = np.zeros(len(t))
    segments = [(0.3,1.1,62),(1.25,2.0,65),(2.2,2.8,65),(3.0,3.8,69),(4.1,5.6,67)]
    for a,b,p in segments:
        active = (t>=a)&(t<b)
        u=t[active]-a
        pitch[active]=p+.18*np.sin(2*np.pi*5*u)
        if a==4.1: pitch[active]+=2*np.clip((u-.2)/.7,0,1)
        amp[active]=.22*np.minimum(u/.02,1)*np.minimum((b-t[active])/.04,1)
    phase=np.cumsum(2*np.pi*440*2**((pitch-69)/12)/SR)
    y=amp*(.35*np.sin(phase)+.7*np.sin(2*phase)+.25*np.sin(3*phase))
    y+=rng.normal(0,.0007,len(t))
    if accompanied:
        y+=.045*np.sin(2*np.pi*110*t)
        for a in np.arange(.2,5.8,.5):
            u=t-a;m=(u>=0)&(u<.06)
            y[m]+=.08*rng.normal(size=m.sum())*np.exp(-u[m]*70)
    return y.astype(np.float32),t,pitch,amp,segments


@pytest.mark.parametrize('accompanied',[False,True])
def test_audio_to_export_preserves_pitch_and_time(tmp_path,accompanied):
    y,t,pitch,amp,segments=fixture_audio(accompanied)
    result=transcribe(y,tmp_path)
    frequency,amplitude,attacks=midi_controls(tmp_path/'melody.mid',len(y)/SR,SR)
    frequency=frequency[:len(y)]
    active=(amp>.12)
    predicted=69+12*np.log2(np.maximum(frequency,1)/440)
    error=np.abs(predicted-pitch)*100
    assert np.mean(error[active]<50)>.97
    assert np.median(error[active])<15
    # Rest must stay a rest, even when a quiet bass continues underneath.
    interior_rest=np.ones(len(y),bool)
    for a,b,_ in segments:
        interior_rest &= ~((t>a-.08)&(t<b+.08))
    assert np.mean(frequency[interior_rest]>0)<.08
    assert len(result['notes'])==5
    for note,(a,b,_) in zip(result['notes'],segments):
        assert abs(note['start']-a)<.06
        assert abs(note['end']-b)<.07
    # The final slide must survive in the actual exported file.
    assert np.ptp(predicted[(t>4.2)&(t<5.5)])>1.8


def test_low_sine_instrument_is_not_dropped(tmp_path):
    t=np.arange(4*SR)/SR
    target=np.interp(t,[0,1,1.2,2,2.3,3,3.2,4],[48,48,52,52,55,55,50,50])
    y=(.2*np.sin(np.cumsum(2*np.pi*440*2**((target-69)/12)/SR))).astype(np.float32)
    transcribe(y,tmp_path)
    f,_,_=midi_controls(tmp_path/'melody.mid',4,SR)
    mask=(t>.1)&(t<3.9)
    predicted=69+12*np.log2(np.maximum(f[:len(t)],1)/440)
    assert np.mean((np.abs(predicted-target)*100)[mask]<50)>.93


def test_midi_bends_roundtrip_and_resets(tmp_path):
    times=np.arange(.137,1.27,.01)
    pitch=60+2*np.sin(times*5)
    note={"start":float(times[0]),"end":1.279,"pitch":60,"velocity":90,
          "curve":[[float(t),float(p),95] for t,p in zip(times,pitch)]}
    write_midi([note],tmp_path/'bend.mid',1.6)
    f,amp,_=midi_controls(tmp_path/'bend.mid',1.6,16000)
    for t,p in zip(times,pitch):
        actual=69+12*np.log2(f[round((t+.001)*16000)]/440)
        assert abs(actual-p)*100<.2
    assert not f[round(1.28*16000):].any()
    messages=list(mido.MidiFile(tmp_path/'bend.mid'))
    assert any(m.type=='control_change' and m.control==6 and m.value==12 for m in messages)
    assert [m.pitch for m in messages if m.type=='pitchwheel'][-1]==0


def test_regular_export_has_no_pitch_modulation(tmp_path):
    y,*_=fixture_audio()
    result=transcribe(y,tmp_path)
    notes=list(mido.MidiFile(tmp_path/'notes.mid'))
    assert all(m.pitch==0 for m in notes if m.type=='pitchwheel')
    pitches=[m.note for m in notes if m.type=='note_on' and m.velocity>0]
    assert pitches==[62,65,65,69,67,68,69]
    assert pitches==[note['pitch'] for note in result['regular_notes']]


@pytest.mark.parametrize('ascending',[True,False])
def test_wide_glide_survives_without_any_controllers(tmp_path,ascending):
    times=np.arange(.3,8.3,.01)
    target=np.linspace(42,64,len(times))
    if not ascending: target=target[::-1]
    # The expressive representation uses just two anchors, as in the user's
    # failure. Decode only note on/off events, without using midi_controls.
    notes=[]
    for left,right in [(0,400),(400,800)]:
        notes.append({'start':float(times[left]),'end':float(times[right]) if right<len(times) else 8.3,
                      'pitch':round(float(np.median(target[left:right]))),'velocity':100,
                      'curve':[[float(t),float(p),110] for t,p in zip(times[left:right],target[left:right])]})
    write_midi(notes,tmp_path/'plain.mid',8.6,expressive=False)
    t=0.;active=None;spans=[]
    for msg in mido.MidiFile(tmp_path/'plain.mid'):
        t+=msg.time
        if msg.type=='note_on' and msg.velocity:
            assert active is None, 'ordinary notes must not overlap'
            active=(t,msg.note)
        elif msg.type=='note_off':
            assert active is not None and msg.note==active[1]
            spans.append((active[0],t,msg.note));active=None
    assert active is None
    predicted=np.full(len(times),np.nan)
    for start,end,pitch in spans:
        predicted[(times+.001>=start)&(times+.001<end)]=pitch
    assert np.isfinite(predicted).all()
    assert np.max(np.abs(predicted-target))<=.601
    assert abs(predicted[-1]-predicted[0])==22
    direction=1 if ascending else -1
    assert np.all(np.diff(predicted)*direction>=0)


def test_regular_export_keeps_rests_repeated_notes_and_strength(tmp_path):
    notes=[]
    for start,end,expression in [(.137,.937,60),(1.13,1.93,120)]:
        times=np.arange(start,end,.01)
        # A note near a rounding boundary should not chatter between keys.
        pitch=60.48+.06*np.sin(np.arange(len(times))*2)
        notes.append({'start':start,'end':end,'pitch':60,'velocity':100,
                      'curve':[[float(t),float(p),expression] for t,p in zip(times,pitch)]})
    actual=write_midi(notes,tmp_path/'stable.mid',2.2,expressive=False)
    assert len(actual)==2
    assert [n['pitch'] for n in actual]==[60,60]
    assert [(n['start'],n['end']) for n in actual]==[(.137,.937),(1.13,1.93)]
    assert actual[0]['velocity']<actual[1]['velocity']


def test_silence_and_invalid_file_are_actionable(tmp_path):
    sf.write(tmp_path/'silent.wav',np.zeros(SR),SR)
    with pytest.raises(ValueError,match='没有声音'): decode_audio(tmp_path/'silent.wav')
    (tmp_path/'fake.wav').write_text('This is not audio.')
    with pytest.raises(ValueError,match='无法读取'): decode_audio(tmp_path/'fake.wav')


def test_brief_flicker_is_removed_but_real_semitone_is_not_merged(tmp_path):
    times=np.arange(.2,1.4,.01)
    pitches=np.full(len(times),60.1)
    expression=np.full(len(times),110)
    pitches[20:22]=60.9  # isolated 20 ms error
    pitches[50:60]=61.0  # genuine short semitone, with no new amplitude attack
    note={'start':.2,'end':1.4,'pitch':60,'velocity':100,
          'curve':[[float(t),float(p),int(e)] for t,p,e in zip(times,pitches,expression)]}
    actual=write_midi([note],tmp_path/'plain.mid',1.6,expressive=False)
    assert [n['pitch'] for n in actual]==[60,61,60]
    assert abs(actual[1]['start']-.7)<1e-8 and abs(actual[1]['end']-.8)<1e-8
    # Cleanup must not flatten the separate continuous-glide export.
    write_midi([note],tmp_path/'expressive.mid',1.6,expressive=True)
    f,_,_=midi_controls(tmp_path/'expressive.mid',1.6,16000)
    for t,p in zip(times,pitches):
        assert abs(69+12*np.log2(f[round((t+.001)*16000)]/440)-p)<.002


def test_ambiguous_octave_peaks_do_not_flip_but_real_octave_jump_survives():
    bins=np.arange(360)
    low=np.exp(-.5*((bins-100)/1.4)**2)
    high=np.exp(-.5*((bins-160)/1.4)**2)
    salience=np.array([(.33*low+.30*high) if i%4<2 else (.30*low+.33*high) for i in range(40)])
    salience[20:]=.6*low+.1*high
    assert np.all(pitch_centers(salience)==100)
    # Strong, sustained octave leaps are not mistakes and must remain exact.
    salience[:20]=.8*low+.001*high
    salience[20:]=.001*low+.8*high
    assert np.array_equal(pitch_centers(salience),np.r_[np.full(20,100),np.full(20,160)])


def test_fast_intentional_attacks_and_slide_are_kept(tmp_path):
    notes=[]
    # Separately detected attacks must survive even when each is very short.
    for i,p in enumerate([60,61,60,60]):
        start=.1+i*.06
        notes.append({'start':start,'end':start+.06,'pitch':p,'velocity':100,
                      'curve':[[start,p,110]]})
    times=np.arange(.5,1.,.01)
    notes.append({'start':.5,'end':1.,'pitch':65,'velocity':100,
                  'curve':[[float(t),float(p),110] for t,p in zip(times,np.linspace(54,76,len(times)))]})
    actual=write_midi(notes,tmp_path/'fast.mid',1.2,expressive=False)
    assert [n['pitch'] for n in actual[:4]]==[60,61,60,60]
    assert all(abs(n['end']-n['start']-.06)<1e-8 for n in actual[:4])
    assert [n['pitch'] for n in actual[4:]]==list(range(54,77))


def test_duration_limit_is_not_silent_truncation(tmp_path):
    sf.write(tmp_path/'long.wav',np.ones(181*SR)*.01,SR)
    with pytest.raises(ValueError,match='超过'): decode_audio(tmp_path/'long.wav')
