const $ = id => document.getElementById(id);
const player = $('player');
const pitchRoll = new MelodyPitchRoll($('pitch-roll'));
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
let state = 'idle', job = null, result = null, source = 'midi';
let recorder = null, stream = null, audioContext = null, analyser = null;
let recordingStart = 0, timer = null, requestVersion = 0, switchVersion = 0;
let worker = null, workerBusy = false, lastAnalysis = 0, liveRms = 0;
let pitchHistory = [], displayedNote = null, lastPitchAt = 0, targetY = 0, currentY = 0;
let targetScale = 1, currentScale = 1, currentRotation = -7, lastFrame = 0;
let displayPitch = null, isDemo = false, sourceReady = false;
let resumeAfterLoad = false, pendingSourceTime = 0;
const instrumentNames = {piano:'钢琴',guitar:'吉他',violin:'小提琴'};
const selectedInstrument = () => document.querySelector('input[name="instrument"]:checked').value;
const noteNames = ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'];
const fmt = t => `${Math.floor(Math.max(0,t)/60)}:${String(Math.floor(Math.max(0,t)%60)).padStart(2,'0')}`;
const isLocked = () => ['requesting','recording','processing'].includes(state);

function showError(message) { $('error').textContent=message; $('error').hidden=false; }
function clearError() { $('error').hidden=true; }
function setState(next) {
  state=next; document.body.dataset.state=next;
  const ready=next==='ready', recording=next==='recording', processing=next==='processing';
  $('source-button').hidden=!ready;
  $('download-button').hidden=!ready;
  $('back-button').hidden=recording || processing || next==='requesting';
  $('playback-strip').hidden=!ready;
  $('pitch-roll').hidden=!ready;
  $('playfield').setAttribute('aria-label',ready?'旋律音高轨迹':'当前音高');
  $('menu-button').disabled=isLocked();
  $('primary-button').disabled=processing || next==='requesting' || (ready&&!sourceReady);
  $('primary-label').textContent=recording?'结束录音':ready?(player.paused?'试听':'暂停'):next==='requesting'?'连接中':'录一段';
  $('primary-button').setAttribute('aria-label',recording?'结束录音':ready?(player.paused?'播放':'暂停'):'开始录音');
  $('back-label').textContent=ready?'重来':'导入音频';
  const labels={idle:'准备好了',requesting:'等待麦克风',recording:'录音中',processing:'转换中',ready:isDemo?'合成示例':'旋律已就绪'};
  $('state-label').textContent=labels[next];
  $('timer').textContent=recording?'0:00':ready?fmt(result.duration):'';
  $('keyboard-hint').textContent=recording?'空格 / A 结束':ready?'A 试听 · X 切换 · Y 保存 · B 重来':processing?'':'也可以按空格开始';
  $('stage-hint').textContent=recording?'跟着你的声音。':ready?(source==='midi'?'MIDI 旋律':'原录音'):processing?'正在整理这段旋律…':next==='requesting'?'允许麦克风，就可以开始。':'按下 A，唱一段。';
  if(next==='idle'||next==='requesting') setPitch(null, '等待声音');
  if(processing) { setPitch(null,'转换中'); targetScale=1; }
}

function setPitch(midi, caption) {
  displayPitch=midi;
  if(midi===null || !Number.isFinite(midi)) {
    displayedNote=null; $('pitch-name').textContent='—';
    $('pitch-name').setAttribute('aria-label','尚无音高');
    $('pitch-caption').textContent=caption || (state==='ready'?'等待试听':'等待声音');
    $('guide').style.opacity='0'; targetY=0; targetScale=1;
    return;
  }
  const nearest=Math.round(midi);
  // The glyph uses mild hysteresis; the puck still follows fractional pitch.
  if(displayedNote===null || Math.abs(midi-displayedNote)>.62) displayedNote=nearest;
  const name=noteNames[((displayedNote%12)+12)%12];
  const octave=Math.floor(displayedNote/12)-1;
  $('pitch-name').innerHTML=`${name[0]}${name.length>1?'<sup>♯</sup>':''}<sub>${octave}</sub>`;
  $('pitch-name').setAttribute('aria-label',`当前音高 ${name}${octave}`);
  $('pitch-caption').textContent='当前音高';
  const height=$('playfield').clientHeight;
  const range=Math.max(18,Math.min(145,height*.25,height*.37-$('puck').offsetHeight/2));
  targetY=-Math.max(-1,Math.min(1,(midi-64)/20))*range;
  $('guide').style.opacity='.3';
}

function startPitchWorker() {
  stopPitchWorker();
  try {
    const instance=new Worker('/static/pitch-worker.js?v=play-1');
    worker=instance;
    instance.onmessage=({data})=>{
      if(worker!==instance) return;
      workerBusy=false;
      if(state!=='recording') return;
      liveRms=data.rms;
      targetScale=1+Math.min(.12,liveRms*.75);
      if(data.frequency) {
        const midi=69+12*Math.log2(data.frequency/440);
        pitchHistory.push(midi); if(pitchHistory.length>3) pitchHistory.shift();
        const ordered=[...pitchHistory].sort((a,b)=>a-b);
        setPitch(ordered[Math.floor(ordered.length/2)]);
        lastPitchAt=performance.now();
      } else if(performance.now()-lastPitchAt>160) {
        pitchHistory=[]; setPitch(null,'等待声音');
      }
    };
    instance.onerror=()=>{if(worker===instance){stopPitchWorker();setPitch(null,'录音中');}};
  } catch { setPitch(null,'录音中'); }
}
function stopPitchWorker() { worker?.terminate();worker=null;workerBusy=false;pitchHistory=[];liveRms=0; }
function stopTracks() {
  clearInterval(timer);timer=null; stopPitchWorker();
  stream?.getTracks().forEach(track=>track.stop());stream=null;
  const context=audioContext;audioContext=null;analyser=null;
  context?.close().catch(()=>{});
}

async function startRecording() {
  if(isLocked()) return;
  clearError();player.pause();
  if(!window.isSecureContext) {
    showError('浏览器不允许在这个局域网 HTTP 地址直接录音。请先用系统录音，再点「导入音频」；网页录音需要 HTTPS。');return;
  }
  if(!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    showError('这个浏览器不能录音。请用 Chrome 或 Safari 打开，也可以导入音频。');return;
  }
  setState('requesting');
  try {
    stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
    const mime=['audio/webm;codecs=opus','audio/mp4','audio/webm','audio/ogg;codecs=opus'].find(type=>MediaRecorder.isTypeSupported(type));
    const recording=new MediaRecorder(stream,mime?{mimeType:mime}:undefined);
    recorder=recording;
    let failed=false;
    const chunks=[];
    recording.ondataavailable=event=>{if(event.data.size)chunks.push(event.data);};
    recording.onerror=()=>{
      failed=true;stopTracks();setState(result?'ready':'idle');
      showError('录音中断了，请检查麦克风后再试。');
    };
    recording.onstop=async()=>{
      if(failed)return;
      const type=recording.mimeType||mime||'audio/webm';
      stopTracks();
      const ext=type.includes('mp4')?'m4a':type.includes('ogg')?'ogg':'webm';
      const now=new Date();
      const stamp=`${now.getMonth()+1}月${now.getDate()}日-${String(now.getHours()).padStart(2,'0')}${String(now.getMinutes()).padStart(2,'0')}`;
      // Stopping remains a locked transition until the new file is submitted.
      await submit(new File(chunks,`我的旋律-${stamp}.${ext}`,{type}),false,true);
    };
    audioContext=new (window.AudioContext||window.webkitAudioContext)();
    await audioContext.resume();
    analyser=audioContext.createAnalyser();analyser.fftSize=4096;
    audioContext.createMediaStreamSource(stream).connect(analyser);
    startPitchWorker();
    recordingStart=Date.now();setState('recording');setPitch(null,'等待声音');
    recording.start(200);
    timer=setInterval(()=>{
      const elapsed=(Date.now()-recordingStart)/1000;
      $('timer').textContent=fmt(elapsed);
      if(elapsed>=179.5) stopRecording();
    },100);
  } catch(error) {
    stopTracks();setState(result?'ready':'idle');
    const message=error.name==='NotAllowedError'?'麦克风权限未开启。请在地址栏允许使用麦克风，再试一次。':error.name==='NotFoundError'?'没有找到麦克风。连接后重试，或导入一段音频。':'麦克风暂时无法使用，请检查设备或导入音频。';
    showError(message);
  }
}
function stopRecording() {
  if(state==='recording'&&recorder?.state==='recording') {
    $('primary-button').disabled=true;
    recorder.stop();
  }
}

async function responseJSON(response) {
  let data;
  try{data=await response.json();}catch{throw new Error('本机服务没有响应，请重新打开启动文件。');}
  if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'操作没有完成，请重试。');
  return data;
}
async function submit(file,demo=false,fromRecording=false) {
  if(isLocked()&&!fromRecording)return;
  $('menu').close();clearError();
  if(!file||!file.size){setState(result?'ready':'idle');showError('没有收到声音，请重新录制。');return;}
  if(file.size>60*1024*1024){setState(result?'ready':'idle');showError('文件超过 60 MB，请截取需要的片段。');return;}
  const version=++requestVersion;
  ++switchVersion;player.pause();player.removeAttribute('src');player.load();
  job=null;result=null;sourceReady=false;isDemo=demo;
  $('file-name').textContent=file.name;
  setState('processing');setProgress(.02);
  try{
    const form=new FormData();form.append('file',file,file.name||'recording.webm');
    const created=await responseJSON(await fetch('/api/transcribe',{method:'POST',body:form}));
    const started=Date.now();
    while(version===requestVersion){
      const data=await responseJSON(await fetch(`/api/jobs/${created.id}`));
      setProgress(data.progress);
      if(data.status==='error')throw new Error(data.message);
      if(data.status==='done'){
        job=created.id;result=data.result;source='midi';
        updateExport();setState('ready');
        await setSource('midi',false,0);
        return;
      }
      if(Date.now()-started>12*60*1000)throw new Error('转换等待过久，请换一段较短的录音再试。');
      await new Promise(resolve=>setTimeout(resolve,450));
    }
  }catch(error){
    if(version!==requestVersion)return;
    setState('idle');
    showError(error.message==='Failed to fetch'?'本机服务没有连接上，请重新打开「启动旋律留声.command」。':error.message);
  }
}
function setProgress(value){
  const progress=Math.max(.02,Math.min(1,value));
  $('pitch-name').textContent=`${Math.round(progress*100)}%`;
  $('pitch-caption').textContent='转换中';
  $('progress-ring').style.strokeDashoffset=String(540.36*(1-progress));
}

function updateExport(){
  if(job)$('download-button').href=`/api/jobs/${job}/${$('expressive').checked?'melody.mid':'notes.mid'}?instrument=${selectedInstrument()}`;
}
function sourceURL(){
  const asset=source==='original'?'source.wav':$('expressive').checked?'preview.wav':'notes-preview.wav';
  return `/api/jobs/${job}/${asset}${source==='original'?'':`?instrument=${selectedInstrument()}`}`;
}
let cancelSourceLoad=null;
async function setSource(next,preserve=true,explicitTime=null){
  if(!job)return;
  const token=++switchVersion;
  const wasPlaying=preserve&&(sourceReady?!player.paused:resumeAfterLoad);
  const time=explicitTime??(preserve?(sourceReady?player.currentTime:pendingSourceTime):0);
  resumeAfterLoad=wasPlaying;pendingSourceTime=time;
  cancelSourceLoad?.();cancelSourceLoad=null;
  player.pause();source=next;sourceReady=false;
  $('primary-button').disabled=true;
  $('source-button').setAttribute('aria-pressed',String(next==='original'));
  $('source-label').textContent=next==='original'?'听 MIDI':'听原声';
  $('source-button').setAttribute('aria-label',next==='original'?'切换到 MIDI':'切换到原录音');
  $('stage-hint').textContent=next==='original'?'原录音':`${instrumentNames[selectedInstrument()]} · ${$('expressive').checked?'连续滑音':'普通音符'}`;
  player.src=sourceURL();
  try{
    await new Promise((resolve,reject)=>{
      let timeout;
      const cleanup=()=>{clearTimeout(timeout);player.removeEventListener('loadedmetadata',loaded);player.removeEventListener('error',failed);cancelSourceLoad=null;};
      const loaded=()=>{cleanup();resolve();};
      const failed=()=>{cleanup();reject(new Error('试听没有加载成功，请重新转换。'));};
      cancelSourceLoad=()=>{cleanup();resolve();};
      player.addEventListener('loadedmetadata',loaded,{once:true});
      player.addEventListener('error',failed,{once:true});
      timeout=setTimeout(failed,15000);player.load();
    });
    if(token!==switchVersion)return;
    sourceReady=true;$('primary-button').disabled=false;
    player.currentTime=Math.min(time,result.duration);
    if(wasPlaying)await player.play();
    updatePlayback();
  }catch(error){if(token===switchVersion)showError(error.message);}
}
async function primaryAction(){
  if($('primary-button').disabled)return;
  if(state==='idle')return startRecording();
  if(state==='recording')return stopRecording();
  if(state==='ready'){
    if(!player.paused){player.pause();return;}
    if(player.currentTime>=result.duration-.01)player.currentTime=0;
    try{await player.play();}catch{showError('无法播放，请再点一次试听。');}
  }
}
function reset(){
  if(isLocked())return;
  ++switchVersion;cancelSourceLoad?.();cancelSourceLoad=null;
  player.pause();player.removeAttribute('src');player.load();
  result=null;job=null;sourceReady=false;isDemo=false;
  clearError();setState('idle');
}
function backAction(){if(state==='ready')reset();else if(state==='idle')$('file-input').click();}
function toggleSource(){if(state==='ready')setSource(source==='midi'?'original':'midi');}
function playbackPitch(){
  if(!result)return null;
  const time=Math.min(player.currentTime||0,result.duration);
  if(time>=result.duration)return null;
  if(source==='midi'&&!$('expressive').checked){
    const note=(result.regular_notes||result.notes).find(note=>time>=note.start&&time<note.end);
    return note?note.pitch:null;
  }
  const index=Math.min(result.pitch.length-1,Math.floor(time/.01));
  return result.pitch[index]?.[1]??null;
}
function updatePlayback(){
  if(state!=='ready'||!result)return;
  const t=Math.min(player.currentTime||0,result.duration);
  const playing=!player.paused&&!player.ended;
  $('primary-label').textContent=playing?'暂停':'试听';
  $('primary-button').setAttribute('aria-label',playing?'暂停':'播放');
  $('elapsed').textContent=fmt(t);$('total').textContent=fmt(result.duration);
  $('seek').value=String(t/result.duration*1000);
  const pitch=playbackPitch();
  const caption=t>=result.duration?'播放结束':playing?'休止':'已暂停';
  setPitch(pitch,caption);
  pitchRoll.update(result,source==='original'||$('expressive').checked,t,pitch,caption);
}

$('primary-button').addEventListener('click',primaryAction);
$('back-button').addEventListener('click',backAction);
$('source-button').addEventListener('click',toggleSource);
$('seek').addEventListener('input',event=>{
  if(result&&sourceReady){player.currentTime=result.duration*Number(event.target.value)/1000;updatePlayback();}
});
for(const event of ['play','pause','timeupdate','ended'])player.addEventListener(event,updatePlayback);
$('menu-button').addEventListener('click',()=>{if(!isLocked())$('menu').showModal();});
$('close-menu').addEventListener('click',()=>$('menu').close());
$('menu').addEventListener('click',event=>{if(event.target===$('menu')){const r=$('menu').getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)$('menu').close();}});
$('upload-button').addEventListener('click',()=>{$('menu').close();$('file-input').click();});
$('file-input').addEventListener('change',event=>{const file=event.target.files[0];event.target.value='';if(file)submit(file);});
$('expressive').addEventListener('change',()=>{updateExport();if(state==='ready'&&source==='midi')setSource('midi');});
document.querySelectorAll('input[name="instrument"]').forEach(input=>input.addEventListener('change',()=>{
  updateExport();if(state==='ready'&&source==='midi')setSource('midi');
}));
$('demo-button').addEventListener('click',async()=>{
  if(isLocked())return;
  $('menu').close();clearError();setState('requesting');
  $('state-label').textContent='读取示例';$('stage-hint').textContent='';
  try{
    const response=await fetch('/api/demo');
    if(!response.ok)throw new Error('示例没有读取成功，请重新启动后再试。');
    const blob=await response.blob();
    await submit(new File([blob],'示例旋律.wav',{type:'audio/wav'}),true,true);
  }catch(error){setState(result?'ready':'idle');showError(error.message);}
});

document.addEventListener('keydown',event=>{
  if(event.repeat||event.ctrlKey||event.metaKey||event.altKey||$('menu').open)return;
  const tag=event.target.tagName;
  if(['INPUT','TEXTAREA','SELECT'].includes(tag))return;
  const key=event.key.toLowerCase();
  if(key===' '&&['BUTTON','A'].includes(tag))return;
  if(key==='a'||key===' '){event.preventDefault();primaryAction();}
  else if(key==='b'){event.preventDefault();backAction();}
  else if(key==='x'){event.preventDefault();toggleSource();}
  else if(key==='y'&&state==='ready'){event.preventDefault();$('download-button').click();}
});
let dragDepth=0;
document.addEventListener('dragenter',event=>{if(event.dataTransfer?.types.includes('Files')){event.preventDefault();dragDepth++;if(!isLocked())$('drop-overlay').hidden=false;}});
document.addEventListener('dragover',event=>event.preventDefault());
document.addEventListener('dragleave',()=>{dragDepth=Math.max(0,dragDepth-1);if(!dragDepth)$('drop-overlay').hidden=true;});
document.addEventListener('drop',event=>{event.preventDefault();dragDepth=0;$('drop-overlay').hidden=true;if(!isLocked()&&event.dataTransfer.files[0])submit(event.dataTransfer.files[0]);});
window.addEventListener('beforeunload',()=>{stopTracks();});

function animate(now){
  const elapsed=Math.min(50,now-lastFrame||16);lastFrame=now;
  if(state==='recording'&&worker&&analyser&&audioContext&&!workerBusy&&now-lastAnalysis>60){
    lastAnalysis=now;workerBusy=true;
    const samples=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(samples);
    worker.postMessage({buffer:samples.buffer,sampleRate:audioContext.sampleRate},[samples.buffer]);
  }
  if(state==='ready'&&!player.paused)updatePlayback();
  if(!document.hidden){
    const ease=reducedMotion?1:1-Math.exp(-elapsed/95);
    currentY+=(targetY-currentY)*ease;currentScale+=(targetScale-currentScale)*ease;
    const rotation=displayPitch===null?-7:Math.max(-12,Math.min(8,-7+(displayPitch-64)*.45));
    currentRotation+=(rotation-currentRotation)*ease;
    $('puck-anchor').style.transform=`translateY(${reducedMotion?0:currentY}px)`;
    $('puck').style.transform=`rotate(${reducedMotion?-7:currentRotation}deg) scale(${reducedMotion?1:currentScale})`;
    $('puck').querySelector('.puck-face').style.transform=`rotate(${reducedMotion?7:-currentRotation}deg)`;
    $('guide').style.transform=`translate(-50%,${reducedMotion?0:currentY}px)`;
    const shadowScale=1+currentY/450;
    $('floor-shadow').style.transform=`translateX(-50%) scale(${reducedMotion?1:shadowScale})`;
    $('floor-shadow').style.opacity=String(Math.max(.3,.65+currentY/400));
  }
  requestAnimationFrame(animate);
}
new ResizeObserver(()=>{if(displayPitch!==null)setPitch(displayPitch);}).observe($('playfield'));
setState('idle');requestAnimationFrame(animate);
