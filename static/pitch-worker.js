// Low-latency YIN for display only. Export still uses the existing offline engine.
// The display must never turn noise or silence into a made-up musical note.
self.onmessage = ({data}) => {
  const input = new Float32Array(data.buffer);
  const stride = Math.max(1, Math.floor(data.sampleRate / 12000));
  const rate = data.sampleRate / stride;
  const samples = new Float32Array(Math.floor(input.length / stride));
  let power = 0;
  for (let i=0; i<samples.length; i++) {
    let value = 0;
    for (let j=0; j<stride; j++) value += input[i*stride+j];
    samples[i] = value / stride;
    power += samples[i]*samples[i];
  }
  const rms = Math.sqrt(power / samples.length);
  if (rms < .006) { self.postMessage({frequency:null, rms}); return; }
  const minLag = Math.max(2, Math.floor(rate/1800));
  const maxLag = Math.min(Math.floor(rate/60), Math.floor(samples.length/2)-1);
  const size = samples.length-maxLag;
  const difference = new Float32Array(maxLag+1);
  for (let lag=1; lag<=maxLag; lag++) {
    let sum = 0;
    for (let i=0; i<size; i++) {
      const delta = samples[i]-samples[i+lag]; sum += delta*delta;
    }
    difference[lag] = sum;
  }
  let running = 0;
  const normalized = new Float32Array(maxLag+1);
  normalized[0] = 1;
  for (let lag=1; lag<=maxLag; lag++) {
    running += difference[lag];
    normalized[lag] = running > 0 ? difference[lag]*lag/running : 1;
  }
  let period = -1;
  for (let lag=minLag; lag<maxLag; lag++) {
    if (normalized[lag] < .14) {
      while (lag+1<=maxLag && normalized[lag+1]<normalized[lag]) lag++;
      period = lag; break;
    }
  }
  if (period<0) { self.postMessage({frequency:null,rms}); return; }
  let refined = period;
  if (period>0 && period<maxLag) {
    const a=normalized[period-1], b=normalized[period], c=normalized[period+1];
    const denominator = 2*(2*b-a-c);
    if (Math.abs(denominator)>1e-8) refined += (c-a)/denominator;
  }
  const frequency = rate/refined;
  self.postMessage({frequency: frequency>=60 && frequency<=1800 ? frequency : null, rms});
};
