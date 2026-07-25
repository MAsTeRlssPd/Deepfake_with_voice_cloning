/* ═══════════════════════════════════════════════════════════════════
   DeepFace Live — Client v4
   Features:
     • Dual input tabs: Capture + Upload for face, Record + Upload for voice
     • Re-record and Retake flows
     • Drag-and-drop for file uploads
     • Real-time video WS at 30fps cap with back-pressure control
     • Audio WS with 1.5s chunks and too_short feedback
     • Latency stats
   ═══════════════════════════════════════════════════════════════════ */

// ── DOM helpers ─────────────────────────────────────────────────────────
const $ = (s) => document.querySelector(s);

// Header
const statusDot     = $('#statusDot');
const statusText    = $('#statusText');
const deviceVal     = $('#deviceVal');

// Phases
const setupPhase    = $('#setupPhase');
const livePhase     = $('#livePhase');

// Face card
const faceCaptureTab   = $('#faceCaptureTab');
const faceUploadTab    = $('#faceUploadTab');
const faceCapturePane  = $('#faceCapturePane');
const faceUploadPane   = $('#faceUploadPane');
const capturePreview   = $('#capturePreview');
const meshOverlay      = $('#meshOverlay');
const capturedSnap     = $('#capturedSnap');
const faceBadge        = $('#faceBadge');
const faceDoneBadge    = $('#faceDoneBadge');
const captureBtn       = $('#captureBtn');
const retakeBtn        = $('#retakeBtn');
const faceDropZone     = $('#faceDropZone');
const faceFileInput    = $('#faceFileInput');
const faceUploadPreview = $('#faceUploadPreview');
const faceUploadImg    = $('#faceUploadImg');
const faceReuploadBtn  = $('#faceReuploadBtn');

// Voice card
const voiceRecordTab    = $('#voiceRecordTab');
const voiceUploadTab    = $('#voiceUploadTab');
const voiceRecordPane   = $('#voiceRecordPane');
const voiceUploadPane   = $('#voiceUploadPane');
const recBtn            = $('#recBtn');
const recTimer          = $('#recTimer');
const recTime           = $('#recTime');
const recHint           = $('#recHint');
const voiceActions      = $('#voiceActions');
const voiceDoneBadge    = $('#voiceDoneBadge');
const rerecordBtn       = $('#rerecordBtn');
const tooShortWarn      = $('#tooShortWarn');
const voiceDropZone     = $('#voiceDropZone');
const voiceFileInput    = $('#voiceFileInput');
const voiceUploadPreview = $('#voiceUploadPreview');
const audioFilename     = $('#audioFilename');
const voiceReuploadBtn  = $('#voiceReuploadBtn');
const ttsTextInput      = $('#ttsTextInput');
const ttsGenerateBtn    = $('#ttsGenerateBtn');
const ttsAudioPlayer    = $('#ttsAudioPlayer');

// Live phase
const liveBtn      = $('#liveBtn');
const webcamEl     = $('#webcam');
const swappedView  = $('#swappedView');
const stopBtn      = $('#stopBtn');
const fpsVal       = $('#fpsVal');
const audioVal     = $('#audioVal');
const latencyVal   = $('#latencyVal');
const noFaceOverlay = $('#noFaceOverlay');
const liveShortWarn = $('#liveShortWarn');


// ── State ────────────────────────────────────────────────────────────────
const S = {
  faceOk: false,
  voiceOk: false,
  live: false,
  stream: null,
  videoWs: null,
  audioWs: null,
  outputSr: 24000,

  // recording state
  recording: false,
  recCtx: null,
  recChunks: [],
  recStart: 0,
  recInterval: null,

  // live audio
  captureCtx: null,

  // stats
  frameTimes: [],
  lastSendTime: 0,
  latencySamples: [],
};


// ════════════════════════════════════════════════════════════════════
//  INIT — get camera + mic, poll server status
// ════════════════════════════════════════════════════════════════════
(async function init() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user', frameRate: { ideal: 30 } },
      audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 44100 },
    });
    S.stream = stream;
    capturePreview.srcObject = stream;
    captureBtn.disabled = false;
  } catch (e) {
    alert('Camera/mic access denied: ' + e.message);
  }
  pollStatus();
})();

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    deviceVal.textContent = d.device || '?';
    if (d.models_loaded) {
      statusDot.classList.add('ok');
      statusText.textContent = d.device === 'cpu'
        ? 'Ready (CPU — voice slow)'
        : `Ready · GPU (${d.device})`;
      S.outputSr = d.sample_rate || 24000;
      return;
    }
  } catch (_) {}
  statusDot.classList.add('warn');
  statusText.textContent = 'Loading models…';
  setTimeout(pollStatus, 2500);
}


// ════════════════════════════════════════════════════════════════════
//  TAB SWITCHING
// ════════════════════════════════════════════════════════════════════
function setupTabs(tabs, panes) {
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => {
      tabs.forEach(t => t.classList.remove('active'));
      panes.forEach(p => p.classList.add('hidden'));
      tab.classList.add('active');
      panes[i].classList.remove('hidden');
    });
  });
}

setupTabs(
  [faceCaptureTab, faceUploadTab],
  [faceCapturePane, faceUploadPane]
);
setupTabs(
  [voiceRecordTab, voiceUploadTab],
  [voiceRecordPane, voiceUploadPane]
);


// ════════════════════════════════════════════════════════════════════
//  FACE — CAPTURE FROM WEBCAM
// ════════════════════════════════════════════════════════════════════
captureBtn.addEventListener('click', captureFace);
retakeBtn.addEventListener('click', retakeFace);

async function captureFace() {
  const can = document.createElement('canvas');
  can.width = 640; can.height = 480;
  can.getContext('2d').drawImage(capturePreview, 0, 0, 640, 480);

  captureBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18"><circle cx="12" cy="12" r="10"/></svg> Processing…`;
  captureBtn.disabled = true;

  can.toBlob(async (blob) => {
    const fd = new FormData();
    fd.append('file', blob, 'face.jpg');
    try {
      const r = await fetch('/api/upload-face', { method: 'POST', body: fd });
      const d = await r.json();
      if (d.status === 'ok') {
        capturedSnap.src = URL.createObjectURL(blob);
        capturedSnap.classList.remove('hidden');
        capturePreview.classList.add('hidden');
        faceBadge.classList.remove('hidden');
        retakeBtn.classList.remove('hidden');
        captureBtn.classList.add('hidden');
        markFaceOk();
      } else {
        alert('Face capture failed: ' + d.message);
        resetCaptureBtn();
      }
    } catch (e) {
      alert('Network error: ' + e.message);
      resetCaptureBtn();
    }
  }, 'image/jpeg', 0.92);
}

function resetCaptureBtn() {
  captureBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="4" fill="currentColor"/></svg> Capture Face`;
  captureBtn.disabled = false;
}

function retakeFace() {
  S.faceOk = false;
  capturedSnap.classList.add('hidden');
  capturePreview.classList.remove('hidden');
  faceBadge.classList.add('hidden');
  retakeBtn.classList.add('hidden');
  captureBtn.classList.remove('hidden');
  faceDoneBadge.classList.add('hidden');
  resetCaptureBtn();
  checkReady();
}


// ════════════════════════════════════════════════════════════════════
//  FACE — UPLOAD FROM FILE
// ════════════════════════════════════════════════════════════════════
function setupDropZone(zone, input, handler) {
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault(); zone.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f) handler(f);
  });
  input.addEventListener('change', (e) => { if (e.target.files[0]) handler(e.target.files[0]); });
  // click on zone triggers input
  zone.addEventListener('click', (e) => {
    if (!e.target.closest('label')) input.click();
  });
}

setupDropZone(faceDropZone, faceFileInput, uploadFaceFile);

async function uploadFaceFile(file) {
  if (!file.type.startsWith('image/')) { alert('Please select an image file.'); return; }

  // Show preview immediately
  const previewUrl = URL.createObjectURL(file);
  faceUploadImg.src = previewUrl;
  faceDropZone.classList.add('hidden');
  faceUploadPreview.classList.remove('hidden');

  const fd = new FormData();
  fd.append('file', file, file.name);
  try {
    const r = await fetch('/api/upload-face', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.status === 'ok') {
      markFaceOk();
    } else {
      alert('No face detected: ' + d.message);
      resetFaceUpload();
    }
  } catch (e) {
    alert('Upload error: ' + e.message);
    resetFaceUpload();
  }
}

faceReuploadBtn.addEventListener('click', resetFaceUpload);

function resetFaceUpload() {
  S.faceOk = false;
  faceUploadPreview.classList.add('hidden');
  faceDropZone.classList.remove('hidden');
  faceDoneBadge.classList.add('hidden');
  faceFileInput.value = '';
  checkReady();
}

function markFaceOk() {
  S.faceOk = true;
  faceDoneBadge.classList.remove('hidden');
  checkReady();
}


// ════════════════════════════════════════════════════════════════════
//  VOICE — RECORD FROM MIC
// ════════════════════════════════════════════════════════════════════
recBtn.addEventListener('click', () => {
  if (S.recording) stopRecording(); else startRecording();
});

rerecordBtn.addEventListener('click', () => {
  // Reset voice, show mic again
  S.voiceOk = false;
  voiceActions.classList.add('hidden');
  voiceDoneBadge.classList.add('hidden');
  tooShortWarn.classList.add('hidden');
  recBtn.style.display = '';
  recHint.classList.remove('hidden');
  recHint.textContent = 'Click mic to record 5–10 s of speech';
  checkReady();
});

async function startRecording() {
  try {
    const audioStream = new MediaStream(S.stream.getAudioTracks());
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(audioStream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    S.recChunks = [];
    S.recCtx = ctx;

    proc.onaudioprocess = (e) => {
      S.recChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    src.connect(proc);
    proc.connect(ctx.destination);

    S.recording = true;
    S.recStart = Date.now();
    recBtn.classList.add('recording');
    recTimer.classList.remove('hidden');
    recHint.classList.add('hidden');
    tooShortWarn.classList.add('hidden');
    S.recInterval = setInterval(updateTimer, 200);

    // Auto-stop at 15s
    setTimeout(() => { if (S.recording) stopRecording(); }, 15000);
  } catch (e) {
    alert('Mic error: ' + e.message);
  }
}

function updateTimer() {
  const s = ((Date.now() - S.recStart) / 1000) | 0;
  recTime.textContent = `00:${String(s).padStart(2, '0')}`;
}

async function stopRecording() {
  S.recording = false;
  clearInterval(S.recInterval);
  recBtn.classList.remove('recording');
  recTimer.classList.add('hidden');
  recHint.classList.remove('hidden');
  recHint.textContent = 'Processing…';

  const sampleRate = S.recCtx ? S.recCtx.sampleRate : 44100;
  if (S.recCtx) { try { S.recCtx.close(); } catch (_) {} }

  const total = S.recChunks.reduce((s, c) => s + c.length, 0);
  const buf = new Float32Array(total);
  let off = 0;
  for (const c of S.recChunks) { buf.set(c, off); off += c.length; }

  const durationSec = total / sampleRate;
  if (durationSec < 1.0) {
    recHint.textContent = 'Click mic to record 5–10 s of speech';
    tooShortWarn.classList.remove('hidden');
    return;
  }

  const wav = encodeWAV(buf, sampleRate);
  await uploadVoiceBlob(wav);
}


// ════════════════════════════════════════════════════════════════════
//  VOICE — UPLOAD FROM FILE
// ════════════════════════════════════════════════════════════════════
setupDropZone(voiceDropZone, voiceFileInput, uploadVoiceFile);

async function uploadVoiceFile(file) {
  if (!file.type.startsWith('audio/') && !file.name.match(/\.(wav|mp3|m4a|ogg|flac|aac)$/i)) {
    alert('Please select an audio file.'); return;
  }
  audioFilename.textContent = file.name;
  voiceDropZone.classList.add('hidden');
  voiceUploadPreview.classList.remove('hidden');
  await uploadVoiceBlob(file, file.name);
}

voiceReuploadBtn.addEventListener('click', resetVoiceUpload);

function resetVoiceUpload() {
  S.voiceOk = false;
  voiceUploadPreview.classList.add('hidden');
  voiceDropZone.classList.remove('hidden');
  voiceDoneBadge.classList.add('hidden');
  voiceFileInput.value = '';
  checkReady();
}

async function uploadVoiceBlob(blob, filename = 'voice.wav') {
  const fd = new FormData();
  fd.append('file', blob, filename);
  try {
    const r = await fetch('/api/upload-voice', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.status === 'ok') {
      markVoiceOk(d.sample_rate);
    } else {
      alert('Voice upload failed: ' + d.message);
      if (voiceRecordPane.classList.contains('hidden') === false) {
        // was recording tab
        recHint.textContent = 'Click mic to record 5–10 s of speech';
      }
    }
  } catch (e) {
    alert('Network error: ' + e.message);
    recHint.textContent = 'Click mic to record 5–10 s of speech';
  }
}

function markVoiceOk(sr) {
  S.voiceOk = true;
  S.outputSr = sr || 24000;
  voiceDoneBadge.classList.remove('hidden');
  tooShortWarn.classList.add('hidden');

  // For record tab: hide mic, show actions
  recBtn.style.display = 'none';
  recHint.classList.add('hidden');
  voiceActions.classList.remove('hidden');
  checkReady();
}


// ════════════════════════════════════════════════════════════════════
//  VOICE — TEXT TO SPEECH (TTS)
// ════════════════════════════════════════════════════════════════════
ttsGenerateBtn.addEventListener('click', async () => {
  const text = ttsTextInput.value.trim();
  if (!text) {
    alert("Please enter some text to generate speech.");
    return;
  }
  
  if (!S.voiceOk) {
    alert("Please upload or record a reference voice first.");
    return;
  }

  const originalText = ttsGenerateBtn.textContent;
  ttsGenerateBtn.textContent = 'Generating...';
  ttsGenerateBtn.disabled = true;
  ttsAudioPlayer.classList.add('hidden');
  ttsAudioPlayer.src = '';

  try {
    const res = await fetch('/api/generate-tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.message || 'Server error');
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    ttsAudioPlayer.src = url;
    ttsAudioPlayer.classList.remove('hidden');
    ttsAudioPlayer.play();
  } catch (err) {
    alert("TTS failed: " + err.message);
  } finally {
    ttsGenerateBtn.textContent = originalText;
    ttsGenerateBtn.disabled = false;
  }
});


// ════════════════════════════════════════════════════════════════════
//  READY CHECK + GO LIVE
// ════════════════════════════════════════════════════════════════════
function checkReady() {
  const ok = S.faceOk && S.voiceOk;
  liveBtn.disabled = !ok;
  liveBtn.classList.toggle('disabled', !ok);
}

liveBtn.addEventListener('click', goLive);

async function goLive() {
  if (!S.stream) { alert('No camera stream available'); return; }
  setupPhase.classList.add('hidden');
  livePhase.classList.remove('hidden');
  S.live = true;
  webcamEl.srcObject = S.stream;
  startVideoWS();
  startAudioWS();
}


// ════════════════════════════════════════════════════════════════════
//  VIDEO WEBSOCKET
//  RAf loop → encode → send → receive swapped JPEG → display
//  Back-pressure: only one frame outstanding at a time (pending flag)
// ════════════════════════════════════════════════════════════════════
function startVideoWS() {
  const ws = new WebSocket(`ws://${location.host}/ws/video`);
  S.videoWs = ws;

  // Off-screen video element (separate from display element)
  const vid = document.createElement('video');
  vid.srcObject = new MediaStream(S.stream.getVideoTracks());
  vid.muted = true;
  vid.play();

  // Encode at 320×240 for speed — server resizes to 640×480 anyway
  const can = document.createElement('canvas');
  can.width = 320; can.height = 240;
  const ctx = can.getContext('2d');

  let wsReady = false;
  let pending = false;
  let sendTimestamp = 0;

  function loop() {
    if (!S.live) return;
    requestAnimationFrame(loop);

    if (!wsReady || pending) return;

    // Throttle to 30fps
    const now = performance.now();
    if (now - S.lastSendTime < 33) return;
    S.lastSendTime = now;
    sendTimestamp = now;

    ctx.drawImage(vid, 0, 0, 320, 240);
    can.toBlob((blob) => {
      if (blob && ws.readyState === WebSocket.OPEN) {
        pending = true;
        ws.send(blob);
      }
    }, 'image/jpeg', 0.50);
  }

  ws.onopen = () => { wsReady = true; loop(); };

  ws.onmessage = (e) => {
    pending = false;

    // Latency
    const lat = performance.now() - sendTimestamp;
    S.latencySamples.push(lat);
    while (S.latencySamples.length > 20) S.latencySamples.shift();
    const avgLat = S.latencySamples.reduce((a, b) => a + b, 0) / S.latencySamples.length;
    latencyVal.textContent = avgLat.toFixed(0) + ' ms';

    const blob = new Blob([e.data], { type: 'image/jpeg' });
    const url = URL.createObjectURL(blob);
    const old = swappedView.src;
    swappedView.onload = () => {
      URL.revokeObjectURL(url);
      if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
    };
    swappedView.src = url;

    // FPS counter
    const now = performance.now();
    S.frameTimes.push(now);
    while (S.frameTimes.length > 30) S.frameTimes.shift();
    if (S.frameTimes.length > 1) {
      const dt = (S.frameTimes[S.frameTimes.length - 1] - S.frameTimes[0]) / 1000;
      fpsVal.textContent = ((S.frameTimes.length - 1) / dt).toFixed(1) + ' fps';
    }
  };

  ws.onerror = () => { fpsVal.textContent = 'error'; wsReady = false; pending = false; };
  ws.onclose = () => { fpsVal.textContent = 'off';   wsReady = false; pending = false; };
}


// ════════════════════════════════════════════════════════════════════
//  AUDIO WEBSOCKET
//  Capture mic → 1.5s float32 PCM chunks → WS → cloned PCM → play
// ════════════════════════════════════════════════════════════════════
function startAudioWS() {
  const ws = new WebSocket(`ws://${location.host}/ws/audio`);
  ws.binaryType = 'arraybuffer';
  S.audioWs = ws;

  const playCtx = new AudioContext();
  let nextPlay = 0;
  let sending = false;
  let liveShortTimer = null;

  // Resume AudioContext (autoplay policy)
  const resume = () => playCtx.resume().catch(() => {});
  document.addEventListener('click', resume, { once: true });
  resume();

  ws.onopen = () => {
    audioVal.textContent = 'connected';

    const capCtx = new AudioContext();
    S.captureCtx = capCtx;

    const src = capCtx.createMediaStreamSource(
      new MediaStream(S.stream.getAudioTracks())
    );
    const proc = capCtx.createScriptProcessor(4096, 1, 1);

    const TARGET_SR = 16000;
    let buf = [];
    let bufLen = 0;
    let pttActive = false;
    const pttBtn = document.getElementById('pttBtn');

    // PTT Events
    const startPtt = (e) => {
      e.preventDefault();
      if (!S.live) return;
      pttActive = true;
      pttBtn.classList.add('recording');
      pttBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor" width="18" height="18"><path d="M12 14c1.66 0 2.99-1.34 2.99-3L15 5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z"/></svg> Recording...`;
      buf = [];
      bufLen = 0;
    };

    const stopPtt = (e) => {
      e.preventDefault();
      if (!pttActive) return;
      pttActive = false;
      pttBtn.classList.remove('recording');
      pttBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor" width="18" height="18"><path d="M12 14c1.66 0 2.99-1.34 2.99-3L15 5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z"/></svg> Hold to Talk`;
      
      if (bufLen > 0 && !sending) {
        const full = new Float32Array(bufLen);
        let o = 0;
        for (const b of buf) { full.set(b, o); o += b.length; }
        buf = []; bufLen = 0;

        if (ws.readyState === WebSocket.OPEN) {
          sending = true;
          audioVal.textContent = 'processing…';
          ws.send(full.buffer);
        }
      } else {
        buf = []; bufLen = 0;
      }
    };

    pttBtn.addEventListener('mousedown', startPtt);
    pttBtn.addEventListener('touchstart', startPtt);
    
    // Listen on window for release to prevent getting stuck if cursor moves off button
    window.addEventListener('mouseup', stopPtt);
    window.addEventListener('touchend', stopPtt);

    proc.onaudioprocess = (e) => {
      if (!S.live || !pttActive) return;
      const raw = e.inputBuffer.getChannelData(0);
      const ds = downsample(raw, capCtx.sampleRate, TARGET_SR);
      buf.push(ds);
      bufLen += ds.length;
    };

    src.connect(proc);
    proc.connect(capCtx.destination);
  };

  ws.onmessage = async (e) => {
    // ── JSON control messages ──
    if (typeof e.data === 'string') {
      sending = false;
      try {
        const msg = JSON.parse(e.data);
        if (msg.type === 'config') {
          S.outputSr = msg.sample_rate;
        } else if (msg.type === 'too_short') {
          audioVal.textContent = 'too short (' + msg.seconds + 's)';
          showLiveShortWarn();
        } else if (msg.type === 'no_speech') {
          audioVal.textContent = 'no speech';
        } else if (msg.type === 'not_ready') {
          audioVal.textContent = 'model loading…';
        } else if (msg.type === 'error') {
          audioVal.textContent = 'err';
          console.error('Audio WS error:', msg.message);
        }
      } catch (_) {}
      return;
    }

    // ── Binary: cloned audio PCM float32 ──
    sending = false;
    const pcm = new Float32Array(e.data);
    if (pcm.length === 0) { audioVal.textContent = 'empty output'; return; }

    try {
      if (playCtx.state === 'suspended') await playCtx.resume();

      const abuf = playCtx.createBuffer(1, pcm.length, S.outputSr);
      abuf.getChannelData(0).set(pcm);
      const source = playCtx.createBufferSource();
      source.buffer = abuf;
      source.connect(playCtx.destination);

      const now = playCtx.currentTime;
      const t = Math.max(now + 0.05, nextPlay);
      source.start(t);
      nextPlay = t + abuf.duration;

      audioVal.textContent = '▶ playing';
      source.onended = () => { if (audioVal.textContent === '▶ playing') audioVal.textContent = 'idle'; };
    } catch (err) {
      console.error('Playback error:', err);
      audioVal.textContent = 'playback err';
    }
  };

  ws.onerror = () => { audioVal.textContent = 'ws error'; sending = false; };
  ws.onclose = () => { audioVal.textContent = 'disconnected'; sending = false; };

  function showLiveShortWarn() {
    liveShortWarn.classList.remove('hidden');
    clearTimeout(liveShortTimer);
    liveShortTimer = setTimeout(() => liveShortWarn.classList.add('hidden'), 4000);
  }
}


// ════════════════════════════════════════════════════════════════════
//  STOP
// ════════════════════════════════════════════════════════════════════
stopBtn.addEventListener('click', () => {
  S.live = false;
  if (S.videoWs)   { try { S.videoWs.close(); }   catch (_) {} S.videoWs = null; }
  if (S.audioWs)   { try { S.audioWs.close(); }   catch (_) {} S.audioWs = null; }
  if (S.captureCtx){ try { S.captureCtx.close(); } catch (_) {} S.captureCtx = null; }

  S.frameTimes = [];
  S.latencySamples = [];
  fpsVal.textContent = '— fps';
  audioVal.textContent = 'idle';
  latencyVal.textContent = '—';

  livePhase.classList.add('hidden');
  setupPhase.classList.remove('hidden');

  // Put preview stream back
  capturePreview.srcObject = S.stream;
});


// ════════════════════════════════════════════════════════════════════
//  HELPERS
// ════════════════════════════════════════════════════════════════════
function downsample(buf, fromRate, toRate) {
  if (fromRate === toRate) return new Float32Array(buf);
  const ratio = fromRate / toRate;
  const len = Math.round(buf.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const si = i * ratio;
    const lo = si | 0;
    const hi = Math.min(lo + 1, buf.length - 1);
    const f = si - lo;
    out[i] = buf[lo] * (1 - f) + buf[hi] * f;
  }
  return out;
}

function encodeWAV(samples, sampleRate) {
  const len = samples.length;
  const buf = new ArrayBuffer(44 + len * 2);
  const v = new DataView(buf);
  const w = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + len * 2, true);
  w(8, 'WAVE'); w(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true);
  v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, len * 2, true);
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}
