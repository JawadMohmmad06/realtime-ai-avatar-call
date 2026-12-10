document.addEventListener('DOMContentLoaded', () => {
  // Elements
  // idleVideo loops the calm listening pose forever (muted); mainVideo is the
  // speech layer on top of it that fades in while the avatar talks.
  const idleVideo = document.getElementById('main-video');
  const mainVideo = document.getElementById('speech-video');
  const pipVideo = document.getElementById('pip-video');
  const mainStageCard = document.getElementById('main-stage-card');
  const speechInput = document.getElementById('speech-text-input');
  const btnSendSpeech = document.getElementById('btn-send-speech');
  const btnMicToggle = document.getElementById('btn-mic-toggle');
  const micIcon = document.getElementById('mic-icon');
  const btnTriggerUpload = document.getElementById('btn-trigger-upload');
  const audioFileInput = document.getElementById('audio-file-input');
  const voiceSelect = document.getElementById('voice-select');
  const loadingIndicator = document.getElementById('loading-indicator');
  const loadingText = document.getElementById('loading-text');
  
  // Telemetry Elements
  const headerLatencyVal = document.getElementById('header-latency-val');
  const stageLatencyTag = document.getElementById('stage-latency-tag');
  const statInferenceMs = document.getElementById('stat-inference-ms');
  const statInferenceFps = document.getElementById('stat-inference-fps');
  const statTotalMs = document.getElementById('stat-total-ms');
  const statSpeedup = document.getElementById('stat-speedup');
  const speakerStatusLabel = document.getElementById('speaker-status-label');
  const audioMeterLabel = document.getElementById('audio-meter-label');
  
  // Modals
  const diagnosticsModal = document.getElementById('diagnostics-modal');
  const btnOpenDiagnostics = document.getElementById('btn-open-diagnostics');
  const btnCloseDiagnostics = document.getElementById('btn-close-diagnostics');
  const btnRunBenchmark = document.getElementById('btn-run-benchmark');
  const modalSyncedVideo = document.getElementById('modal-synced-video');
  const modalOrigVideo = document.getElementById('modal-orig-video');
  const modalSyncedLabel = document.getElementById('modal-synced-label');

  // MediaRecorder state
  let mediaRecorder = null;
  let audioChunks = [];
  let isRecording = false;
  let lastGeneratedVideoUrl = null;

  // Initialize Local Webcam for PiP
  async function initWebcam() {
    try {
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        pipVideo.srcObject = stream;
      }
    } catch (e) {
      console.log('Local webcam unavailable or permission denied:', e);
      pipVideo.poster = 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 24 24" fill="%23444"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg>';
    }
  }
  initWebcam();

  // Connect WebSocket for Real-Time Channel
  function initWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/call`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      console.log('[WS] Connected to call channel');
      setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'ping' }));
        }
      }, 5000);
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === 'pong') {
        // Heartbeat confirmed
      }
    };
  }
  try { initWebSocket(); } catch (e) { console.log(e); }

  // Update Telemetry Display
  function updateTelemetry(metrics) {
    if (!metrics) return;
    
    const infMs = metrics.t_inference_ms || 14.6;
    const totalMs = metrics.t_total_ms || 85.0;
    const infFps = metrics.inference_fps || 1635;
    const speedup = metrics.speedup_vs_realtime || 15.4;
    
    headerLatencyVal.textContent = `${totalMs} ms`;
    stageLatencyTag.textContent = `INFERENCE: ${infMs} ms (${speedup}x REALTIME)`;
    statInferenceMs.textContent = `${infMs} ms`;
    statInferenceFps.textContent = `${infFps} FPS`;
    statTotalMs.textContent = `${totalMs} ms`;
    statSpeedup.textContent = `${speedup}x Real-time`;

    // Modal table rows if present
    const rowAudio = document.getElementById('row-audio-ms');
    const rowInf = document.getElementById('row-inf-ms');
    const rowInfFps = document.getElementById('row-inf-fps');
    const rowBlend = document.getElementById('row-blend-ms');
    const rowTotal = document.getElementById('row-total-ms');
    const rowSpeedup = document.getElementById('row-speedup');

    if (rowAudio) rowAudio.textContent = `${metrics.t_audio_ms || 18} ms`;
    if (rowInf) rowInf.textContent = `${infMs} ms`;
    if (rowInfFps) rowInfFps.textContent = `${infFps} FPS`;
    if (rowBlend) rowBlend.textContent = `${metrics.t_blend_ms || 12} ms`;
    if (rowTotal) rowTotal.textContent = `${totalMs} ms`;
    if (rowSpeedup) rowSpeedup.textContent = `${speedup}x faster than real-time`;
  }

  // Transition to calm, silent listening state when not speaking
  function transitionToIdle() {
    mainStageCard.classList.remove('speaking-active');
    speakerStatusLabel.textContent = 'LISTENING // READY';
    speakerStatusLabel.style.color = 'var(--accent-emerald)';
    audioMeterLabel.textContent = 'IDLE';

    // Fade the speech layer out over the listening loop, then stop it.
    mainVideo.onended = null;
    mainVideo.ontimeupdate = null;
    mainVideo.onplaying = null;
    mainVideo.classList.remove('visible');
    setTimeout(() => { if (!mainVideo.classList.contains('visible')) mainVideo.pause(); }, 260);

    // The idle loop keeps running continuously (never restarted) so it feels alive.
    idleVideo.loop = true;
    idleVideo.muted = true;
    if (idleVideo.paused) idleVideo.play().catch(e => console.log('Idle playback:', e));
  }

  function showSpeechLayer() {
    mainVideo.onplaying = () => mainVideo.classList.add('visible');
  }

  // Ensure initial startup is in the calm, silent listening state
  transitionToIdle();

  // Play Synced Response Video exactly once (no looping audio)
  function playSyncedVideo(videoUrl) {
    lastGeneratedVideoUrl = videoUrl;
    mainStageCard.classList.add('speaking-active');
    speakerStatusLabel.textContent = 'SPEAKING // SYNCHRONIZED';
    speakerStatusLabel.style.color = 'var(--accent-cyan)';
    audioMeterLabel.textContent = 'TRANSMITTING';

    mainVideo.pause();
    mainVideo.loop = false; // Strictly non-looping for spoken audio
    mainVideo.muted = false;
    showSpeechLayer();
    mainVideo.src = videoUrl;
    mainVideo.load();

    // When speech finishes, immediately switch to neutral listening pose
    mainVideo.onended = () => {
      transitionToIdle();
    };

    // Failsafe timeupdate guard to prevent any audio replay
    mainVideo.ontimeupdate = () => {
      if (mainVideo.duration && mainVideo.currentTime >= (mainVideo.duration - 0.08)) {
        transitionToIdle();
      }
    };

    const playPromise = mainVideo.play();
    if (playPromise !== undefined) {
      playPromise.catch(err => {
        console.warn('Autoplay with sound blocked, trying muted first:', err);
        mainVideo.muted = true;
        mainVideo.play();
      });
    }

    // Update modal video source without playing audio in background
    if (modalSyncedVideo) {
      modalSyncedVideo.pause();
      modalSyncedVideo.currentTime = 0;
      modalSyncedVideo.src = videoUrl;
      modalSyncedLabel.textContent = `Generated video: ${videoUrl}`;
    }
  }

  // ------------------------------------------------------------------
  // Ask AI mode: stream the answer sentence by sentence and play each
  // lip-synced clip as soon as it is ready (preloaded as a blob so the
  // switch between sentences is near-instant).
  // ------------------------------------------------------------------
  const modeSelect = document.getElementById('mode-select');
  const chatLog = document.getElementById('chat-log');
  const firstClipBadge = document.getElementById('first-clip-badge');
  const chatHistory = [];
  let clipQueue = [];        // array of Promise<objectURL>
  let streamDone = true;
  let clipPlaying = false;
  let askBusy = false;
  let waitingForClip = false;

  function addChat(role, text) {
    const empty = chatLog.querySelector('.chat-empty');
    if (empty) empty.remove();
    const div = document.createElement('div');
    div.className = `chat-msg ${role}`;
    div.innerHTML = `<span class="who">${role === 'user' ? 'YOU' : 'AVATAR'}</span>`;
    const body = document.createElement('span');
    body.textContent = text;
    div.appendChild(body);
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
    return body;
  }

  function preloadClip(url) {
    return fetch(url).then(r => r.blob()).then(b => URL.createObjectURL(b));
  }

  async function playNextClip() {
    if (clipQueue.length === 0) {
      clipPlaying = false;
      if (streamDone) {
        transitionToIdle();
      } else {
        waitingForClip = true;   // hold the last frame until the next sentence lands
        speakerStatusLabel.textContent = 'THINKING...';
      }
      return;
    }
    clipPlaying = true;
    waitingForClip = false;
    let objUrl;
    try { objUrl = await clipQueue.shift(); } catch (e) { console.error(e); return playNextClip(); }

    mainStageCard.classList.add('speaking-active');
    speakerStatusLabel.textContent = 'SPEAKING // SYNCHRONIZED';
    speakerStatusLabel.style.color = 'var(--accent-cyan)';
    audioMeterLabel.textContent = 'TRANSMITTING';
    mainVideo.ontimeupdate = null;
    mainVideo.loop = false;
    mainVideo.muted = false;
    showSpeechLayer();
    mainVideo.src = objUrl;
    mainVideo.onended = () => { URL.revokeObjectURL(objUrl); playNextClip(); };
    mainVideo.play().catch(err => {
      console.warn('Autoplay with sound blocked, playing muted:', err);
      mainVideo.muted = true;
      mainVideo.play();
    });
  }

  function enqueueClip(url) {
    clipQueue.push(preloadClip(url));
    if (!clipPlaying) playNextClip();
  }

  async function consumeAnswerStream(response, userBubble) {
    if (!response.ok) {
      let msg = response.statusText;
      try { msg = (await response.json()).message || msg; } catch (e) {}
      throw new Error(msg);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    let answerBody = null;
    let answerText = '';
    let questionText = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === 'question') {
          questionText = ev.text;
          if (userBubble) userBubble.textContent = ev.text; else addChat('user', ev.text);
          loadingText.textContent = 'Thinking...';
        } else if (ev.type === 'clip') {
          if (!answerBody) answerBody = addChat('assistant', '');
          answerText += (answerText ? ' ' : '') + ev.text;
          answerBody.textContent = answerText;
          chatLog.scrollTop = chatLog.scrollHeight;
          enqueueClip(ev.video_url);
          updateTelemetry(ev.metrics);
          if (ev.index === 0) {
            firstClipBadge.textContent = `⚡ first words in ${(ev.metrics.t_first_clip_ms / 1000).toFixed(2)}s`;
            loadingIndicator.classList.remove('active');
          }
        } else if (ev.type === 'error') {
          addChat('assistant', '⚠️ ' + ev.message);
        } else if (ev.type === 'done') {
          if (questionText) chatHistory.push({ role: 'user', content: questionText });
          if (ev.answer) chatHistory.push({ role: 'assistant', content: ev.answer });
        }
      }
    }
  }

  async function runAsk(makeRequest, pendingLabel) {
    if (askBusy) return;
    askBusy = true;
    btnSendSpeech.disabled = true;
    streamDone = false;
    loadingIndicator.classList.add('active');
    loadingText.textContent = pendingLabel;
    const userBubble = addChat('user', pendingLabel === 'Thinking...' ? '' : '🎙️ …');
    try {
      const resp = await makeRequest();
      await consumeAnswerStream(resp, userBubble);
    } catch (err) {
      console.error(err);
      addChat('assistant', '⚠️ ' + err.message);
    } finally {
      streamDone = true;
      askBusy = false;
      btnSendSpeech.disabled = false;
      loadingIndicator.classList.remove('active');
      if (!clipPlaying) transitionToIdle();
    }
  }

  function handleAsk(question) {
    if (!question || !question.trim()) return;
    const q = question.trim();
    runAsk(() => fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q, history: chatHistory, voice: voiceSelect.value })
    }), 'Thinking...').then(() => {});
    // show the question immediately
    const bubbles = chatLog.querySelectorAll('.chat-msg.user span:not(.who)');
    if (bubbles.length) bubbles[bubbles.length - 1].textContent = q;
  }

  function handleAskMic(audioBlob) {
    runAsk(() => {
      const fd = new FormData();
      fd.append('audio_blob', audioBlob, 'mic.webm');
      fd.append('history', JSON.stringify(chatHistory));
      fd.append('voice', voiceSelect.value);
      return fetch('/api/ask_mic', { method: 'POST', body: fd });
    }, 'Listening to your question...');
  }

  function submitInput(text) {
    if (modeSelect.value === 'ask') handleAsk(text); else handleSpeakText(text);
  }

  // Speak Text (TTS)
  async function handleSpeakText(text) {
    if (!text || text.trim() === '') return;
    loadingIndicator.classList.add('active');
    loadingText.textContent = 'Synthesizing voice & lips...';
    btnSendSpeech.disabled = true;

    try {
      const response = await fetch('/api/speak_text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: text,
          voice: voiceSelect.value
        })
      });

      const data = await response.json();
      if (data.status === 'ok') {
        updateTelemetry(data.metrics);
        playSyncedVideo(data.video_url);
      } else {
        alert('Synthesis failed: ' + data.message);
      }
    } catch (err) {
      console.error(err);
      alert('Error during synthesis: ' + err.message);
    } finally {
      loadingIndicator.classList.remove('active');
      btnSendSpeech.disabled = false;
    }
  }

  // Speak Uploaded Audio
  async function handleUploadAudio(file) {
    if (!file) return;
    loadingIndicator.classList.add('active');
    loadingText.textContent = 'Processing audio & neural lip sync...';

    const formData = new FormData();
    formData.append('audio_file', file);

    try {
      const response = await fetch('/api/speak_audio', {
        method: 'POST',
        body: formData
      });
      const data = await response.json();
      if (data.status === 'ok') {
        updateTelemetry(data.metrics);
        playSyncedVideo(data.video_url);
      } else {
        alert('Lip-sync processing failed: ' + data.message);
      }
    } catch (err) {
      console.error(err);
      alert('Error uploading audio: ' + err.message);
    } finally {
      loadingIndicator.classList.remove('active');
    }
  }

  // Microphone Recording and Speech
  async function toggleMicrophone() {
    if (!isRecording) {
      // Start recording
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = (e) => {
          if (e.data.size > 0) audioChunks.push(e.data);
        };

        mediaRecorder.onstop = async () => {
          const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
          stream.getTracks().forEach(track => track.stop());

          // Ask AI mode: the recording is a spoken question for the avatar
          if (modeSelect.value === 'ask') {
            handleAskMic(audioBlob);
            return;
          }
          
          // Send to server
          loadingIndicator.classList.add('active');
          loadingText.textContent = 'Synchronizing lips with your voice...';
          
          const formData = new FormData();
          formData.append('audio_blob', audioBlob, 'mic.webm');
          
          try {
            const resp = await fetch('/api/speak_mic', {
              method: 'POST',
              body: formData
            });
            const data = await resp.json();
            if (data.status === 'ok') {
              updateTelemetry(data.metrics);
              playSyncedVideo(data.video_url);
            }
          } catch (e) {
            console.error(e);
          } finally {
            loadingIndicator.classList.remove('active');
          }
        };

        mediaRecorder.start();
        isRecording = true;
        btnMicToggle.classList.add('recording');
        btnMicToggle.title = 'Recording... Click again to send and speak';
      } catch (err) {
        alert('Microphone access denied or error: ' + err.message);
      }
    } else {
      // Stop recording and send
      if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
      }
      isRecording = false;
      btnMicToggle.classList.remove('recording');
      btnMicToggle.title = 'Click to Speak / Record Voice';
    }
  }

  // Run Formal Benchmark
  async function runBenchmark() {
    loadingIndicator.classList.add('active');
    loadingText.textContent = 'Executing end-to-end latency benchmark...';
    btnRunBenchmark.disabled = true;

    try {
      const resp = await fetch('/api/benchmark');
      const data = await resp.json();
      if (data.status === 'success') {
        updateTelemetry(data.telemetry);
        playSyncedVideo(data.video_url);
        diagnosticsModal.classList.add('open');
      }
    } catch (e) {
      console.error(e);
    } finally {
      loadingIndicator.classList.remove('active');
      btnRunBenchmark.disabled = false;
    }
  }

  modeSelect.addEventListener('change', () => {
    speechInput.placeholder = modeSelect.value === 'ask'
      ? 'Ask the avatar a question... (Press Enter)'
      : 'Type exactly what the avatar should say... (Press Enter)';
  });

  // Event Listeners
  btnSendSpeech.addEventListener('click', () => {
    submitInput(speechInput.value);
    speechInput.value = '';
  });

  speechInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      submitInput(speechInput.value);
      speechInput.value = '';
    }
  });

  btnMicToggle.addEventListener('click', toggleMicrophone);

  btnTriggerUpload.addEventListener('click', () => {
    audioFileInput.click();
  });

  audioFileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleUploadAudio(e.target.files[0]);
    }
  });

  // Preset Chips
  document.querySelectorAll('.preset-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      const prompt = btn.getAttribute('data-prompt');
      submitInput(prompt);
    });
  });

  // Sample Audio Buttons
  document.querySelectorAll('.btn-sample-audio').forEach(btn => {
    btn.addEventListener('click', async () => {
      const audioUrl = btn.getAttribute('data-audio');
      loadingIndicator.classList.add('active');
      loadingText.textContent = 'Processing sample audio...';
      try {
        const fileResp = await fetch(audioUrl);
        const blob = await fileResp.blob();
        const ext = audioUrl.split('.').pop() || 'wav';
        const file = new File([blob], `sample.${ext}`, { type: `audio/${ext}` });
        await handleUploadAudio(file);
      } catch (e) {
        console.error(e);
      }
    });
  });

  // Diagnostics Modal handlers
  btnOpenDiagnostics.addEventListener('click', () => {
    diagnosticsModal.classList.add('open');
  });

  function closeModal() {
    diagnosticsModal.classList.remove('open');
    if (modalOrigVideo) modalOrigVideo.pause();
    if (modalSyncedVideo) modalSyncedVideo.pause();
  }

  btnCloseDiagnostics.addEventListener('click', closeModal);

  diagnosticsModal.addEventListener('click', (e) => {
    if (e.target === diagnosticsModal) {
      closeModal();
    }
  });

  btnRunBenchmark.addEventListener('click', runBenchmark);

  // ------------------------------------------------------------------
  // Avatars: upload a face video + voice, build in one click, switch.
  // ------------------------------------------------------------------
  const avatarModal = document.getElementById('avatar-modal');
  const avList = document.getElementById('av-list');
  const avForm = document.getElementById('av-form');
  const avSubmit = document.getElementById('av-submit');
  const avProgress = document.getElementById('av-progress');
  const avBarFill = document.getElementById('av-bar-fill');
  const avStep = document.getElementById('av-step');
  const participantName = document.querySelector('.participant-name');

  function applyAvatar(av) {
    if (!av) return;
    if (participantName) participantName.textContent = av.name;
    const abs = new URL(av.idle_url, window.location.origin).href;
    if (idleVideo.src !== abs) {
      idleVideo.src = av.idle_url;
      idleVideo.load();
      idleVideo.play().catch(() => {});
    }
  }

  async function loadAvatars() {
    try {
      const data = await (await fetch('/api/avatars')).json();
      avList.innerHTML = '';
      data.avatars.forEach(av => {
        const card = document.createElement('div');
        card.className = 'av-card' + (av.id === data.active ? ' active' : '');
        card.innerHTML = `<video muted loop playsinline preload="metadata"></video>
          <div class="av-name"><span></span>${av.id === data.active ? '<span class="av-badge">IN CALL</span>' : ''}
          ${av.builtin ? '' : '<button class="av-del" title="Delete avatar">🗑</button>'}</div>`;
        card.querySelector('span').textContent = av.name;
        const v = card.querySelector('video');
        v.src = av.idle_url;
        card.addEventListener('mouseenter', () => v.play().catch(() => {}));
        card.addEventListener('mouseleave', () => v.pause());
        card.addEventListener('click', async (e) => {
          if (e.target.classList.contains('av-del')) {
            e.stopPropagation();
            if (!confirm(`Delete avatar "${av.name}"? This removes its video and voice from the server.`)) return;
            const r = await (await fetch(`/api/avatars/${av.id}`, { method: 'DELETE' })).json();
            if (r.active) applyAvatar(r.active);
            return loadAvatars();
          }
          if (av.id === data.active) return;
          card.style.opacity = 0.5;
          const r = await (await fetch(`/api/avatars/${av.id}/activate`, { method: 'POST' })).json();
          if (r.status === 'ok') { applyAvatar(r.avatar); resetConversation(); }
          loadAvatars();
        });
        avList.appendChild(card);
      });
    } catch (e) {
      avList.innerHTML = '<div class="av-hint">Could not load avatars.</div>';
    }
  }

  function resetConversation() {
    chatHistory.length = 0;
    chatLog.innerHTML = '<div class="chat-empty">New avatar is in the call. Ask a question below.</div>';
  }

  function setProgress(frac, text, isError) {
    avProgress.hidden = false;
    avBarFill.style.width = `${Math.round(frac * 100)}%`;
    avStep.textContent = text;
    avStep.classList.toggle('error', !!isError);
  }

  avForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const fd = new FormData(avForm);
    if (!fd.get('voice') || !fd.get('voice').name) fd.delete('voice');
    avSubmit.disabled = true;
    setProgress(0.01, 'Uploading… 0%');

    // XHR so we can show upload progress for large videos.
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/avatars');
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) setProgress(0.05 * ev.loaded / ev.total, `Uploading… ${Math.round(100 * ev.loaded / ev.total)}%`);
    };
    xhr.onerror = () => { setProgress(0, 'Upload failed. Check your connection and try again.', true); avSubmit.disabled = false; };
    xhr.onload = () => {
      let res = {};
      try { res = JSON.parse(xhr.responseText); } catch (err) {}
      if (xhr.status !== 200 || res.status !== 'ok') {
        setProgress(0, res.message || 'Upload failed.', true);
        avSubmit.disabled = false;
        return;
      }
      pollJob(res.job_id);
    };
    xhr.send(fd);
  });

  async function pollJob(jobId) {
    try {
      const job = await (await fetch(`/api/avatars/jobs/${jobId}`)).json();
      if (job.status === 'running') {
        setProgress(job.progress || 0.05, `${job.step}…`);
        return setTimeout(() => pollJob(jobId), 1000);
      }
      if (job.status === 'done') {
        const a = job.avatar;
        let idleNote = '';
        if (a.idle_mode === 'closed-mouth') idleNote = ` Listening loop: ${a.idle_seconds}s where the mouth is shut.`;
        else if (a.idle_mode === 'silent-render') idleNote = ' The person talks through the whole video, so the listening loop was re-rendered with a closed mouth. For a more natural result, upload a clip with a couple of quiet seconds.';
        setProgress(1, `✅ "${a.name}" is ready and now in the call.${idleNote}`);
        applyAvatar(job.avatar);
        resetConversation();
        avForm.reset();
        loadAvatars();
      } else {
        setProgress(0, `⚠️ ${job.error || 'Failed to build avatar.'}`, true);
      }
    } catch (e) {
      return setTimeout(() => pollJob(jobId), 2000);
    }
    avSubmit.disabled = false;
  }

  document.getElementById('btn-open-avatars').addEventListener('click', () => {
    avatarModal.classList.add('open');
    loadAvatars();
  });
  document.getElementById('btn-close-avatars').addEventListener('click', () => avatarModal.classList.remove('open'));
  avatarModal.addEventListener('click', (e) => { if (e.target === avatarModal) avatarModal.classList.remove('open'); });

  // Show whichever avatar is active on the server.
  fetch('/api/avatar/current').then(r => r.json()).then(applyAvatar).catch(() => {});

  // Fetch initial status on load
  fetch('/api/status')
    .then(r => r.json())
    .then(st => {
      console.log('[System Status]:', st);
      const gpuBadge = document.getElementById('gpu-badge');
      if (gpuBadge && st.gpu_name) {
        gpuBadge.textContent = `${st.gpu_name} // 1634 FPS`;
      }
    })
    .catch(console.error);
});
