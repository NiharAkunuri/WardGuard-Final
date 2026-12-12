// WardGuard hands-free mode: "Hey Wardy" … speak the round … pause … hear the read-back.
//
//   wake      the phone listens for "Hey Wardy" ON THE DEVICE (Vosk, offline WebAssembly).
//             No audio leaves the phone in this state.
//   capture   after the chime, the round is recorded until the doctor stops talking (a 2-second pause).
//             It is then sent through the normal voice path (Sarvam STT when a key is set, otherwise
//             browser speech).
//   speaking  WardGuard reads back; the wake listener is paused so it never hears itself.
//   …and back to wake: to answer a question or say "confirm", the doctor says "Hey Wardy" again.
//
// Uses globals from index.html: S, $, api, sendTurn, refresh, engine, lang, say, toast, selectBed, holding.
(function () {
  const MODEL_FILE = '/static/vendor/vosk-model-small-en-us-0.15.tar.gz';
  // Vosk grammar: the recogniser may only choose between these phrases, so everything else collapses to
  // [unk] or to a decoy. "Wardy" is not in the model's vocabulary, so we listen for how the model hears it:
  // "hey ward he", "hey ward d", "hey wordy" (and "hey ward wordy"). Decoys soak up look-alikes that would
  // otherwise be forced onto the wake phrase: "hey buddy", "hey body", "hey worthy" (Ravi), "hey hardy"
  // (Audi, Bharti), "hey ward" ("Hey, what are you…"). Only FINAL results count, so say "Hey Wardy", pause
  // for the chime, then speak. Synthetic test (12 voices incl. 3 Indian-English): 44 of 48 wake clips
  // fired; 0 of 45 other ward phrases did ("Hey buddy", "Hey Ravi", "Call the ward boy", "Pulse forty"…).
  const GRAMMAR = JSON.stringify(['hey wordy', 'hey ward he', 'hey ward d', 'hey ward e', 'hey ward', 'hey worthy',
    'hey hardy', 'hey buddy', 'hey body', 'hey what', 'hey wait', '[unk]']);
  const WAKE_RE = /\bhey (?:ward (?:he|d|e|wordy|worthy|body|buddy|hardy)|wordy)\b/;
  // A turn ends on a pause. If the doctor still says "done" out of habit, it is dropped from the text.
  const DONE_TAIL = /[\s,.;:!-]*\b(?:i am |i'm |okay |ok )?done\W*$/i;
  const T = {             // timings in ms
    noSpeechAfterWake: 8000,
    endSilence: 2000,      // this much silence after speech ends the turn
    minSpeech: 300,
    maxTurn: 120000,
    cooldown: 1200,        // ignore the wake word right after we stop speaking
    followUp: 7000,        // after WardGuard asks something, listen this long for the answer, no "Hey Wardy"
  };

  const HF = {
    on: false, state: 'off', model: null, rec: null, ctx: null, stream: null, src: null, node: null,
    noise: 0.004, wakeLock: null, wakeAt: 0, capture: null, sleepUntil: 0, loading: null,
  };
  window.WGHandsFree = HF; // for debugging in the console: WGHandsFree.log shows the last events
  HF.log = [];
  const dbg = m => { HF.log.push(new Date().toISOString().slice(11, 23) + ' ' + m); if (HF.log.length > 60) HF.log.shift(); };

  // ------------------------------------------------------------------ UI
  const btn = $('hfBtn'), stateEl = $('hfState');
  const LABEL = {
    off: 'Hands-free is off. Turn it on, then: "Hey Wardy" → chime → speak → pause.',
    loading: 'Loading the on-device wake word (about 40 MB, first time only)…',
    wake: 'Say "Hey Wardy", wait for the chime, then speak the round. A 2-second pause ends it.',
    reply: 'To answer, say "Hey Wardy", wait for the chime, then the values or "confirm".',
    capture: '● Listening… just pause when you finish.',
    thinking: 'Working on it…',
    speaking: 'WardGuard is speaking… say "Hey Wardy, stop" to cut it off.',
  };
  function setState(s, extra) {
    HF.state = s;
    btn.classList.toggle('on', HF.on);
    btn.textContent = HF.on ? '🎧 Hands-free: On' : '🎧 Hands-free: Off';
    const bedTxt = HF.on && s !== 'loading' ? ` · Bed ${S.sel}` : '';
    stateEl.textContent = (extra || LABEL[s] || '') + bedTxt;
    stateEl.className = 'hint hf-' + s;
    const m = $('mic');
    m.classList.toggle('live', s === 'capture');
    m.classList.toggle('hfwake', s === 'wake' || s === 'reply');
  }
  function refreshAvailability() {
    const ok = !!(S.config && S.config.handsfree_ready);
    btn.disabled = !ok;
    btn.title = ok ? 'Hands-free: "Hey Wardy" is detected on this device, offline'
      : 'Wake-word files are missing: run python scripts/fetch_wakeword.py, or rebuild the Docker image';
    if (HF.on) return;
    if (ok) setState('off');
    else stateEl.textContent = 'Hands-free unavailable: the wake-word files were not downloaded at build time.';
  }
  window.hfRefreshAvailability = refreshAvailability;

  // ------------------------------------------------------------------ chime (Web Audio, no files)
  function chime(kind) {
    if (!HF.ctx) return Promise.resolve();
    const notes = { wake: [660, 990], done: [990, 660], sleep: [660, 440], error: [300, 300] }[kind];
    const t0 = HF.ctx.currentTime + 0.02;
    notes.forEach((f, i) => {
      const o = HF.ctx.createOscillator(), g = HF.ctx.createGain();
      o.frequency.value = f; o.type = 'sine';
      g.gain.setValueAtTime(0, t0 + i * 0.13);
      g.gain.linearRampToValueAtTime(0.18, t0 + i * 0.13 + 0.02);
      g.gain.linearRampToValueAtTime(0, t0 + i * 0.13 + 0.12);
      o.connect(g).connect(HF.ctx.destination); o.start(t0 + i * 0.13); o.stop(t0 + i * 0.13 + 0.13);
    });
    return new Promise(r => setTimeout(r, notes.length * 130 + 200)); // let the chime finish before recording
  }

  // ------------------------------------------------------------------ start / stop
  async function loadModel() {
    if (HF.model) return HF.model;
    if (!HF.loading) {
      HF.loading = (async () => {
        if (!window.Vosk) await new Promise((ok, bad) => {
          const s = document.createElement('script'); s.src = '/static/vendor/vosk.js';
          s.onload = ok; s.onerror = () => bad(new Error('could not load vosk.js')); document.head.appendChild(s);
        });
        // absolute URL: Vosk fetches the model from a blob: worker, where relative URLs don't resolve
        HF.model = await Vosk.createModel(location.origin + MODEL_FILE, -1);
        return HF.model;
      })().catch(e => { HF.loading = null; throw e; });
    }
    return HF.loading;
  }
  function newRecognizer() {
    if (HF.rec) { try { HF.rec.remove(); } catch (e) {} }
    const rec = new HF.model.KaldiRecognizer(HF.ctx.sampleRate, GRAMMAR);
    rec.on('result', m => onWakeText(m.result.text));
    // While WardGuard is talking, our own voice keeps the recogniser from ever closing a phrase, so a final
    // 'result' would only come after the speech ends (and that recogniser is then replaced). Act on the
    // partial text instead: "Hey Wardy" cuts the speech off the moment it is heard.
    rec.on('partialresult', m => onPartialText(m.result && m.result.partial));
    HF.rec = rec;
  }

  async function start() {
    if (HF.on) return;
    HF.on = true; setState('loading');
    try {
      // the AudioContext must be created inside the tap, or mobile browsers keep it muted
      HF.ctx = new (window.AudioContext || window.webkitAudioContext)();
      HF.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      await loadModel();
      if (!HF.on) return; // switched off while loading
      HF.src = HF.ctx.createMediaStreamSource(HF.stream);
      HF.node = HF.ctx.createScriptProcessor(4096, 1, 1);
      HF.node.onaudioprocess = onAudio;
      HF.src.connect(HF.node); HF.node.connect(HF.ctx.destination); // output stays silent
      newRecognizer();
      await keepScreenOn();
      toast('Hands-free on: say "Hey Wardy", wait for the chime, then speak');
      goWake(false);
    } catch (e) {
      const msg = /Permission|NotAllowed|secure/i.test(e.name + e.message)
        ? 'Microphone blocked. Allow mic access; on a phone the page must be opened over HTTPS.'
        : 'Hands-free could not start: ' + e.message;
      stop(); toast(msg); stateEl.textContent = msg;
    }
  }
  function stop() {
    HF.on = false;
    endCapture(null);
    try { HF.node && HF.node.disconnect(); HF.src && HF.src.disconnect(); } catch (e) {}
    if (HF.stream) HF.stream.getTracks().forEach(t => t.stop());
    if (HF.ctx) HF.ctx.close().catch(() => {});
    if (HF.rec) { try { HF.rec.remove(); } catch (e) {} }
    HF.rec = HF.node = HF.src = HF.stream = HF.ctx = null;
    if (HF.wakeLock) { HF.wakeLock.release().catch(() => {}); HF.wakeLock = null; }
    setState('off');
  }
  btn.onclick = () => (HF.on ? stop() : start());

  async function keepScreenOn() { // a web page stops listening when the phone locks; keep the screen on
    try { if (navigator.wakeLock) HF.wakeLock = await navigator.wakeLock.request('screen'); } catch (e) {}
  }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && HF.on) {
      keepScreenOn();
      if (HF.ctx && HF.ctx.state === 'suspended') HF.ctx.resume();
    }
  });

  // ------------------------------------------------------------------ audio loop
  function onAudio(e) {
    const buf = e.inputBuffer, x = buf.getChannelData(0);
    let sum = 0; for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
    const rms = Math.sqrt(sum / x.length);
    if (HF.state === 'wake' || HF.state === 'reply' || HF.state === 'speaking') {
      // slow-tracking noise floor, used to decide when the doctor has stopped talking (not while we talk)
      if (HF.state !== 'speaking') HF.noise = rms < HF.noise ? 0.9 * HF.noise + 0.1 * rms : 0.995 * HF.noise + 0.005 * rms;
      HF.frames = (HF.frames || 0) + 1;
      // While WardGuard is talking the wake listener stays on, so "Hey Wardy" cuts it off (barge-in).
      // Echo cancellation removes most of our own voice, and the grammar only accepts the wake phrase.
      if (!holding && Date.now() > HF.sleepUntil && HF.rec) HF.rec.acceptWaveform(buf);
    } else if (HF.capture) {
      HF.capture.feed(x, rms, buf);
    }
  }
  function speechThreshold() { return Math.max(0.012, HF.noise * 3.5); }

  // ------------------------------------------------------------------ wake word
  // awaitingReply: WardGuard just asked something, so the hint tells the doctor how to answer
  function goWake(afterSpeech = true, awaitingReply = false) {
    if (!HF.on) return;
    if (!['wake', 'reply'].includes(HF.state) && HF.model && HF.ctx) newRecognizer(); // fresh = no stale audio
    HF.sleepUntil = afterSpeech ? Date.now() + T.cooldown : 0; // don't wake on the tail of our own voice
    setState(awaitingReply ? 'reply' : 'wake');
  }
  function onWakeText(text) {
    if (!['wake', 'reply', 'speaking'].includes(HF.state) || !text) return;
    dbg('wake recogniser: ' + text);
    if (WAKE_RE.test(text)) { HF.wakeAt = Date.now(); onWake(); }
  }
  function onPartialText(text) {
    if (HF.state !== 'speaking' || !text) return;
    if (WAKE_RE.test(text)) { dbg('wake recogniser (partial, barge-in): ' + text); HF.wakeAt = Date.now(); onWake(); }
  }
  HF._onPartialText = onPartialText; // for tests in the console
  async function onWake() {
    const barge = HF.state === 'speaking';
    HF.turnSeq = (HF.turnSeq || 0) + 1; // the turn that was speaking must not take over again when it ends
    setState('capture', barge ? '■ Stopped. Listening… say the next thing, or nothing.' : undefined);
    stopSpeech();
    dbg(barge ? 'barge-in: speech stopped' : 'wake');
    await chime('wake');
    // "Hey Wardy, stop" (in any language) or just silence after a barge-in: back to sleep quietly
    listenForTurn(barge ? 5000 : T.noSpeechAfterWake);
  }

  // ------------------------------------------------------------------ capture one turn
  // The turn ends when the doctor stops talking for T.endSilence (2 s), measured on the microphone level
  // with a noise floor that adapts to the ward. 2 minutes is the hard limit.
  // Sarvam: we keep the raw samples and send a 16 kHz WAV. Browser engine: Web Speech transcribes live.
  function listenForTurn(noSpeechMs) {
    if (!HF.on) return;
    const useSarvam = engine() === 'sarvam' && S.config.sarvam_configured;
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!useSarvam && !SR) { toast('No speech recognition in this browser: add a Sarvam key or use Chrome.'); goWake(); return; }
    const started = Date.now();
    dbg(`listen: ${useSarvam ? 'sarvam' : 'browser'} noSpeech=${noSpeechMs} thr=${speechThreshold().toFixed(4)}`);
    const c = HF.capture = {
      samples: [], heard: 0, lastVoice: 0, sr: null, srPrev: '', srText: '', srInterim: '', done: false,
      feed(x, rms) {
        if (useSarvam) this.samples.push(new Float32Array(x));
        const now = Date.now();
        if (rms > speechThreshold()) { this.heard += (x.length / HF.ctx.sampleRate) * 1000; this.lastVoice = now; }
        const spoke = this.heard >= T.minSpeech;
        if (!spoke && now - started > noSpeechMs) return endCapture('silence');
        if (spoke && now - this.lastVoice > T.endSilence) return endCapture('pause');
        if (now - started > T.maxTurn) return endCapture('pause');
      },
    };
    const srAll = () => (c.srPrev + ' ' + c.srText + ' ' + c.srInterim).replace(/\s+/g, ' ').trim();
    const startSR = () => {
      const r = c.sr = new SR(); r.lang = 'en-IN'; r.continuous = true; r.interimResults = true;
      r.onresult = e => {
        let fin = '', int = '';
        for (const x of e.results) (x.isFinal ? (fin += x[0].transcript + ' ') : (int += x[0].transcript));
        c.srText = fin; c.srInterim = int; c.lastVoice = Date.now();
        $('typeIn').value = srAll();
      };
      r.onerror = e => {
        dbg('speech recognition error: ' + e.error);
        if (e.error === 'not-allowed' || e.error === 'service-not-allowed') { c.blocked = true; toast('Browser speech recognition is blocked. Allow the mic, or add a Sarvam key.'); }
      };
      // Chrome may stop recognising on its own. Until the pause detector ends the turn, start it again and
      // keep what was already heard; if it is blocked or nothing was said, go back to sleep.
      r.onend = () => {
        if (c.done) return;
        if (c.blocked || !srAll()) return endCapture(srAll() ? 'ok' : 'silence');
        c.srPrev = srAll(); c.srText = c.srInterim = '';
        try { startSR(); } catch (e) { endCapture('ok'); }
      };
      r.start();
    };
    if (!useSarvam) { try { startSR(); } catch (e) {} }
  }
  async function endCapture(why) {
    const c = HF.capture; if (!c || c.done) return; c.done = true; HF.capture = null;
    dbg(`capture end: ${why} heard=${Math.round(c.heard)}ms samples=${c.samples.length}`);
    if (c.sr) { try { c.sr.stop(); } catch (e) {} await new Promise(r => setTimeout(r, 400)); }
    if (!why || !HF.on) return;
    const wasFollowUp = HF.followUp; HF.followUp = false;
    if (why === 'silence') { if (!wasFollowUp) await chime('sleep'); goWake(!wasFollowUp, wasFollowUp); return; }
    chime('done'); // "got it" before the transcription round-trip
    setState('thinking');
    let text = '', who = 'Doctor (hands-free)', detected = null;
    try {
      if (c.sr) { text = (c.srPrev + ' ' + c.srText + ' ' + c.srInterim).trim(); $('typeIn').value = ''; }
      else {
        const wav = pcmToWav16k(c.samples, HF.ctx.sampleRate);
        const fd = new FormData(); fd.append('audio', wav, 'turn.wav'); fd.append('language', lang());
        const r = await api('/api/voice/stt', { method: 'POST', body: fd });
        if (r.status === 'ok') { text = r.transcript || ''; detected = r.detected_language; who = `Doctor (hands-free · Sarvam ${r.model})`; }
        else say('bad', 'Voice engine', 'Sarvam STT: ' + (r.message || r.status));
      }
    } catch (e) { say('bad', 'Voice engine', 'Could not transcribe: ' + e.message); }
    await handleText(text.replace(DONE_TAIL, ''), who, detected); // a habitual "…, done." is not clinical text
  }

  // ------------------------------------------------------------------ act on what was said
  const BED_RE = /^\s*(?:bed(?:\s+number)?\s*)?([cp])\s*[-–.]?\s*(\d{1,2})\b[\s,.:;-]*/i;
  async function handleText(text, who, detected) {
    text = (text || '').trim();
    dbg('heard: ' + JSON.stringify(text));
    if (!text) { await chime('error'); goWake(); return; }
    if (/^(stop|turn off|switch off) (listening|hands[- ]?free)\W*$/i.test(text)) { stop(); toast('Hands-free off'); return; }
    if (isStopWords(text)) { stopSpeech(); toast('Stopped'); goWake(false); return; } // "stop", "ruko", "ఆపు"…
    // "Bed C 14, pulse 104…" switches bed first, so a doctor can walk the ward without touching the phone
    const m = text.match(BED_RE);
    if (m) {
      const id = (m[1] + '-' + m[2]).toUpperCase();
      if (S.beds.some(b => b.bed_id === id)) {
        if (id !== S.sel) await selectBed(id);
        // "Bed P-22" on its own is sent whole: WardGuard answers with the patient's history (a briefing)
        const rest = text.slice(m[0].length).trim();
        if (rest) text = rest;
      }
    }
    setState('thinking');
    const my = HF.turnSeq = (HF.turnSeq || 0) + 1;
    const r = await sendTurn(text, who, detected);
    await (S.speech || Promise.resolve());
    refresh();
    if (my !== HF.turnSeq) return; // "Hey Wardy" cut this reply off: the new turn is already listening
    // WardGuard asked something ("I still need the pulse", "Say confirm to save"): listen for the answer
    // straight away, no "Hey Wardy" needed. Nothing said for 7 s: back to waiting for "Hey Wardy".
    if (r && ['need_more', 'awaiting_confirm', 'rejected'].includes(r.status)) return followUp(my);
    goWake(true, false);
  }
  async function followUp(my) {
    if (!HF.on) return;
    if (HF.model && HF.ctx) newRecognizer();
    await new Promise(res => setTimeout(res, 350)); // let the speaker's tail die away before the mic counts
    if (my !== HF.turnSeq || !HF.on) return;
    setState('capture', 'Listening for your answer… just speak (no "Hey Wardy" needed).');
    dbg('follow-up: listening without the wake word');
    await chime('wake');
    HF.followUp = true;
    listenForTurn(T.followUp);
  }
  // sendTurn() starts the talkback; show "speaking" while it plays
  const origSendTurn = window.sendTurn;
  window.sendTurn = async function (...a) {
    const r = await origSendTurn(...a);
    if (HF.on && HF.state === 'thinking') {
      if (HF.model && HF.ctx) newRecognizer(); // fresh wake listener for barge-in while we speak
      HF.sleepUntil = Date.now() + 400;        // skip the first moment of our own voice
      setState('speaking');
    }
    return r;
  };

  // ------------------------------------------------------------------ 16 kHz mono WAV for Sarvam
  function pcmToWav16k(chunks, rate) {
    let n = 0; chunks.forEach(c => (n += c.length));
    const all = new Float32Array(n); let o = 0; chunks.forEach(c => { all.set(c, o); o += c.length; });
    const ratio = rate / 16000, len = Math.floor(n / ratio), pcm = new Float32Array(len);
    for (let i = 0; i < len; i++) { // box-filter downsample: average the source samples in each slot
      const a = Math.floor(i * ratio), b = Math.min(n, Math.floor((i + 1) * ratio)); let s = 0;
      for (let j = a; j < b; j++) s += all[j]; pcm[i] = b > a ? s / (b - a) : 0;
    }
    const out = new DataView(new ArrayBuffer(44 + len * 2));
    const w = (p, s) => [...s].forEach((ch, i) => out.setUint8(p + i, ch.charCodeAt(0)));
    w(0, 'RIFF'); out.setUint32(4, 36 + len * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
    out.setUint32(24, 16000, true); out.setUint32(28, 32000, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
    w(36, 'data'); out.setUint32(40, len * 2, true);
    for (let i = 0; i < len; i++) { const s = Math.max(-1, Math.min(1, pcm[i])); out.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
    return new Blob([out], { type: 'audio/wav' });
  }

  HF.start = start; HF.stop = stop; HF.handleText = handleText; HF.loadModel = loadModel;
  refreshAvailability();
})();
