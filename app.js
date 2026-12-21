// Webcam recognition app: objects (YOLOv8, Open Images ~600 types), faces
// (face-api), greetings, subtitles and a watch mode with phone/email alerts.
// Everything runs in the browser; nothing but alerts ever leaves the device.
{
  const $ = (id) => document.getElementById(id);
  const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
  const tracker = new Tracker();
  const faceTracker = new Tracker({ confirmHits: 2, maxMissedMs: 1500, moveSpeed: 9 });
  let stream = null, running = false, paused = false;
  let lastFrame = performance.now(), fps = 0, tracks = [], faces = [];

  const PEOPLE_LABELS = new Set(['Person', 'Man', 'Woman', 'Boy', 'Girl']);
  // Things people wear are left out, otherwise a person is often labelled by their clothes.
  const HIDDEN_RE = /^(human .*|clothing|shirt|jacket|trousers|jean|sweater|dress|shoe|sock|necklace|earring|wristlet|bracelet|belt|cap|hat|glove|necktie|polo shirt|t-shirt|blouse|coat|skirt|vest|kimono|coverall|jumpsuit|bandanna|neckerchief|halter top|blazer|jersey|sweatshirt|apron|scarf|tights|legging|bathrobe|raincoat|parka|pajamas|underwear|brassiere|swimsuit|short pants|overalls|tux|suit|uniform|jewelry|lab coat|cardigan|hood|headscarf|turban|veil|bow-tie|shawl|poncho|cape|sandal|boot|slipper|sneaker|high heels|watch|smartwatch|ring|badge|wristband|armband|bead|pendant|brooch|cufflink|button|zipper|pocket|collar|sleeve)$/i;
  const HIDDEN = (name) => HIDDEN_RE.test(name);
  // Each model: its class list, and how its scores relate to the slider.
  const MODELS = {
    'yoloe-11s-home': { title: 'YOLOE-11S open vocabulary (home list)', names: 'models/yoloe-home-names.json', scale: 1, mb: 41 },
    'yolov8s-oiv7': { title: 'YOLOv8S Open Images V7', names: 'models/oiv7-names.json', scale: 1, mb: 46 },
    'yolov8n-oiv7': { title: 'YOLOv8N Open Images V7', names: 'models/oiv7-names.json', scale: 1, mb: 14 },
  };
  // "can/tin can" -> "Can"; LVIS lists synonyms after a slash. Person types share one name.
  const tidy = (n) => { const t = n.split('/')[0].trim(); const c = t.charAt(0).toUpperCase() + t.slice(1); return /^(Man|Woman|Boy|Girl|Person)$/.test(c) ? 'Person' : c; };
  const palette = ['#d6127e', '#1f9bd1', '#f2a900', '#2bb673', '#8e5cf7', '#ff6b35', '#00b3a4', '#e84a5f'];
  const colours = {};
  const colourFor = (label) => colours[label] ??= palette[Object.keys(colours).length % palette.length];
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const secs = (ms) => { const s = Math.round(ms / 1000); return s < 60 ? s + 's' : Math.floor(s / 60) + 'm ' + (s % 60) + 's'; };
  const setStatus = (t) => { $('status').textContent = t; };
  const store = {
    get(k, d) { try { return JSON.parse(localStorage.getItem('wr.' + k)) ?? d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem('wr.' + k, JSON.stringify(v)); } catch { /* storage full or blocked */ } },
  };

  // ---------- Settings that persist between visits ----------
  const settings = store.get('settings', {});
  const saveSettings = () => store.set('settings', settings);
  for (const id of ['model', 'minScore', 'trails', 'faces', 'speak', 'subtitles', 'who', 'topic', 'email', 'phoneOn', 'lipread']) {
    const el = $(id);
    if (settings[id] !== undefined) el.type === 'checkbox' ? (el.checked = settings[id]) : (el.value = settings[id]);
    el.addEventListener('change', () => { settings[id] = el.type === 'checkbox' ? el.checked : el.value; saveSettings(); });
  }
  if (!$('topic').value) {
    const rnd = crypto.getRandomValues(new Uint32Array(2));
    $('topic').value = 'home-watch-' + rnd[0].toString(36) + rnd[1].toString(36);
    settings.topic = $('topic').value; saveSettings();
  }
  $('minScoreV').textContent = $('minScore').value + '%';

  // ---------- Object detector: YOLOv8 trained on Open Images V7 (601 classes) ----------
  if (window.ort) ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
  const SIZE = 640;
  const sessions = {};
  let session = null, names = null, modelCfg = null, allowed = null;
  const nameLists = {};
  const prep = document.createElement('canvas');
  prep.width = prep.height = SIZE;
  const pctx = prep.getContext('2d', { willReadFrequently: true });

  async function fetchWithProgress(url, label) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    const total = +res.headers.get('Content-Length') || 0;
    const reader = res.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      setStatus(`Loading ${label}… ${(got / 1e6).toFixed(1)}${total ? ' of ' + (total / 1e6).toFixed(0) : ''} MB`);
    }
    const buf = new Uint8Array(got);
    let o = 0;
    for (const p of parts) { buf.set(p, o); o += p.length; }
    return buf;
  }

  async function loadModel() {
    const want = $('model').value;
    modelCfg = MODELS[want] || MODELS['yoloe-11s-home'];
    nameLists[modelCfg.names] ??= (await (await fetch(modelCfg.names)).json()).map(tidy);
    if (!sessions[want]) {
      const bytes = await fetchWithProgress(`models/${want}.onnx`, 'object model');
      setStatus('Preparing object model…');
      const tryEPs = 'gpu' in navigator ? [['webgpu'], ['wasm']] : [['wasm']];
      for (const eps of tryEPs) {
        try { sessions[want] = await ort.InferenceSession.create(bytes, { executionProviders: eps, graphOptimizationLevel: 'all' }); sessions[want].ep = eps[0]; break; }
        catch (e) { console.warn('ORT backend failed', eps, e); }
      }
      if (!sessions[want]) throw new Error('could not start the object model on this device');
    }
    session = sessions[want];
    names = nameLists[modelCfg.names];
    allowed = names.map((n) => !HIDDEN(n));
    $('modelInfo').textContent = `Object model: ${modelCfg.title} · ${names.length.toLocaleString()} object types · running on ${session.ep === 'webgpu' ? 'GPU' : 'CPU'}`;
  }

  async function detectObjects(minScore) {
    minScore *= modelCfg.scale;
    const W = video.videoWidth, H = video.videoHeight;
    const scale = Math.min(SIZE / W, SIZE / H);
    const dw = Math.round(W * scale), dh = Math.round(H * scale);
    const px = (SIZE - dw) / 2, py = (SIZE - dh) / 2;
    pctx.fillStyle = '#727272';
    pctx.fillRect(0, 0, SIZE, SIZE);
    pctx.drawImage(video, px, py, dw, dh);
    const img = pctx.getImageData(0, 0, SIZE, SIZE).data;
    const n = SIZE * SIZE, input = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      input[i] = img[i * 4] / 255;
      input[i + n] = img[i * 4 + 1] / 255;
      input[i + 2 * n] = img[i * 4 + 2] / 255;
    }
    const out = await session.run({ images: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) });
    // Rows: 4 box values, then one score per class (then mask data we ignore).
    const t = out.output0, data = t.data, A = t.dims[2], C = names.length;
    const cands = [];
    for (let a = 0; a < A; a++) {
      let best = 0, cls = -1;
      for (let c = 0; c < C; c++) {
        if (!allowed[c]) continue;
        const v = data[(4 + c) * A + a];
        if (v > best) { best = v; cls = c; }
      }
      if (best < minScore) continue;
      const cx = data[a], cy = data[A + a], w = data[2 * A + a], h = data[3 * A + a];
      const x = (cx - w / 2 - px) / scale, y = (cy - h / 2 - py) / scale;
      cands.push({ label: names[cls], score: best, bbox: [Math.max(0, x), Math.max(0, y), Math.min(w / scale, W), Math.min(h / scale, H)] });
    }
    // Non-max suppression: one box per object. Same class overlapping > 45% is a
    // duplicate; different classes overlapping > 75% (e.g. Bottle and Drink) too.
    cands.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const c of cands) {
      if (keep.some((k) => { const o = Tracker.iou(k.bbox, c.bbox); return k.label === c.label ? o > 0.45 : o > 0.75; })) continue;
      keep.push(c);
      if (keep.length >= 40) break;
    }
    return keep;
  }

  // ---------- Faces ----------
  const FACE_MODELS = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model/';
  let faceReady = false;
  let people = store.get('people', []);
  const savePeople = () => store.set('people', people);
  const greeted = new Set();
  let asking = null;

  async function loadFaces() {
    if (faceReady) return;
    setStatus('Loading face models…');
    await Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(FACE_MODELS),
      faceapi.nets.faceLandmark68TinyNet.loadFromUri(FACE_MODELS),
      faceapi.nets.faceRecognitionNet.loadFromUri(FACE_MODELS),
    ]);
    faceReady = true;
  }

  const dist = (a, b) => { let s = 0; for (let i = 0; i < 128; i++) { const d = a[i] - b[i]; s += d * d; } return Math.sqrt(s); };
  function identify(desc) {
    let best = null, bestD = 1;
    for (const p of people) for (const d of p.descriptors) {
      const x = dist(desc, d);
      if (x < bestD) { bestD = x; best = p; }
    }
    return { person: bestD < 0.5 ? best : null, d: bestD, nearest: best };
  }

  function faceThumb(bbox) {
    const [x, y, w, h] = bbox, pad = 0.25;
    const c = document.createElement('canvas');
    c.width = c.height = 96;
    const sx = Math.max(0, x - w * pad), sy = Math.max(0, y - h * pad);
    c.getContext('2d').drawImage(video, sx, sy, w * (1 + 2 * pad), h * (1 + 2 * pad), 0, 0, 96, 96);
    return c.toDataURL('image/jpeg', 0.75);
  }

  async function detectFaces(now) {
    const res = await faceapi
      .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.5 }))
      .withFaceLandmarks(true)
      .withFaceDescriptors();
    const dets = res.map((r) => {
      const b = r.detection.box, p = r.landmarks.positions;
      // Mouth opening: inner lips (62 top, 66 bottom) relative to face height.
      const open = Math.hypot(p[62].x - p[66].x, p[62].y - p[66].y) / Math.max(b.height, 1);
      return { label: 'face', score: r.detection.score, bbox: [b.x, b.y, b.width, b.height], desc: r.descriptor, open };
    });
    const r = faceTracker.update(dets, now);
    for (const d of dets) {
      const t = faceTracker.tracks.find((x) => x.id === d.trackId);
      if (!t) continue;
      t.samples ??= []; t.mouth ??= []; t.votes2 ??= {};
      t.samples.push(Array.from(d.desc)); if (t.samples.length > 10) t.samples.shift();
      t.mouth.push(d.open); if (t.mouth.length > 8) t.mouth.shift();
      const m = t.mouth.reduce((a, b) => a + b, 0) / t.mouth.length;
      const sd = Math.sqrt(t.mouth.reduce((a, b) => a + (b - m) ** 2, 0) / t.mouth.length);
      t.talking = t.mouth.length >= 4 && sd > 0.012;
      const id = identify(d.desc);
      if (id.person) {
        t.votes2[id.person.id] = (t.votes2[id.person.id] || 0) + 1;
        const top = Object.keys(t.votes2).reduce((a, b) => (t.votes2[a] >= t.votes2[b] ? a : b));
        if (t.votes2[top] >= 2 && t.personId !== top) { t.personId = top; onKnown(t); }
        // Keep learning: add a view that is close but not identical.
        const p = people.find((x) => x.id === t.personId);
        if (p && id.person === p && id.d > 0.3 && p.descriptors.length < 20 && now - (t.learnedAt || 0) > 5000) {
          p.descriptors.push(Array.from(d.desc)); t.learnedAt = now; savePeople();
        }
      }
      const stranger = !t.personId && t.samples.length >= 4 && now - t.firstSeen > 1500 && d.bbox[2] >= 60;
      if (stranger && $('watchOn').checked) {
        if (!t.alarmed) { t.alarmed = true; raiseAlarm(d.bbox); }
      } else if (stranger && !t.dismissed && !asking) askName(t, d.bbox);
    }
    r.left.forEach((t) => { const p = people.find((x) => x.id === t.personId); if (p) log(`${esc(p.name)} left`); });
    faces = r.tracks;
    // The alarm stays up while an unknown face is in view, and a few seconds after.
    if (faces.some((f) => f.alarmed && !f.personId && f.visible)) alarmUntil = now + 4000;
    $('alarm').hidden = !($('watchOn').checked && now < alarmUntil);
    return r;
  }

  function askName(t, bbox) {
    asking = t;
    $('askFace').src = t.thumb = faceThumb(bbox);
    $('askName').value = '';
    $('ask').hidden = false;
    $('askName').focus({ preventScroll: true });
    log('<b>New face</b>, asking for a name');
  }
  $('askForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const name = $('askName').value.trim();
    if (!name || !asking) return;
    const t = asking;
    const p = { id: Date.now().toString(36), name, descriptors: t.samples.slice(), thumb: t.thumb, created: Date.now(), lastSeen: Date.now() };
    people.push(p); savePeople();
    t.personId = p.id;
    greeted.add(p.id);
    $('ask').hidden = true; asking = null;
    greet(`Nice to meet you, ${name}!`);
    log(`Met <b>${esc(name)}</b>`);
    renderPeople();
  });
  $('askSkip').addEventListener('click', () => { if (asking) asking.dismissed = true; asking = null; $('ask').hidden = true; });

  let alarmUntil = 0;
  function raiseAlarm(bbox) {
    alarmUntil = performance.now() + 4000;
    $('alarm').hidden = false;
    log('<b style="color:#e0122b">Unknown person detected</b>');
    maybeAlert('unknown', 'Unknown person detected');
  }

  function onKnown(t) {
    const p = people.find((x) => x.id === t.personId);
    if (!p) return;
    if (asking === t) { asking = null; $('ask').hidden = true; }
    p.lastSeen = Date.now(); savePeople(); renderPeople();
    if (greeted.has(p.id)) return;
    greeted.add(p.id);
    const h = new Date().getHours();
    const part = h < 12 ? 'Good morning' : h < 18 ? 'Good afternoon' : 'Good evening';
    greet(`${part}, ${p.name}!`);
    log(`Greeted <b>${esc(p.name)}</b>`);
    if (t.alarmed) log(`${esc(p.name)} recognised, alarm cleared`);
    t.alarmed = false;
  }

  let helloTimer = 0;
  function greet(text) {
    $('hello').textContent = text;
    $('hello').hidden = false;
    clearTimeout(helloTimer);
    helloTimer = setTimeout(() => { $('hello').hidden = true; }, 4000);
    if ($('speak').checked && 'speechSynthesis' in window) {
      const u = new SpeechSynthesisUtterance(text);
      speechSynthesis.cancel(); speechSynthesis.speak(u);
    }
  }

  function renderPeople() {
    $('pcount').textContent = people.length;
    $('people').innerHTML = people.length
      ? people.map((p) => `<li data-id="${esc(p.id)}"><img src="${esc(p.thumb || '')}" alt="">
          <span><span class="name">${esc(p.name)}</span><br><span class="meta">Last seen ${new Date(p.lastSeen).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })}</span></span>
          <span><button data-act="rename">Rename</button> <button data-act="forget">Forget</button></span></li>`).join('')
      : '<li class="empty">Nobody yet. When a new face appears I\'ll ask for its name.</li>';
  }
  $('people').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    const id = b.closest('li').dataset.id, p = people.find((x) => x.id === id);
    if (!p) return;
    if (b.dataset.act === 'rename') {
      const n = prompt('New name', p.name);
      if (n && n.trim()) { p.name = n.trim(); savePeople(); renderPeople(); }
    } else if (confirm(`Forget ${p.name}? Their face data will be deleted from this device.`)) {
      people = people.filter((x) => x !== p); savePeople(); renderPeople();
      faceTracker.tracks.forEach((t) => { if (t.personId === id) { t.personId = null; t.votes2 = {}; t.dismissed = true; } });
    }
  });
  renderPeople();

  // ---------- Subtitles (microphone + the browser's speech recognition) ----------
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let rec = null, subsTimer = 0;
  function speakerName() {
    const talking = faces.filter((f) => f.visible && f.talking);
    if (talking.length !== 1) return '';
    const p = people.find((x) => x.id === talking[0].personId);
    return p ? p.name : 'Someone';
  }
  function showSub(text) {
    const who = speakerName();
    $('subs').innerHTML = (who ? `<b>${esc(who)}:</b> ` : '') + esc(text);
    $('subs').hidden = false;
    clearTimeout(subsTimer);
    subsTimer = setTimeout(() => { $('subs').hidden = true; }, 4000);
  }
  function startSubs() {
    if (!SR) { showSub('Subtitles need speech recognition, which this browser does not offer. Try Chrome on a computer or Safari on iPhone.'); $('subtitles').checked = false; return; }
    if (rec) return;
    rec = new SR();
    rec.continuous = true; rec.interimResults = true; rec.lang = navigator.language || 'en-US';
    rec.onresult = (e) => {
      const r = e.results[e.results.length - 1];
      showSub(r[0].transcript.trim());
      if (r.isFinal && r[0].transcript.trim()) log(`${speakerName() ? '<b>' + esc(speakerName()) + '</b>: ' : 'Heard: '}${esc(r[0].transcript.trim())}`);
    };
    rec.onerror = (e) => { if (e.error === 'not-allowed') { $('subtitles').checked = false; showSub('Microphone permission was refused.'); } };
    rec.onend = () => { rec = null; if ($('subtitles').checked && running) setTimeout(startSubs, 300); };
    try { rec.start(); } catch { rec = null; }
  }
  $('subtitles').addEventListener('change', (e) => { if (e.target.checked) { if (running) startSubs(); } else { rec?.stop(); rec = null; $('subs').hidden = true; } });

  // ---------- Lip reading (experimental helper running on this Mac, see lipread/README.md) ----------
  let lipES = null;
  const lipState = (t) => { $('lipState').textContent = t; };
  function startLip() {
    if (lipES) return;
    lipState('connecting…');
    lipES = new EventSource('http://localhost:8787/events');
    lipES.addEventListener('state', (e) => {
      const st = JSON.parse(e.data);
      lipState(st.busy ? 'reading…' : st.speaking ? 'watching lips' : st.face ? 'ready' : 'no face');
    });
    lipES.addEventListener('text', (e) => {
      const { text } = JSON.parse(e.data);
      const who = speakerName();
      $('subs').innerHTML = `<i>Lip-read${who ? ', ' + esc(who) : ''}:</i> ${esc(text)}`;
      $('subs').hidden = false;
      clearTimeout(subsTimer);
      subsTimer = setTimeout(() => { $('subs').hidden = true; }, 6000);
      log(`Lip-read${who ? ' (' + esc(who) + ')' : ''}: ${esc(text)}`);
    });
    lipES.onerror = () => lipState('helper not running on this computer');
  }
  $('lipread').addEventListener('change', (e) => {
    if (e.target.checked) startLip();
    else { lipES?.close(); lipES = null; lipState(''); }
  });
  if ($('lipread').checked) startLip();

  // ---------- Watch mode: alerts through ntfy.sh (push to phone, optional email) ----------
  let lastAlert = 0, wakeLock = null;
  async function sendAlert(title, message, force) {
    const topic = $('topic').value.trim();
    if (!/^[\w-]{6,64}$/.test(topic)) { log('Alert not sent: the ntfy topic should be 6 to 64 letters, digits, - or _'); return; }
    if (!force && Date.now() - lastAlert < 120000) return;
    lastAlert = Date.now();
    const q = new URLSearchParams({ title, message, tags: 'rotating_light', priority: 'high', filename: 'snapshot.jpg' });
    const email = $('email').value.trim();
    if (email) q.set('email', email);
    let body = null;
    if (video.videoWidth) {
      const c = document.createElement('canvas');
      c.width = 640; c.height = Math.round(640 * video.videoHeight / video.videoWidth);
      c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
      body = await new Promise((ok) => c.toBlob(ok, 'image/jpeg', 0.7));
    }
    try {
      const res = await fetch(`https://ntfy.sh/${topic}?${q}`, { method: 'PUT', body });
      log(res.ok ? `Alert sent: ${esc(message)}` : `Alert failed (${res.status})`);
    } catch (e) { log('Alert failed: ' + esc(e.message)); }
  }
  function maybeAlert(kind, message) {
    if (!$('watchOn').checked || !$('phoneOn').checked) return;
    if (kind === 'person' && $('who').value !== 'any') return; // "unknown only" waits for the face check
    sendAlert('Surveillance alert', message);
  }
  async function setWatch(on) {
    $('watchState').textContent = on ? 'on' : '';
    $('watchState').className = on ? 'on' : 'meta';
    if (on) {
      if (!$('faces').checked) { $('faces').checked = true; if (stream) loadFaces().catch(() => {}); }
      greet('Surveillance mode activated');
      if (!people.length) log('No faces saved yet: untick Surveillance, let it learn your face, then turn it back on.');
      faceTracker.tracks.forEach((t) => { t.alarmed = false; });
    } else { $('alarm').hidden = true; alarmUntil = 0; }
    try {
      if (on && 'wakeLock' in navigator) wakeLock = await navigator.wakeLock.request('screen');
      else { await wakeLock?.release(); wakeLock = null; }
    } catch { /* not allowed right now */ }
    log(on ? 'Surveillance on' : 'Surveillance off');
  }
  $('watchOn').addEventListener('change', (e) => setWatch(e.target.checked));
  $('testAlert').addEventListener('click', () => sendAlert('Test alert', 'Watch mode can reach this phone.', true));
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && $('watchOn').checked) setWatch(true); });

  // ---------- Camera ----------
  async function listCameras() {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    const sel = $('camera'), cur = sel.value;
    sel.innerHTML = devs.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || 'Camera ' + (i + 1))}</option>`).join('');
    if (cur) sel.value = cur;
  }

  function setupZoom(track) {
    const caps = track.getCapabilities?.() || {};
    if (!caps.zoom) { $('zoomBox').hidden = true; return; }
    const z = $('zoom');
    z.min = caps.zoom.min; z.max = caps.zoom.max; z.step = caps.zoom.step || 0.1;
    z.value = caps.zoom.min;                           // widest view the camera offers
    track.applyConstraints({ advanced: [{ zoom: caps.zoom.min }] }).catch(() => {});
    z.oninput = () => track.applyConstraints({ advanced: [{ zoom: +z.value }] }).catch(() => {});
    $('zoomBox').hidden = false;
  }

  function isFrontCamera(track) {
    const s = track.getSettings();
    if (s.facingMode) return s.facingMode === 'user';
    return /facetime|front|integrated|built-in/i.test(track.label) && !/iphone|continuity|desk view/i.test(track.label);
  }

  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) { setStatus('This browser cannot reach a camera.'); return; }
    $('start').disabled = true;
    // Unlock speech on this tap so later greetings can talk (iOS needs a user gesture).
    if ('speechSynthesis' in window) speechSynthesis.speak(new SpeechSynthesisUtterance(''));
    try {
      stream?.getTracks().forEach((t) => t.stop());
      const id = $('camera').value;
      // Ask for a 4:3 picture: that is the camera's full sensor. 16:9 requests are
      // cropped from it, which looks zoomed in.
      const base = { width: { ideal: 1920 }, height: { ideal: 1440 }, aspectRatio: { ideal: 4 / 3 } };
      stream = await navigator.mediaDevices.getUserMedia({ video: id ? { ...base, deviceId: { exact: id } } : base, audio: false });
      video.srcObject = stream;
      await new Promise((ok) => (video.readyState >= 1 ? ok() : video.addEventListener('loadedmetadata', ok, { once: true })));
      await video.play();
      fitCanvas();
      await listCameras();
      const track = stream.getVideoTracks()[0];
      const set = track.getSettings();
      if (set.deviceId) $('camera').value = set.deviceId;
      camName = track.label || 'camera';
      const key = 'mirror:' + camName;
      $('mirror').checked = settings[key] ?? isFrontCamera(track);
      $('stage').classList.toggle('mirror', $('mirror').checked);
      setupZoom(track);
      track.onended = () => showWarn(`<b>${esc(camName)} stopped sending video.</b> It may have been unplugged or taken by another app. Pick it again in the camera list.`);
      setTimeout(checkPicture, 2500);
      await loadModel();
      if ($('faces').checked) await loadFaces();
      $('idle').hidden = true;
      $('hud').hidden = false;
      $('pause').disabled = false;
      $('restart').hidden = false;
      setStatus('Watching');
      if ($('subtitles').checked) startSubs();
      if (!running) { running = true; loop(); }
    } catch (e) {
      const why = {
        NotAllowedError: 'Camera permission was refused. Allow it in the address bar and press Start camera again.',
        NotReadableError: 'The camera is busy or blocked. Close other apps that use it (Zoom, Teams, the Camera app, other tabs) and try again.',
        NotFoundError: 'No camera was found. Check it is plugged in, then press Start camera again.',
        OverconstrainedError: 'That camera could not start. Pick another one in the camera list.',
      }[e.name] || 'Could not start: ' + e.message;
      setStatus(why);
      showWarn(esc(why));
      $('start').disabled = false;
    }
  }

  let camName = '';
  function fitCanvas() {
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h || (canvas.width === w && canvas.height === h)) return;
    canvas.width = w; canvas.height = h;
    $('stage').style.aspectRatio = `${w}/${h}`;
  }
  video.addEventListener('resize', fitCanvas);
  const showWarn = (html) => { $('warn').innerHTML = html; $('warn').hidden = false; };

  // Looks at the actual pixels: a camera can "work" but send only black or white frames.
  function checkPicture() {
    $('warn').hidden = true;
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h) { showWarn(`<b>${esc(camName)} is connected but sends no video.</b> Close other apps that use the camera, press Restart camera, or pick another camera.`); return; }
    const c = document.createElement('canvas');
    c.width = 64; c.height = 48;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(video, 0, 0, 64, 48);
    const px = g.getImageData(0, 0, 64, 48).data;
    let sum = 0, sq = 0;
    for (let i = 0; i < px.length; i += 4) { const v = (px[i] + px[i + 1] + px[i + 2]) / 3; sum += v; sq += v * v; }
    const n = px.length / 4, mean = sum / n, sd = Math.sqrt(Math.max(sq / n - mean * mean, 0));
    const others = $('camera').options.length > 1 ? '<li>Pick another camera in the list.</li>' : '';
    if (mean > 243 && sd < 8) showWarn(`<b>${esc(camName)} is sending an all-white picture.</b><ul>${others}<li>Turn it away from bright light, or press Restart camera.</li></ul>`);
    else if (mean < 12) showWarn(`<b>${esc(camName)} is sending a black picture.</b><ul>${others}<li>Open the privacy shutter or remove the lens cover.</li><li>Close other apps using the camera, then press Restart camera.</li></ul>`);
    else if (sd < 4) showWarn(`<b>${esc(camName)} is sending a flat, single-colour picture.</b> This is usually a covered lens or a virtual camera.`);
  }

  const log = (html) => {
    const ul = $('log');
    ul.querySelector('.empty')?.remove();
    const li = document.createElement('li');
    li.innerHTML = `<time>${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</time>${html}`;
    ul.prepend(li);
    while (ul.children.length > 100) ul.lastChild.remove();
  };

  // ---------- Main loop: draw every frame, run each detector when it is free ----------
  let busy = false, faceBusy = false, lastFaceRun = 0;
  function loop() {
    if (!running) return;
    if (!paused && video.readyState >= 2) {
      fitCanvas();
      const now = performance.now();
      if (session && !busy) { busy = true; runObjects().catch((e) => console.error(e)).finally(() => { busy = false; }); }
      if (faceReady && $('faces').checked && !faceBusy && now - lastFaceRun > 200) {
        faceBusy = true; lastFaceRun = now;
        detectFaces(now).catch((e) => console.error(e)).finally(() => { faceBusy = false; });
      }
      draw();
    }
    requestAnimationFrame(loop);
  }

  async function runObjects() {
    const dets = await detectObjects($('minScore').value / 100);
    const now = performance.now();
    const r = tracker.update(dets, now);
    tracks = r.tracks;
    r.appeared.forEach((t) => {
      log(`<b>#${t.id} ${esc(t.label)}</b> appeared`);
      if (PEOPLE_LABELS.has(t.label)) maybeAlert('person', 'A person came into view');
    });
    r.left.forEach((t) => log(`#${t.id} ${esc(t.label)} left after ${secs(t.lastSeen - t.firstSeen)}`));
    fps = fps * 0.9 + (1000 / Math.max(now - lastFrame, 1)) * 0.1;
    lastFrame = now;
    renderList(now);
  }

  function nameInside(b) {
    for (const f of faces) {
      if (!f.personId || !f.visible) continue;
      const cx = f.bbox[0] + f.bbox[2] / 2, cy = f.bbox[1] + f.bbox[3] / 2;
      if (cx > b[0] && cx < b[0] + b[2] && cy > b[1] && cy < b[1] + b[3]) return people.find((p) => p.id === f.personId)?.name;
    }
    return null;
  }

  function label(text, x, y, c, fs) {
    const tw = ctx.measureText(text).width + fs * 0.8, th = fs * 1.5;
    const ty = y > th ? y - th : y;
    ctx.fillStyle = c; ctx.fillRect(x, ty, tw, th);
    ctx.fillStyle = '#fff'; ctx.fillText(text, x + fs * 0.4, ty + fs * 1.1);
  }

  function draw() {
    const W = canvas.width, mirror = $('mirror').checked;
    const mx = (x) => (mirror ? W - x : x);
    ctx.clearRect(0, 0, W, canvas.height);
    const lw = Math.max(2, W / 400), fs = Math.max(14, Math.round(W / 50));
    ctx.font = `600 ${fs}px Overpass, system-ui, sans-serif`;
    for (const t of tracks) {
      const c = colourFor(t.label);
      const [x, y, w, h] = t.bbox;
      const left = mirror ? W - x - w : x;
      ctx.globalAlpha = t.visible ? 1 : 0.4;
      if ($('trails').checked && t.trail.length > 1) {
        ctx.strokeStyle = c; ctx.lineWidth = lw; ctx.beginPath();
        t.trail.forEach(([px, py], i) => (i ? ctx.lineTo(mx(px), py) : ctx.moveTo(mx(px), py)));
        ctx.stroke();
      }
      ctx.strokeStyle = c; ctx.lineWidth = t.moving ? lw * 2 : lw;
      ctx.setLineDash(t.moving ? [] : [lw * 4, lw * 3]);
      ctx.strokeRect(left, y, w, h);
      ctx.setLineDash([]);
      const who = PEOPLE_LABELS.has(t.label) ? nameInside(t.bbox) : null;
      label(`#${t.id} ${who || t.label} ${Math.round(Math.min(1, t.score / modelCfg.scale) * 100)}%${t.moving ? '  moving' : ''}`, left, y, c, fs);
    }
    ctx.globalAlpha = 1;
    if ($('faces').checked) for (const f of faces) {
      if (!f.visible) continue;
      const [x, y, w, h] = f.bbox;
      const left = mirror ? W - x - w : x;
      const p = people.find((q) => q.id === f.personId);
      const c = p ? '#2bb673' : '#f2a900';
      ctx.strokeStyle = c; ctx.lineWidth = lw * 1.5; ctx.strokeRect(left, y, w, h);
      label(`${p ? p.name : 'Unknown face'}${f.talking ? '  speaking' : ''}`, left, y + h + fs * 1.6, c, fs);
    }
    $('hud').textContent = `${tracks.length} object${tracks.length === 1 ? '' : 's'} · ${fps.toFixed(1)} fps · ${W}×${canvas.height}`;
  }

  function renderList(now) {
    $('count').textContent = tracks.length;
    $('objects').innerHTML = tracks.length
      ? tracks.slice().sort((a, b) => a.id - b.id).map((t) => `<li>
          <span class="dot" style="background:${colourFor(t.label)}"></span>
          <span><span class="name">#${t.id} ${esc((PEOPLE_LABELS.has(t.label) && nameInside(t.bbox)) || t.label)}</span><br><span class="meta">${Math.round(Math.min(1, t.score / modelCfg.scale) * 100)}% sure · in view ${secs(now - t.firstSeen)}</span></span>
          <span class="tag ${t.moving ? 'mv' : ''}">${t.moving ? 'Moving' : 'Still'}</span></li>`).join('')
      : '<li class="empty">Nothing recognised right now</li>';
  }

  $('start').addEventListener('click', startCamera);
  $('restart').addEventListener('click', () => { tracker.reset(); faceTracker.reset(); startCamera(); });
  $('camera').addEventListener('change', () => { if (stream) { tracker.reset(); faceTracker.reset(); startCamera(); } });
  $('model').addEventListener('change', async () => { if (stream) { await loadModel(); setStatus('Watching'); } });
  $('faces').addEventListener('change', async (e) => { if (e.target.checked && stream) { await loadFaces(); setStatus('Watching'); } });
  $('minScore').addEventListener('input', (e) => { $('minScoreV').textContent = e.target.value + '%'; });
  $('mirror').addEventListener('change', (e) => {
    $('stage').classList.toggle('mirror', e.target.checked);
    if (camName) { settings['mirror:' + camName] = e.target.checked; saveSettings(); }
  });
  $('pause').addEventListener('click', () => {
    paused = !paused;
    $('pause').textContent = paused ? 'Resume' : 'Pause';
    paused ? video.pause() : video.play();
    setStatus(paused ? 'Paused' : 'Watching');
  });

  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setStatus('Camera unavailable');
    $('idle').querySelector('p').textContent = 'This page can\'t use the camera from here. Open it from its https:// web link in Safari or Chrome, not from a file preview.';
    $('start').disabled = true;
  } else if (typeof ort === 'undefined' || typeof faceapi === 'undefined') {
    setStatus('Could not load the recognition libraries. Check your internet connection.');
  }
}
