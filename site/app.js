// Browser Piper synthesis: onnxruntime-web (WASM) + EO_G2P (g2p.js).
// Models (~61 MB each) stream from Hugging Face rhasspy/piper-voices (CORS-open)
// and are kept in the Cache API, so each voice downloads only once.
const $ = s => document.querySelector(s);
let voices = [], sessions = {}, ortReady = null;

async function loadORT() {
  if (!ortReady) ortReady = (async () => {
    const s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js';
    // Subresource Integrity: refuse a changed file from the CDN.
    s.integrity = 'sha384-RPL/K8tc0JVaNWsunkEmCzLeieefvFX2UCRLKLmLVChCI6P+CTKhzqF7VIeCc3Zp';
    s.crossOrigin = 'anonymous';
    document.head.appendChild(s);
    await new Promise((res, rej) => { s.onload = res; s.onerror = () => rej(new Error('onnxruntime-web ne ŝargiĝis')); });
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
  })().catch(e => { ortReady = null; throw e; });  // let the next click retry
  return ortReady;
}

async function fetchModel(url, onProgress) {
  const cache = await caches.open('eo-voices-v1').catch(() => null);
  if (cache) { const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error('HTTP ' + resp.status);
  const total = +resp.headers.get('content-length') || 0;
  const reader = resp.body.getReader(); const chunks = []; let got = 0;
  for (;;) { const {done, value} = await reader.read(); if (done) break;
    chunks.push(value); got += value.length;
    if (onProgress) onProgress(total ? got / total : 0, got); }
  const buf = new Uint8Array(got); let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  if (cache) cache.put(url, new Response(buf.slice())).catch(() => {});
  return buf;
}

async function getSession(voice, status) {
  if (sessions[voice.id]) return sessions[voice.id];
  await loadORT();
  status('Elŝutas la modelon (~61 MB, nur unufoje)…');
  const model = await fetchModel(voice.model, (f, got) =>
    status(`Elŝutas la modelon… ${Math.round(got/1048576)} MB${f ? ' ('+Math.round(f*100)+'%)' : ''}`));
  status('Ŝargas la modelon…');
  const cfg = await (await fetch(voice.config)).json();
  const session = await ort.InferenceSession.create(model, {executionProviders: ['wasm']});
  return sessions[voice.id] = {session, cfg};
}

function wavBlob(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0,'RIFF'); v.setUint32(4, 36 + samples.length*2, true); str(8,'WAVEfmt ');
  v.setUint32(16,16,true); v.setUint16(20,1,true); v.setUint16(22,1,true);
  v.setUint32(24,sampleRate,true); v.setUint32(28,sampleRate*2,true);
  v.setUint16(32,2,true); v.setUint16(34,16,true); str(36,'data');
  v.setUint32(40, samples.length*2, true);
  for (let i = 0; i < samples.length; i++)
    v.setInt16(44 + i*2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([buf], {type: 'audio/wav'});
}

async function synthesize(voice, text, speakerId, status) {
  const {session, cfg} = await getSession(voice, status);
  // Normalize once over the whole text: whether the h-system applies is
  // decided per text, not per sentence.
  const norm = EO_G2P.normalize(text);
  const sentences = norm.match(/[^.!?]+[.!?]*/g)?.map(s => s.trim()).filter(Boolean) || [norm];
  const inf = cfg.inference || {};
  const chunks = [];
  for (const sentence of sentences) {
    const phonemes = EO_G2P.phonemize(sentence);
    const {ids} = EO_G2P.encode(phonemes, cfg);
    const feeds = {
      input: new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
      input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(ids.length)]), [1]),
      scales: new ort.Tensor('float32', Float32Array.from(
        [inf.noise_scale ?? 0.667, inf.length_scale ?? 1.0, inf.noise_w ?? 0.8]), [3]),
    };
    if ((cfg.num_speakers || 1) > 1)
      feeds.sid = new ort.Tensor('int64', BigInt64Array.from([BigInt(speakerId || 0)]), [1]);
    status('Generas…');
    const out = await session.run(feeds);
    chunks.push(out[session.outputNames[0]].data);
    chunks.push(new Float32Array(Math.round((cfg.audio?.sample_rate || 22050) * 0.15)));
  }
  const total = chunks.reduce((a, c) => a + c.length, 0);
  const all = new Float32Array(total); let off = 0;
  for (const c of chunks) { all.set(c, off); off += c.length; }
  return wavBlob(all, cfg.audio?.sample_rate || 22050);
}

async function init() {
  voices = await (await fetch('voices.json')).json();
  const grid = $('#voices'), sel = $('#voice-select');
  for (const v of voices) {
    const card = document.createElement('article'); card.className = 'card';
    card.innerHTML = `<h3>${v.name}</h3><p class="meta">${v.meta}</p><p>${v.about}</p>
      <audio controls preload="none" src="${v.sample}"></audio>
      <p class="meta">Licenco: ${v.license} · <a href="${v.config}" download>agordo (.onnx.json)</a>
      · <a href="${v.model}">modelo (.onnx)</a></p>`;
    grid.appendChild(card);
    if (v.browser) { const o = document.createElement('option'); o.value = v.id; o.textContent = v.name; sel.appendChild(o); }
  }
  const updateSpeakers = () => {
    const v = voices.find(x => x.id === sel.value), wrap = $('#speaker-wrap'), sp = $('#speaker-select');
    sp.innerHTML = '';
    (v.speakers || []).forEach((name, i) => { const o = document.createElement('option'); o.value = i; o.textContent = name; sp.appendChild(o); });
    wrap.hidden = !(v.speakers && v.speakers.length);
  };
  sel.onchange = updateSpeakers; updateSpeakers();

  $('#generate').onclick = async () => {
    const btn = $('#generate'), status = $('#status'), audio = $('#result'), dl = $('#download');
    const voice = voices.find(x => x.id === sel.value);
    const text = $('#text').value.trim(); if (!text) return;
    btn.disabled = true;
    try {
      const blob = await synthesize(voice, text, +($('#speaker-select').value || 0),
        m => status.textContent = m);
      const url = URL.createObjectURL(blob);
      audio.src = url; audio.hidden = false; dl.href = url; dl.hidden = false;
      status.textContent = 'Preta!';
      audio.play().catch(() => {});
    } catch (e) {
      status.textContent = 'Eraro: ' + e.message + ' (ĉu via retumilo subtenas WebAssembly?)';
    } finally { btn.disabled = false; }
  };
}
init();
