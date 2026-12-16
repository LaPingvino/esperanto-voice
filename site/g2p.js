// Esperanto grapheme-to-phoneme for Piper voices (espeak-eo compatible subset).
// Esperanto spelling is phonemic and stress is penultimate, so this is a
// deterministic letter mapping + stress mark, no espeak-ng needed in browser.
// Verified against `eovoice phonemes` (libespeak-ng bridge) on test sentences.
const EO_G2P = (() => {
  const SIMPLE = {a:'a',b:'b',c:'ts',ĉ:'tʃ',d:'d',e:'e',f:'f',g:'ɡ',ĝ:'dʒ',h:'h',ĥ:'x',i:'i',j:'j',ĵ:'ʒ',k:'k',l:'l',m:'m',n:'n',o:'o',p:'p',r:'r',s:'s',ŝ:'ʃ',t:'t',u:'u',ŭ:'w',v:'v',z:'z',
    q:'k',w:'v',x:'ks',y:'i'};
  const VOWELS = new Set(['a','e','i','o','u']);
  // h-system / x-system digraphs, longest first
  const X_DIGRAPHS = [['cx','ĉ'],['gx','ĝ'],['hx','ĥ'],['jx','ĵ'],['sx','ŝ'],['ux','ŭ']];
  const H_DIGRAPHS = [['ch','ĉ'],['gh','ĝ'],['hh','ĥ'],['jh','ĵ'],['sh','ŝ']];

  function normalize(text) {
    let t = text.toLowerCase().replace(/[’‘`]/g, "'");
    for (const [d, r] of X_DIGRAPHS) t = t.split(d).join(r);
    // The h-system is ambiguous (flughaveno, dishaki, ŝashorloĝo), so only
    // apply it to text that has no supersigned letters at all.
    if (!/[ĉĝĥĵŝŭ]/.test(t)) for (const [d, r] of H_DIGRAPHS) t = t.split(d).join(r);
    return t;
  }

  // One word -> array of phoneme strings, with ˈ before stressed syllable onset vowel.
  function wordPhonemes(word) {
    const letters = [...word];
    const out = [];       // {ph, vowel:boolean}
    for (let i = 0; i < letters.length; i++) {
      const ch = letters[i], next = letters[i + 1];
      if (VOWELS.has(ch) && (next === 'j' || next === 'ŭ')) {
        // diphthongs aj ej oj uj aŭ eŭ (espeak: aɪ eɪ oɪ uɪ aʊ eʊ)
        const glide = next === 'j' ? 'ɪ' : 'ʊ';
        out.push({ph: ch, vowel: true}, {ph: glide, vowel: false});
        i++; continue;
      }
      const ph = SIMPLE[ch];
      if (ph) for (const p of [...ph]) out.push({ph: p, vowel: VOWELS.has(ch)});
    }
    // stress: penultimate vowel (diphthong counts once, marked on its vowel)
    const vidx = out.map((o, i) => o.vowel ? i : -1).filter(i => i >= 0);
    const UNSTRESSED = new Set(['la','mi','vi','li','ŝi','ĝi','ni','ili','oni','en','al','de','kaj','aŭ','sed','ke','ne','ĉu','por','kun','sen','pri','sur','sub','el','da','je','po','tra','pro','per','dum','ĝis','ĉe','inter','antaŭ','post']);
    if (vidx.length && !UNSTRESSED.has(word)) {
      const stressed = vidx.length >= 2 ? vidx[vidx.length - 2] : vidx[0];
      out.splice(stressed, 0, {ph: 'ˈ'});
    }
    return out.map(o => o.ph);
  }

  // Text -> phoneme array incl. spaces and punctuation . , ! ? : ;
  function phonemize(text) {
    const t = normalize(text);
    const out = [];
    let word = '';
    const flush = () => { if (word) { out.push(...wordPhonemes(word)); word = ''; } };
    for (const ch of t) {
      if (/[a-zĉĝĥĵŝŭ]/.test(ch)) word += ch;
      else if (/\s/.test(ch)) { flush(); if (out.length && out[out.length-1] !== ' ') out.push(' '); }
      else if ('.,!?:;'.includes(ch)) { flush(); out.push(ch); }
      else if (ch === '-') { flush(); }
      // digits and other symbols: skipped (spell numbers out)
    }
    flush();
    while (out.length && out[out.length-1] === ' ') out.pop();
    if (out.length && !'.,!?:;'.includes(out[out.length-1])) out.push('.');
    return out;
  }

  // Piper encoding: ^ _ ph _ ph _ ... $  (PAD between every phoneme)
  function encode(phonemes, cfg) {
    const map = cfg.phoneme_id_map, pad = map['_'][0];
    const ids = [...map['^'], pad];
    const missing = [];
    for (const ph of phonemes) {
      let id = map[ph];
      if (!id && ph === 'ɡ') id = map['g'];
      if (!id) { // affricates tʃ dʒ ts: config may only carry the parts
        const parts = [...ph].map(c => map[c] || (c === 'ɡ' ? map['g'] : null));
        if (parts.every(Boolean)) { for (const p of parts) ids.push(...p, pad); continue; }
        missing.push(ph); continue;
      }
      ids.push(...id, pad);
    }
    ids.push(...map['$']);
    return {ids, missing};
  }
  return {phonemize, encode, normalize};
})();
if (typeof module !== 'undefined') module.exports = EO_G2P;
