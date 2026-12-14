# Voĉa sablujo (GitHub Pages)

Statika paĝo en Esperanto: specimenoj de ĉiuj voĉoj + generatoro en la retumilo.

- `index.html` / `app.js` — kartoj el `voices.json`, sintezo per onnxruntime-web (WASM).
  Modeloj (~61 MB) fluas de Hugging Face `rhasspy/piper-voices` (CORS malferma)
  kaj kaŝiĝas en la Cache API; nenio iras al servilo.
- `g2p.js` — Esperanta grafemo→fonemo (fonema ortografio + antaŭlasta akcento),
  kontrolita kontraŭ `eovoice phonemes` (libespeak-ng). Ankaŭ uzebla en Node.
- `voices/*.onnx.json` — Esperantaj agordoj (el `tools/make_eo_config.py`).
- `samples/*.mp3` — specimenoj generitaj per `eovoice synth -trim`, sama teksto ĉie.

Publikigo: `.github/workflows/pages.yml` (Actions → Pages). Unufoje necesas en
GitHub: Settings → Pages → Source: **GitHub Actions**. Adreso poste:
https://lapingvino.github.io/esperanto-voice/

Loke provi: `python3 -m http.server -d site 8000` (Cache API bezonas https/localhost).
