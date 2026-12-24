# WaveOrbit — Local Audio & Video Transcription in the Browser

**Live:** https://waveorbit.runlocaltools.com/ · **Repo:** https://github.com/2chil/WaveOrbit · **Pro:** https://2chil.gumroad.com/l/waveorbit-pro

WaveOrbit turns audio and video files into timestamped text and subtitles (TXT, SRT, VTT) with OpenAI Whisper running **100% inside the browser**. No upload, no sign-up, no minute limits, no watermark.

## Features

- **Input:** MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4, MOV (and MKV where the browser decodes it), up to 500 MB. Video audio tracks are extracted automatically; everything is decoded to 16 kHz mono with the Web Audio API.
- **Engines:** Whisper Tiny (~45 MB on WebAssembly q8 / ~124 MB on WebGPU: fp32 encoder + q4 decoder) and Whisper Base (~81 MB / ~210 MB) free; Whisper Small (~253 MB / ~590 MB) unlocked with Pro. WebGPU is used when available with an automatic WebAssembly fallback.
- **One-time model download** from `onnx-community/whisper-*` on Hugging Face with a live progress bar, cached in the browser (Cache Storage `transformers-cache`) for instant, offline later runs.
- **99 languages** with automatic language detection (a single decoder step on the start-of-transcript token) and a **Translate to English** option.
- **Timestamped transcript preview** with editable segments.
- **Free export:** Copy to clipboard, download `.txt`, `.srt` (SubRip) or `.vtt` (WebVTT).
- **UI in 5 languages:** English, Korean, Japanese, Spanish, German (`navigator.language`, `?lang=ko`, header selector).
- **Privacy proof section** explaining how to verify zero uploads in the browser’s Network tab.
- **WaveOrbit Pro ($9 one-time, lifetime license — https://2chil.gumroad.com/l/waveorbit-pro):**
  - Batch queue for up to 20 audio/video files + one-click ZIP download (`waveorbit-batch.zip` with TXT, SRT, VTT, CSV, JSON, DOCX per file and `manifest.json`)
  - Whisper Small model unlocked
  - Structured exports: CSV, JSON with segment timestamps, and DOCX
  - Gumroad license activation modal (`api.gumroad.com/v2/licenses/verify`), stored in `localStorage.waveorbit_pro_license`, re-checked weekly, Deactivate button
- **Analytics:** GA4 (`G-TGQ2DCW80C`) with Consent Mode v2 (all signals denied by default), bottom cookie banner (`assets/consent.js`, `localStorage.waveorbit_consent`), footer **Cookie settings** link; events `transcribe_start`, `transcribe_complete`, `transcript_export`, `pro_cta_click`, `pro_activate`, `pro_deactivate`, `pro_gate_click`, `batch_start`, `batch_complete`, `zip_download`.
- **Pages:** `index.html`, 6 long-tail guides (`transcribe-audio-to-text.html`, `mp3-to-text.html`, `video-to-text.html`, `otter-ai-alternative.html`, `korean-audio-to-text.html`, `notta-alternative.html`), `faq.html` (FAQPage JSON-LD), `about.html`, `privacy.html` (with `#cookies`), `404.html`, `robots.txt`, `sitemap.xml` (10 URLs), `CNAME`, `THIRD_PARTY_LICENSES.md`.

## Tech stack

| Layer | Component | Licence |
| --- | --- | --- |
| Speech model | [OpenAI Whisper](https://github.com/openai/whisper) via [onnx-community/whisper-tiny · whisper-base · whisper-small](https://huggingface.co/onnx-community) (ONNX; q8 on WebAssembly, fp32 encoder + q4 decoder on WebGPU) | MIT (model cards: MIT / Apache-2.0) |
| Inference runtime | [@huggingface/transformers](https://github.com/huggingface/transformers.js) 3.8.1 (vendored `assets/vendor/transformers/`) | Apache-2.0 |
| WebGPU / WASM backend | [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) 1.22.0-dev.20250409-89f8206ba4 (`assets/vendor/ort/`) | MIT |
| Audio decoding | Web Audio API (browser built-in) | — |
| Payments / licensing | [Gumroad](https://gumroad.com) hosted checkout + license API | — |
| Analytics | Google Analytics 4 + Consent Mode v2 (denied by default) | — |

Everything else on the site is dependency-free HTML, CSS and JavaScript. There is no backend and no cookie of our own.

## Repository layout

```
index.html            main tool + landing sections
transcribe-audio-to-text.html  mp3-to-text.html  video-to-text.html
otter-ai-alternative.html  korean-audio-to-text.html   notta-alternative.html   long-tail guides
faq.html about.html privacy.html 404.html
CNAME                 waveorbit.runlocaltools.com
assets/app.js         UI, i18n (en/ko/ja/es/de), Whisper pipeline, exports, Pro license, batch queue
assets/consent.js     bottom cookie banner + footer "Cookie settings"
assets/style.css
assets/favicon.svg · assets/og-image.png
assets/vendor/transformers/   transformers.min.js (v3.8.1) + LICENSE
assets/vendor/ort/            ort-wasm-simd-threaded.jsep.mjs/.wasm
tests/e2e.py                  local end-to-end test (Playwright headless, WASM path)
tests/test_live.py            live test against https://waveorbit.runlocaltools.com/
tests/fixtures/               short real speech clips (TTS + JFK public-domain sample)
tests/make_fixtures.py        how the fixtures were produced (Google TTS + ffmpeg)
THIRD_PARTY_LICENSES.md
```

## Run locally

```bash
cd site
python3 -m http.server 8080
# open http://127.0.0.1:8080/
```

The first transcription downloads the model from huggingface.co (needs network); afterwards it is cached and works offline. Add `?device=wasm` or `?device=webgpu` to force an engine, and `?lang=ko` (en/ko/ja/es/de) to force the interface language.

## Tests

```bash
# local end-to-end (headless Chromium, forces WebAssembly path)
python3 tests/e2e.py
# live end-to-end against https://waveorbit.runlocaltools.com/
python3 tests/test_live.py
```

The E2E suite drives the real UI with real speech fixtures: actual transcription, language auto-detection, translate-to-English, TXT/SRT/VTT/CSV/JSON/DOCX downloads (contents verified), clipboard copy, segment editing, error handling, all five UI languages, mobile layout, cookie consent + GA4 events, Pro gating + mock Gumroad license activation, batch queue + ZIP, and a network audit that fails on any request carrying a file body (uploads = 0), any console/page error, and any non-allowed host.

## Deployment

GitHub Pages, branch `main`, folder `/(root)`, custom domain `waveorbit.runlocaltools.com` (`CNAME`).

The legacy path `https://runlocaltools.com/WaveOrbit/` 301-redirects here. All canonical, OG and sitemap URLs point to `https://waveorbit.runlocaltools.com/`.

## Privacy

See [privacy.html](https://waveorbit.runlocaltools.com/privacy.html): no uploads, no accounts; analytics only with consent (Consent Mode v2). Stored on your device: cached Whisper models (Cache Storage), your cookie choice and — only if you activate Pro — your license key (localStorage).
