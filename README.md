# WaveOrbit — Local Audio & Video Transcription in the Browser

**Live:** https://runlocaltools.com/WaveOrbit/ · **Repo:** https://github.com/2chil/WaveOrbit

WaveOrbit turns audio and video files into timestamped text and subtitles (TXT, SRT, VTT) with OpenAI Whisper running **100% inside the browser**. No upload, no sign-up, no minute limits, no watermark.

## Features (MVP)

- **Input:** MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4, MOV (and MKV where the browser decodes it), up to 500 MB. Video audio tracks are extracted automatically; everything is decoded to 16 kHz mono with the Web Audio API.
- **Engines:** Whisper Tiny (~45 MB on WebAssembly q8 / ~124 MB on WebGPU: fp32 encoder + q4 decoder) and Whisper Base (~81 MB / ~210 MB). WebGPU is used when available with an automatic WebAssembly fallback.
- **One-time model download** from `onnx-community/whisper-*` on Hugging Face with a live progress bar, cached in the browser (Cache Storage `transformers-cache`) for instant, offline later runs.
- **99 languages** with automatic language detection (a single decoder step on the start-of-transcript token) and a **Translate to English** option.
- **Timestamped transcript preview** with editable segments.
- **Export:** Copy to clipboard, download `.txt`, `.srt` (SubRip) or `.vtt` (WebVTT).
- **UI in 5 languages:** English, Korean, Japanese, Spanish, German (`navigator.language`, `?lang=ko`, header selector).
- **Privacy proof section** explaining how to verify zero uploads in the browser’s Network tab.
- **Pages:** `index.html`, `faq.html` (FAQPage JSON-LD), `about.html`, `privacy.html`, `404.html`, `robots.txt`, `sitemap.xml`, `THIRD_PARTY_LICENSES.md`.
- **WaveOrbit Pro ($9 one-time) — Coming soon:** batch queue + ZIP, high-accuracy Small model, word-level timestamps, DOCX/CSV export. No payment link yet (market launch is a later step).

## Tech stack

| Layer | Component | Licence |
| --- | --- | --- |
| Speech model | [OpenAI Whisper](https://github.com/openai/whisper) via [onnx-community/whisper-tiny · whisper-base](https://huggingface.co/onnx-community) (ONNX; q8 on WebAssembly, fp32 encoder + q4 decoder on WebGPU) | MIT (model cards: MIT / Apache-2.0) |
| Inference runtime | [@huggingface/transformers](https://github.com/huggingface/transformers.js) 3.8.1 (vendored `assets/vendor/transformers/`) | Apache-2.0 |
| WebGPU / WASM backend | [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) 1.22.0-dev.20250409-89f8206ba4 (`assets/vendor/ort/`) | MIT |
| Audio decoding | Web Audio API (browser built-in) | — |

Everything else on the site is dependency-free HTML, CSS and JavaScript. There is no backend, no analytics, no cookies.

## Repository layout

```
index.html            main tool + landing sections
faq.html about.html privacy.html 404.html
assets/app.js         UI, i18n (en/ko/ja/es/de), Web Audio decode, Whisper pipeline, exports
assets/style.css
assets/favicon.svg · assets/og-image.png
assets/vendor/transformers/   transformers.min.js (v3.8.1) + LICENSE
assets/vendor/ort/            ort-wasm-simd-threaded.jsep.mjs/.wasm
tests/e2e.py                  local end-to-end test (Playwright headless, WASM path)
tests/test_live.py            live test against the GitHub Pages deployment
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
# live end-to-end against GitHub Pages
python3 tests/test_live.py
```

The E2E suite drives the real UI with real speech fixtures: actual transcription, language auto-detection, translate-to-English, TXT/SRT/VTT downloads (contents verified), clipboard copy, segment editing, error handling, all five UI languages, mobile layout, and a network audit that fails on any request carrying a file body (uploads = 0), any console/page error, and any non-allowed host.

## Deployment

GitHub Pages, branch `main`, folder `/(root)` → https://runlocaltools.com/WaveOrbit/

The repository lives at https://github.com/2chil/WaveOrbit. Because the `2chil` GitHub Pages account uses the custom domain `runlocaltools.com`, the legacy URL `https://2chil.github.io/WaveOrbit/` 301-redirects to `https://runlocaltools.com/WaveOrbit/` (the canonical URLs in this site point to the custom-domain path).

## Privacy

See [privacy.html](https://runlocaltools.com/WaveOrbit/privacy.html): no uploads, no accounts, no cookies, no analytics. The only things stored on the device are the cached Whisper model files (Cache Storage) and the browser’s normal HTTP cache.
