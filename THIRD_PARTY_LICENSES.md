# Third-Party Licenses

WaveOrbit is a static website that runs open-source speech recognition software in the browser. The following third-party components are used or downloaded at runtime.

## OpenAI Whisper (model architecture, code and weights)

- **Project:** https://github.com/openai/whisper
- **License:** MIT — Copyright (c) 2022 OpenAI
- **How it is used:** Speech recognition model. WaveOrbit downloads ONNX exports of Whisper Tiny, Whisper Base and (for Pro) Whisper Small (q8 quantized files for WebAssembly; fp32 encoder + q4 decoder for WebGPU) and runs them locally in the browser.
- **Model repositories:**
  - https://huggingface.co/onnx-community/whisper-tiny (MIT / Apache-2.0 as stated on the model card)
  - https://huggingface.co/onnx-community/whisper-base (MIT / Apache-2.0 as stated on the model card)
  - https://huggingface.co/onnx-community/whisper-small (MIT / Apache-2.0 as stated on the model card; Pro)
- **Tokenizer/vocabulary files** (`tokenizer.json`, `vocab.json`, `merges.txt`, etc.) originate from OpenAI Whisper (MIT) and are fetched from the same Hugging Face repositories.

## Hugging Face Transformers.js

- **Package:** `@huggingface/transformers` version 3.8.1
- **Project:** https://github.com/huggingface/transformers.js
- **License:** Apache License 2.0 — Copyright 2024 Hugging Face, Inc.
- **How it is used:** Runs the Whisper ONNX models and tokenizer in the browser. Distributed on this site as `assets/vendor/transformers/transformers.min.js` together with the package `LICENSE` file.

## ONNX Runtime Web

- **Package:** `onnxruntime-web` version 1.22.0-dev.20250409-89f8206ba4 (bundled with Transformers.js 3.8.1)
- **Project:** https://onnxruntime.ai/docs/tutorials/web/ · https://github.com/microsoft/onnxruntime
- **License:** MIT — Copyright (c) Microsoft Corporation
- **How it is used:** WebGPU / WebAssembly inference backend. Distributed on this site as `assets/vendor/ort/ort-wasm-simd-threaded.jsep.mjs` and `assets/vendor/ort/ort-wasm-simd-threaded.jsep.wasm`.

## Audio decoding

- Web Audio API (`decodeAudioData`, `OfflineAudioContext`) — built into the browser; no third-party code.

## Fonts and icons

- The site uses the system font stack and inline SVG icons only. No third-party fonts or icon libraries are loaded.

## Test fixtures

- `tests/fixtures/sample-ko.*`, `sample-en.*`, `sample-ja.*`, `sample-video.mp4`, `sample-ko.mov`: short synthetic speech clips generated with Google Translate TTS for testing only (not shipped in the user-facing tool).
- `tests/fixtures/sample-jfk.*`: excerpt of the public-domain John F. Kennedy 1961 inaugural address sample distributed with the OpenAI Whisper test suite.

---

WaveOrbit itself adds no additional restrictions to these components. All of the above licenses permit commercial use, modification and redistribution with attribution.
