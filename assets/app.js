/* WaveOrbit — local audio & video transcription in the browser.
 * OpenAI Whisper (MIT) via @huggingface/transformers 3.8.1 (Apache-2.0) + ONNX Runtime Web (MIT).
 * Nothing is ever uploaded: the file is decoded with Web Audio and transcribed on-device. */

import { pipeline, env, Tensor } from './vendor/transformers/transformers.min.js';

/* ====================================================================== */
/*  Constants                                                             */
/* ====================================================================== */

const MAX_FILE_BYTES = 500 * 1024 * 1024;
const SUPPORTED_LANGS = ['en', 'ko', 'ja', 'es', 'de'];
const AUDIO_EXT = ['mp3', 'wav', 'm4a', 'ogg', 'oga', 'opus', 'flac', 'webm', 'mp4', 'mov', 'mkv'];
const SAMPLE_RATE = 16000;
const HF_ROOT = 'https://huggingface.co/';

// Small tokenizer/config files fetched alongside every model (identical for Tiny and Base).
const SMALL_FILES = {
  'added_tokens.json': 34604,
  'config.json': 2243,
  'generation_config.json': 3772,
  'merges.txt': 493869,
  'normalizer.json': 52666,
  'preprocessor_config.json': 339,
  'quantize_config.json': 10126,
  'special_tokens_map.json': 2194,
  'tokenizer.json': 2480466,
  'tokenizer_config.json': 282683,
  'vocab.json': 1036584,
};
const SMALL_TOTAL = Object.values(SMALL_FILES).reduce((a, b) => a + b, 0);

const MODELS = {
  tiny: {
    id: 'onnx-community/whisper-tiny',
    label: 'Whisper Tiny',
    dtype: { wasm: 'q8', webgpu: { encoder_model: 'fp32', decoder_model_merged: 'q4' } },
    core: {
      wasm: {
        'onnx/encoder_model_quantized.onnx': 10124990,
        'onnx/decoder_model_merged_quantized.onnx': 30719241,
      },
      webgpu: {
        'onnx/encoder_model.onnx': 32904992,
        'onnx/decoder_model_merged_q4.onnx': 86713702,
      },
    },
    mb: { wasm: 45, webgpu: 124 },
  },
  base: {
    id: 'onnx-community/whisper-base',
    label: 'Whisper Base',
    dtype: { wasm: 'q8', webgpu: { encoder_model: 'fp32', decoder_model_merged: 'q4' } },
    core: {
      wasm: {
        'onnx/encoder_model_quantized.onnx': 23201314,
        'onnx/decoder_model_merged_quantized.onnx': 53693315,
      },
      webgpu: {
        'onnx/encoder_model.onnx': 82468078,
        'onnx/decoder_model_merged_q4.onnx': 123602419,
      },
    },
    mb: { wasm: 81, webgpu: 210 },
  },
};

// Whisper's 99 languages: [code, English name, native name]
const WHISPER_LANGS = [
  ['en', 'English', 'English'], ['ko', 'Korean', '한국어'], ['ja', 'Japanese', '日本語'], ['zh', 'Chinese', '中文'],
  ['es', 'Spanish', 'Español'], ['de', 'German', 'Deutsch'], ['fr', 'French', 'Français'], ['pt', 'Portuguese', 'Português'],
  ['ru', 'Russian', 'Русский'], ['it', 'Italian', 'Italiano'], ['ar', 'Arabic', 'العربية'], ['hi', 'Hindi', 'हिन्दी'],
  ['tr', 'Turkish', 'Türkçe'], ['vi', 'Vietnamese', 'Tiếng Việt'], ['th', 'Thai', 'ไทย'], ['id', 'Indonesian', 'Bahasa Indonesia'],
  ['nl', 'Dutch', 'Nederlands'], ['pl', 'Polish', 'Polski'], ['uk', 'Ukrainian', 'Українська'], ['sv', 'Swedish', 'Svenska'],
  ['da', 'Danish', 'Dansk'], ['fi', 'Finnish', 'Suomi'], ['no', 'Norwegian', 'Norsk'], ['cs', 'Czech', 'Čeština'],
  ['el', 'Greek', 'Ελληνικά'], ['he', 'Hebrew', 'עברית'], ['hu', 'Hungarian', 'Magyar'], ['ro', 'Romanian', 'Română'],
  ['bg', 'Bulgarian', 'Български'], ['sk', 'Slovak', 'Slovenčina'], ['hr', 'Croatian', 'Hrvatski'], ['sr', 'Serbian', 'Српски'],
  ['sl', 'Slovenian', 'Slovenščina'], ['lt', 'Lithuanian', 'Lietuvių'], ['lv', 'Latvian', 'Latviešu'], ['et', 'Estonian', 'Eesti'],
  ['ca', 'Catalan', 'Català'], ['gl', 'Galician', 'Galego'], ['eu', 'Basque', 'Euskara'], ['cy', 'Welsh', 'Cymraeg'],
  ['is', 'Icelandic', 'Íslenska'], ['sq', 'Albanian', 'Shqip'], ['mk', 'Macedonian', 'Македонски'], ['bs', 'Bosnian', 'Bosanski'],
  ['be', 'Belarusian', 'Беларуская'], ['ka', 'Georgian', 'ქართული'], ['hy', 'Armenian', 'Հայերեն'], ['az', 'Azerbaijani', 'Azərbaycanca'],
  ['kk', 'Kazakh', 'Қазақша'], ['uz', 'Uzbek', 'Oʻzbek'], ['mn', 'Mongolian', 'Монгол'], ['fa', 'Persian', 'فارسی'],
  ['ur', 'Urdu', 'اردو'], ['ps', 'Pashto', 'پښتو'], ['bn', 'Bengali', 'বাংলা'], ['ta', 'Tamil', 'தமிழ்'],
  ['te', 'Telugu', 'తెలుగు'], ['ml', 'Malayalam', 'മലയാളം'], ['kn', 'Kannada', 'ಕನ್ನಡ'], ['mr', 'Marathi', 'मराठी'],
  ['gu', 'Gujarati', 'ગુજરાતી'], ['pa', 'Punjabi', 'ਪੰਜਾਬੀ'], ['ne', 'Nepali', 'नेपाली'], ['si', 'Sinhala', 'සිංහල'],
  ['km', 'Khmer', 'ខ្មែរ'], ['lo', 'Lao', 'ລາວ'], ['my', 'Myanmar', 'မြန်မာ'], ['bo', 'Tibetan', 'བོད་སྐད'],
  ['ms', 'Malay', 'Bahasa Melayu'], ['tl', 'Tagalog', 'Tagalog'], ['jw', 'Javanese', 'Basa Jawa'],
  ['su', 'Sundanese', 'Basa Sunda'], ['sw', 'Swahili', 'Kiswahili'], ['af', 'Afrikaans', 'Afrikaans'], ['am', 'Amharic', 'አማርኛ'],
  ['as', 'Assamese', 'অসমীয়া'], ['ba', 'Bashkir', 'Башҡорт'], ['br', 'Breton', 'Brezhoneg'], ['ha', 'Hausa', 'Hausa'],
  ['haw', 'Hawaiian', 'ʻŌlelo Hawaiʻi'], ['ht', 'Haitian Creole', 'Kreyòl ayisyen'], ['la', 'Latin', 'Latina'], ['lb', 'Luxembourgish', 'Lëtzebuergesch'],
  ['ln', 'Lingala', 'Lingála'], ['mg', 'Malagasy', 'Malagasy'], ['mi', 'Maori', 'Māori'], ['mt', 'Maltese', 'Malti'],
  ['nn', 'Nynorsk', 'Nynorsk'], ['oc', 'Occitan', 'Occitan'], ['sa', 'Sanskrit', 'संस्कृतम्'], ['sd', 'Sindhi', 'سنڌي'],
  ['sn', 'Shona', 'ChiShona'], ['so', 'Somali', 'Soomaali'], ['tg', 'Tajik', 'Тоҷикӣ'], ['tk', 'Turkmen', 'Türkmen'],
  ['tt', 'Tatar', 'Татар'], ['yi', 'Yiddish', 'ייִדיש'], ['fo', 'Faroese', 'Føroyskt'], ['yo', 'Yoruba', 'Yorùbá'],
];

/* ====================================================================== */
/*  i18n                                                                  */
/* ====================================================================== */

const I18N = {
  en: {
    meta_title: 'WaveOrbit — Free Local Audio & Video Transcription in Your Browser (No Upload)',
    meta_desc: 'Transcribe audio and video to text and SRT/VTT subtitles with Whisper running 100% in your browser. No upload, no sign-up, no minute limits, no watermark. 99 languages.',
    nav_how: 'How it works', nav_why: 'Why WaveOrbit', nav_pro: 'Pro', nav_faq: 'FAQ', nav_about: 'About', nav_privacy: 'Privacy', nav_open: 'Transcribe a file', lang_label: 'Language', nav_menu: 'Open menu',
    hero_eyebrow: '100% On-Device Whisper · Nothing is uploaded',
    hero_h1: 'Transcribe audio &amp; video <span class="grad">right in your browser</span>',
    hero_lead: 'Turn meetings, lectures, interviews and voice memos into timestamped text and SRT/VTT subtitles. Whisper runs on your own device — no upload, no sign-up, no minute limits, no watermark.',
    chip_no_upload: 'No Uploads', chip_langs: '99 Languages', chip_subs: 'TXT · SRT · VTT', chip_unlimited: 'Free & Unlimited',
    drop_title: 'Drop an audio or video file here',
    drop_sub: 'or choose a file from your device — the audio never leaves your browser.',
    drop_choose: 'Choose file',
    drop_note: '100% processed on your device · No upload · No account',
    drop_limit: 'MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV · up to 500 MB',
    set_model: 'Model', set_language: 'Spoken language', set_task: 'Task',
    model_tiny: 'Tiny · fast', model_tiny_sub: 'Quick notes & short clips · ~{mb} MB one-time',
    model_base: 'Base · more accurate', model_base_sub: 'Accents & noise · ~{mb} MB one-time',
    cached: 'Cached',
    lang_auto: 'Auto-detect (recommended)',
    task_transcribe: 'Transcribe · original language', task_translate: 'Translate to English',
    engine_label: 'Engine', engine_fast: 'fast — GPU acceleration via WebGPU', engine_compat: 'compatible — runs in any modern browser',
    step_decode: 'Decoding audio to 16 kHz mono', step_model: 'Loading the Whisper model <small>(one-time download, cached after)</small>', step_model_cached: 'Loading the Whisper model <small>(cached on this device)</small>', step_detect: 'Detecting the spoken language', step_transcribe: 'Transcribing speech on your device',
    proc_title: 'Transcribing on your device…', proc_note: 'Everything runs inside your browser — your audio is never uploaded.', cancel: 'Cancel',
    result_title: 'Transcription complete',
    stat_duration: 'Duration', stat_language: 'Language', stat_segments: 'Segments', stat_words: 'Words', stat_model: 'Model', stat_engine: 'Engine', stat_time: 'Time',
    lang_detected: '{lang} (auto-detected)', lang_selected: '{lang}',
    seg_label: 'Timestamped transcript — edit any line before exporting', seg_placeholder: 'Transcript text',
    btn_txt: 'Download TXT', btn_srt: 'Download SRT', btn_vtt: 'Download VTT', btn_copy: 'Copy text', btn_new: 'New file',
    copied: 'Transcript copied to clipboard', copy_failed: 'Could not copy — select the text and copy manually', downloaded: 'Downloaded {name}',
    err_title: 'Could not transcribe this file',
    err_unsupported: 'That file type isn’t supported. Choose MP3, WAV, M4A, OGG, FLAC, WebM, MP4 or MOV.',
    err_empty: 'The file is empty. Please choose another file.',
    err_too_big: 'This file is larger than 500 MB. Try a smaller or compressed audio file.',
    err_decode: 'Could not decode this audio. The file may be corrupted or use a codec your browser can’t read. Very long recordings can also exceed your device’s memory — try a shorter clip.',
    err_model: 'Could not load the Whisper model. Check your connection for the one-time download and try again.',
    err_transcribe: 'Transcription failed on this device. Try the Tiny model or a shorter file.',
    retry: 'Try again', choose_another: 'Choose another file',
    how_kicker: 'How it works', how_title: 'From audio to subtitles in three steps', how_lead: 'No account, no upload, no watermark. Your file is decoded and transcribed entirely inside this browser tab.',
    how1_t: 'Drop a file', how1_d: 'Pick any audio or video file — MP3, WAV, M4A, OGG, WebM, MP4 or MOV. The audio track is decoded to 16 kHz mono right here in your browser.',
    how2_t: 'Whisper runs locally', how2_d: 'OpenAI’s Whisper model runs on your device with WebGPU (fast) or WebAssembly (fallback). The model is downloaded once (about 45 MB for Tiny) and cached for later visits.',
    how3_t: 'Edit & export', how3_d: 'Check the timestamped transcript, fix any line, then copy it or download TXT, SRT or VTT subtitles. Nothing is ever sent to a server.',
    proof_kicker: 'Privacy proof', proof_title: 'See for yourself: zero uploads', proof_lead: 'You don’t have to take our word for it — your browser’s Network tab shows exactly where every byte goes.',
    proof1_t: 'Open DevTools → Network', proof1_d: 'Press F12 (or ⌥⌘I on Mac) and open the Network tab before you choose a file.',
    proof2_t: 'Drop your audio file', proof2_d: 'Watch the requests. Your recording is never sent anywhere: the only outside downloads are the Whisper model files from huggingface.co, once. The libraries are served by this site itself.',
    proof3_t: 'Go offline and run it again', proof3_d: 'Once the model is cached, disconnect from the internet and transcribe another file — it still works. That is only possible because the processing happens on your device.',
    proof_item_head: 'Data', proof_leave_head: 'What happens to it',
    proof_r1: 'Your audio / video file', proof_r1v: 'Never leaves this browser tab',
    proof_r2: 'Your transcript', proof_r2v: 'Stays in memory — saved to a file only when you click download',
    proof_r3: 'Whisper model weights', proof_r3v: 'Downloaded once from huggingface.co and cached in your browser (Cache Storage)',
    proof_r4: 'Site libraries', proof_r4v: 'transformers.js and ONNX Runtime Web, served by this site',
    proof_r5: 'Accounts, cookies, analytics', proof_r5v: 'None',
    why_kicker: 'Why WaveOrbit', why_title: 'The private alternative to Otter, Notta, TurboScribe & VEED', why_lead: 'Their free plans cap file imports or minutes, add watermarks — and upload your recording to their cloud. WaveOrbit doesn’t.',
    cmp_feature: 'Free plan', cmp_ours: 'WaveOrbit', cmp_otter: 'Otter.ai Basic', cmp_notta: 'Notta Free', cmp_turbo: 'TurboScribe Free', cmp_veed: 'VEED Free',
    cmp_free: 'File & minute limits',
    v_free_ours: 'Unlimited files · no minute cap',
    v_free_otter: '3 file imports lifetime · 30 min per file',
    v_free_notta: '3 min per conversation · 120 min/month',
    v_free_turbo: '3 transcripts/day · 30 min uploads, one at a time',
    v_free_veed: '10 min auto-subtitles/month',
    cmp_wm: 'Watermark / export',
    v_wm_ours: 'None',
    v_wm_otter: 'No watermark · TXT/MP3 export only',
    v_wm_notta: 'Transcript export locked',
    v_wm_turbo: 'Promo line in first subtitle (reported)',
    v_wm_veed: 'Watermark on exports',
    cmp_upload: 'Recording upload',
    v_up_ours: 'No — runs on your device',
    v_up_otter: 'Uploaded to the cloud', v_up_notta: 'Uploaded to the cloud', v_up_turbo: 'Uploaded to the cloud', v_up_veed: 'Uploaded to the cloud',
    cmp_signup: 'Account required',
    v_su_ours: 'No', v_su_otter: 'Yes', v_su_notta: 'Yes', v_su_turbo: 'Yes', v_su_veed: 'Yes',
    cmp_price: 'Paid plan',
    v_price_ours: 'Free · Pro $9 once (planned)',
    v_price_otter: 'Pro $16.99/mo',
    v_price_notta: 'Pro from $8.17/mo, billed yearly',
    v_price_turbo: 'Unlimited $10/mo',
    v_price_veed: 'Creator $25/mo',
    cmp_note: 'Competitor limits are from their public pricing and help pages, checked December 2026 — they can change. WaveOrbit’s free tier has no minute or file cap; only your device’s memory and speed limit it.',
    why1_t: 'Nothing is uploaded', why1_d: 'Your recording, transcript and even the file name stay inside this browser tab. There is no upload endpoint on this site.',
    why2_t: 'No minute or file limits', why2_d: 'Otter’s free plan allows 3 lifetime file imports and Notta caps each conversation at 3 minutes. WaveOrbit has no quota — just your device’s speed and memory.',
    why3_t: 'Subtitles ready to use', why3_d: 'Timestamped segments export to SRT and VTT for YouTube, Premiere, DaVinci Resolve or any player — plus a plain TXT transcript.',
    why4_t: '99 languages', why4_d: 'Korean, Japanese, Chinese, English, Spanish, German and 90+ more, auto-detected — with an option to translate any language into English.',
    pro_kicker: 'Pro', pro_title: 'WaveOrbit Pro', pro_badge: 'Coming soon', pro_lead: 'A one-time $9 upgrade for heavier workflows — planned for a future release. The free tool stays free and unlimited.',
    pro1: 'Batch queue: transcribe several files in a row and download them as one ZIP',
    pro2: 'High-accuracy Small model (about 470 MB, cached locally)',
    pro3: 'Word-level timestamps for karaoke-style captions',
    pro4: 'DOCX and CSV export',
    pro_note: 'Pro is not on sale yet. There is no payment link on this page.', faq_cta: 'Read the FAQ',
    faq_kicker: 'FAQ', faq_title: 'Frequently asked questions', faq_lead: 'Everything about privacy, accuracy, formats and languages.',
    faq_q1: 'Is WaveOrbit really free?', faq_a1: 'Yes. Transcribing audio and video, editing the text and exporting TXT, SRT or VTT are free and unlimited, with no sign-up and no watermark. Everything runs on your own device, so there is no server cost per file.',
    faq_q2: 'Are my recordings uploaded to a server?', faq_a2: 'No. Your file is decoded and transcribed entirely inside your browser tab using open-source libraries served by this site (transformers.js and ONNX Runtime Web). There is no upload endpoint — open the Network tab while you work and you will see nothing but static files and, once, the Whisper model from huggingface.co.',
    faq_q3: 'Which file formats does it support?', faq_a3: 'MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4 and MOV (and MKV where your browser can decode it), up to 500 MB. For videos, the audio track is extracted automatically and decoded to 16 kHz mono for Whisper.',
    faq_q4: 'Which languages are supported?', faq_a4: 'Whisper understands 99 languages, including Korean, Japanese, Chinese, English, Spanish, German, French, Portuguese and Hindi. Leave the language on Auto-detect, or pick the spoken language yourself for the best accuracy. You can also choose Translate to English to get an English transcript from any language.',
    faq_q5: 'How accurate is the transcription?', faq_a5: 'Whisper Tiny is quick and works well on clear speech; Base is noticeably better with accents, noise and technical words. Clean English or Korean speech is usually transcribed almost perfectly, but no speech recogniser is infallible — review names, numbers and important lines before publishing. A more accurate Small model is planned for Pro.',
    faq_q6: 'How do I get SRT or VTT subtitles?', faq_a6: 'Every result comes as timestamped segments. Edit any line, then click Download SRT, Download VTT or Download TXT. SRT and VTT use the standard time format accepted by YouTube, Premiere, DaVinci Resolve and most players and editors.',
    faq_q7: 'Why is the first run slower?', faq_a7: 'The first time you use a model, your browser downloads the Whisper weights from huggingface.co (about 45 MB for Tiny or 81 MB for Base on WebAssembly; about 124 MB or 210 MB with the fp32 + q4 weights used on WebGPU) and caches them. Later runs load from the cache, so no download is needed.',
    faq_q8: 'Does it work offline and on phones?', faq_a8: 'Once the page and the model are cached, everything works without a network connection. Phones and tablets can transcribe short clips too, but they are slower and have less memory — a desktop browser with WebGPU is recommended for long recordings. If WebGPU is unavailable or slow on your machine, add ?device=wasm to the URL to use WebAssembly instead.',
    faq_q9: 'Is there a length or minute limit?', faq_a9: 'No artificial limit. Single files can be up to 500 MB, and audio is processed in 30-second windows with a 5-second overlap to keep long recordings stable. How long a file you can actually transcribe depends on your device’s speed and memory; WebAssembly on a CPU can be slower than real time for long audio.',
    faq_q10: 'Can it label different speakers?', faq_a10: 'Not yet. Speaker diarization is outside this first version — the model does not know who said what. Manual speaker tagging is on the roadmap and may arrive with Pro.',
    faq_q11: 'What is stored on my device?', faq_a11: 'Only the cached model files in your browser’s Cache Storage, so the model opens instantly next time. There are no cookies, no analytics, no localStorage entries and no account.',
    faq_q12: 'What is WaveOrbit Pro?', faq_a12: 'Pro is a planned one-time $9 lifetime licence for heavier workflows: a batch queue with ZIP download, the higher-accuracy Small model, word-level timestamps and DOCX/CSV export. It is not on sale yet; the free tool remains free and unlimited.',
    faq_q13: 'Which open-source projects power WaveOrbit?', faq_a13: 'OpenAI Whisper (MIT) for speech recognition, Hugging Face transformers.js (Apache-2.0) and ONNX Runtime Web (MIT) to run it in the browser. Full details are in THIRD_PARTY_LICENSES.md.',
    faq_q14: 'Can I use the transcripts commercially?', faq_a14: 'Yes. Your recordings and transcripts are yours, and Whisper is released under the MIT licence. The free tool places no restriction on commercial use.',
    faq_q15: 'How does WaveOrbit compare with Otter, Notta, TurboScribe and VEED?', faq_a15: 'Those services upload your recording to their cloud and their free tiers are capped: Otter gives 3 lifetime file imports and 30-minute files, Notta limits conversations to 3 minutes, TurboScribe to 3 files a day and 30 minutes per file, and VEED watermarks free exports. WaveOrbit has no file or minute cap, never uploads your file and adds no watermark.',
    footer_tagline: '100% in your browser. No uploads, no accounts, no tracking.', footer_faq: 'FAQ', footer_about: 'About', footer_privacy: 'Privacy', footer_github: 'GitHub',
    fallback_toast: 'WebGPU couldn’t start on this device, so WaveOrbit switched to WebAssembly. Please choose your file again.',
  },

  ko: {
    meta_title: 'WaveOrbit — 브라우저에서 무료 로컬 음성·영상 전사 (업로드 없음)',
    meta_desc: 'Whisper를 브라우저에서 100% 로컬로 실행해 음성·영상을 텍스트와 SRT/VTT 자막으로 바꿉니다. 업로드·가입·분 제한·워터마크 없음. 99개 언어.',
    nav_how: '작동 방식', nav_why: 'WaveOrbit인 이유', nav_pro: 'Pro', nav_faq: 'FAQ', nav_about: '소개', nav_privacy: '개인정보', nav_open: '파일 전사', lang_label: '언어', nav_menu: '메뉴 열기',
    hero_eyebrow: '100% 기기 내 Whisper · 아무것도 업로드되지 않습니다',
    hero_h1: '음성·영상을 <span class="grad">브라우저에서 바로</span> 전사하세요',
    hero_lead: '회의·강의·인터뷰·음성 메모를 타임스탬프 텍스트와 SRT/VTT 자막으로 바꿉니다. Whisper가 내 기기에서 돌아갑니다 — 업로드 없음, 가입 없음, 분 제한 없음, 워터마크 없음.',
    chip_no_upload: '업로드 없음', chip_langs: '99개 언어', chip_subs: 'TXT · SRT · VTT', chip_unlimited: '무료·무제한',
    drop_title: '음성·영상 파일을 여기에 놓으세요',
    drop_sub: '또는 기기에서 파일을 선택하세요 — 오디오는 브라우저를 떠나지 않습니다.',
    drop_choose: '파일 선택',
    drop_note: '100% 기기 내 처리 · 업로드 없음 · 가입 없음',
    drop_limit: 'MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV · 최대 500 MB',
    set_model: '모델', set_language: '말한 언어', set_task: '작업',
    model_tiny: 'Tiny · 빠름', model_tiny_sub: '메모·짧은 클립 · 최초 1회 약 {mb} MB',
    model_base: 'Base · 더 정확', model_base_sub: '억양·소음에 강함 · 최초 1회 약 {mb} MB',
    cached: '캐시됨',
    lang_auto: '자동 감지 (추천)',
    task_transcribe: '전사 · 원래 언어 그대로', task_translate: '영어로 번역',
    engine_label: '엔진', engine_fast: '빠름 — WebGPU GPU 가속', engine_compat: '호환 — 모든 최신 브라우저에서 실행',
    step_decode: '오디오를 16 kHz 모노로 디코딩', step_model: 'Whisper 모델 불러오는 중 <small>(최초 1회 다운로드 후 캐시)</small>', step_model_cached: 'Whisper 모델 불러오는 중 <small>(이 기기에 캐시됨)</small>', step_detect: '말한 언어 감지 중', step_transcribe: '기기에서 음성 전사 중',
    proc_title: '기기에서 전사하는 중…', proc_note: '모든 처리는 브라우저 안에서 실행됩니다 — 오디오는 업로드되지 않습니다.', cancel: '취소',
    result_title: '전사 완료',
    stat_duration: '길이', stat_language: '언어', stat_segments: '구간', stat_words: '단어', stat_model: '모델', stat_engine: '엔진', stat_time: '시간',
    lang_detected: '{lang} (자동 감지)', lang_selected: '{lang}',
    seg_label: '타임스탬프 전사 결과 — 내보내기 전에 각 줄을 수정할 수 있습니다', seg_placeholder: '전사 텍스트',
    btn_txt: 'TXT 다운로드', btn_srt: 'SRT 다운로드', btn_vtt: 'VTT 다운로드', btn_copy: '텍스트 복사', btn_new: '새 파일',
    copied: '전사 텍스트를 클립보드에 복사했습니다', copy_failed: '복사하지 못했습니다 — 텍스트를 선택해 직접 복사하세요', downloaded: '{name} 다운로드 완료',
    err_title: '이 파일을 전사하지 못했습니다',
    err_unsupported: '지원하지 않는 파일 형식입니다. MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV 중에서 선택하세요.',
    err_empty: '빈 파일입니다. 다른 파일을 선택하세요.',
    err_too_big: '500 MB를 넘는 파일입니다. 더 작거나 압축된 오디오 파일을 사용하세요.',
    err_decode: '이 오디오를 디코딩하지 못했습니다. 파일이 손상됐거나 브라우저가 읽을 수 없는 코덱일 수 있습니다. 아주 긴 녹음은 기기 메모리를 넘을 수도 있으니 짧은 클립으로 시도하세요.',
    err_model: 'Whisper 모델을 불러오지 못했습니다. 최초 1회 다운로드를 위해 연결을 확인하고 다시 시도하세요.',
    err_transcribe: '이 기기에서 전사에 실패했습니다. Tiny 모델이나 더 짧은 파일로 시도하세요.',
    retry: '다시 시도', choose_another: '다른 파일 선택',
    how_kicker: '작동 방식', how_title: '세 단계로 음성에서 자막까지', how_lead: '가입 없음, 업로드 없음, 워터마크 없음. 파일은 이 브라우저 탭 안에서 디코딩되고 전사됩니다.',
    how1_t: '파일 놓기', how1_d: 'MP3, WAV, M4A, OGG, WebM, MP4, MOV 등 음성·영상 파일을 고르세요. 오디오 트랙을 브라우저에서 곧바로 16 kHz 모노로 디코딩합니다.',
    how2_t: 'Whisper가 로컬에서 실행', how2_d: 'OpenAI Whisper 모델이 WebGPU(빠름) 또는 WebAssembly(호환)로 기기에서 실행됩니다. 모델은 한 번만 다운로드(Tiny 약 45 MB)되고 캐시되어 다음 방문에는 바로 열립니다.',
    how3_t: '편집하고 내보내기', how3_d: '타임스탬프가 있는 결과를 확인하고 줄을 고친 뒤 복사하거나 TXT, SRT, VTT로 다운로드하세요. 어느 것도 서버로 전송되지 않습니다.',
    proof_kicker: '프라이버시 증빙', proof_title: '직접 확인하세요: 업로드 0', proof_lead: '말만 믿지 않아도 됩니다 — 브라우저의 네트워크 탭이 모든 데이터가 어디로 가는지 보여 줍니다.',
    proof1_t: '개발자 도구 → 네트워크 열기', proof1_d: '파일을 고르기 전에 F12(맥은 ⌥⌘I)를 눌러 네트워크 탭을 여세요.',
    proof2_t: '오디오 파일 놓기', proof2_d: '요청을 지켜보세요. 녹음은 어디로도 전송되지 않습니다. 외부 다운로드는 huggingface.co의 Whisper 모델 파일 한 번뿐이고, 라이브러리는 이 사이트가 직접 제공합니다.',
    proof3_t: '오프라인에서 다시 실행', proof3_d: '모델이 캐시된 뒤 인터넷을 끊고 다른 파일을 전사해 보세요 — 여전히 동작합니다. 처리가 기기에서 일어나기 때문에 가능한 일입니다.',
    proof_item_head: '데이터', proof_leave_head: '어떻게 되나요',
    proof_r1: '음성·영상 파일', proof_r1v: '이 브라우저 탭을 떠나지 않음',
    proof_r2: '전사 결과', proof_r2v: '메모리에만 있음 — 다운로드를 누를 때만 파일로 저장',
    proof_r3: 'Whisper 모델 가중치', proof_r3v: 'huggingface.co에서 한 번 다운로드 후 브라우저에 캐시(Cache Storage)',
    proof_r4: '사이트 라이브러리', proof_r4v: 'transformers.js, ONNX Runtime Web — 이 사이트에서 제공',
    proof_r5: '계정·쿠키·분석', proof_r5v: '없음',
    why_kicker: 'WaveOrbit인 이유', why_title: 'Otter, Notta, TurboScribe, VEED의 비공개 대안', why_lead: '무료 요금제는 파일 가져오기나 분 수를 제한하고 워터마크를 넣으며, 녹음을 클라우드에 올립니다. WaveOrbit은 그러지 않습니다.',
    cmp_feature: '무료 요금제', cmp_ours: 'WaveOrbit', cmp_otter: 'Otter.ai Basic', cmp_notta: 'Notta 무료', cmp_turbo: 'TurboScribe 무료', cmp_veed: 'VEED 무료',
    cmp_free: '파일·분 제한',
    v_free_ours: '파일 무제한 · 분 제한 없음',
    v_free_otter: '평생 파일 가져오기 3회 · 파일당 30분',
    v_free_notta: '대화당 3분 · 월 120분',
    v_free_turbo: '하루 3개 · 30분 업로드, 한 번에 1개',
    v_free_veed: '월 자동 자막 10분',
    cmp_wm: '워터마크 / 내보내기',
    v_wm_ours: '없음',
    v_wm_otter: '워터마크 없음 · TXT/MP3 내보내기만',
    v_wm_notta: '전사 내보내기 잠김',
    v_wm_turbo: '첫 자막 구간에 홍보 문구(제3자 보도)',
    v_wm_veed: '내보내기에 워터마크',
    cmp_upload: '녹음 업로드',
    v_up_ours: '안 함 — 기기에서 실행',
    v_up_otter: '클라우드에 업로드', v_up_notta: '클라우드에 업로드', v_up_turbo: '클라우드에 업로드', v_up_veed: '클라우드에 업로드',
    cmp_signup: '계정 필요',
    v_su_ours: '아니요', v_su_otter: '예', v_su_notta: '예', v_su_turbo: '예', v_su_veed: '예',
    cmp_price: '유료 요금제',
    v_price_ours: '무료 · Pro $9 1회 (예정)',
    v_price_otter: 'Pro 월 $16.99',
    v_price_notta: 'Pro 연간 결제 시 월 $8.17부터',
    v_price_turbo: 'Unlimited 월 $10',
    v_price_veed: 'Creator 월 $25',
    cmp_note: '경쟁사 제한은 2026년 12월에 확인한 공식 가격·도움말 페이지 기준이며 바뀔 수 있습니다. WaveOrbit 무료 버전은 분·파일 제한이 없고, 기기의 메모리와 속도만이 한계입니다.',
    why1_t: '아무것도 업로드되지 않음', why1_d: '녹음, 전사 결과, 파일 이름까지 모두 이 브라우저 탭 안에 머뭅니다. 이 사이트에는 업로드 엔드포인트가 없습니다.',
    why2_t: '분·파일 제한 없음', why2_d: 'Otter 무료 요금제는 평생 파일 가져오기 3회, Notta는 대화당 3분 제한입니다. WaveOrbit에는 할당량이 없습니다 — 기기 속도와 메모리만 한계입니다.',
    why3_t: '바로 쓰는 자막', why3_d: '타임스탬프 구간을 YouTube, Premiere, DaVinci Resolve 등에 쓰는 SRT·VTT로 내보내고 일반 TXT 전사본도 받습니다.',
    why4_t: '99개 언어', why4_d: '한국어·일본어·중국어·영어·스페인어·독일어 등 99개 언어를 자동 감지하며, 어떤 언어든 영어로 번역할 수 있습니다.',
    pro_kicker: 'Pro', pro_title: 'WaveOrbit Pro', pro_badge: '출시 예정', pro_lead: '업무량이 많은 사용자를 위한 $9 일회성 업그레이드 — 추후 출시 예정입니다. 무료 도구는 계속 무료·무제한입니다.',
    pro1: '배치 큐: 여러 파일을 차례로 전사해 ZIP 하나로 다운로드',
    pro2: '고정확도 Small 모델 (약 470 MB, 로컬 캐시)',
    pro3: '노래방식 자막용 단어 단위 타임스탬프',
    pro4: 'DOCX·CSV 내보내기',
    pro_note: 'Pro는 아직 판매하지 않습니다. 이 페이지에는 결제 링크가 없습니다.', faq_cta: 'FAQ 읽기',
    faq_kicker: 'FAQ', faq_title: '자주 묻는 질문', faq_lead: '프라이버시, 정확도, 형식, 언어에 관한 모든 것.',
    faq_q1: 'WaveOrbit은 정말 무료인가요?', faq_a1: '네. 음성·영상 전사, 텍스트 편집, TXT/SRT/VTT 내보내기가 무료이고 무제한이며 가입도 워터마크도 없습니다. 모든 처리가 내 기기에서 이뤄지므로 파일당 서버 비용이 없습니다.',
    faq_q2: '녹음이 서버로 업로드되나요?', faq_a2: '아니요. 파일은 이 사이트가 제공하는 오픈소스 라이브러리(transformers.js, ONNX Runtime Web)로 브라우저 탭 안에서 디코딩·전사됩니다. 업로드 엔드포인트가 없습니다 — 작업하면서 네트워크 탭을 열어 보면 정적 파일과 huggingface.co에서 한 번 받는 Whisper 모델 외에는 아무것도 없습니다.',
    faq_q3: '어떤 파일 형식을 지원하나요?', faq_a3: 'MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4, MOV(브라우저가 디코딩할 수 있으면 MKV), 최대 500 MB입니다. 영상은 오디오 트랙을 자동으로 추출해 Whisper용 16 kHz 모노로 디코딩합니다.',
    faq_q4: '어떤 언어를 지원하나요?', faq_a4: 'Whisper는 한국어, 일본어, 중국어, 영어, 스페인어, 독일어, 프랑스어, 포르투갈어, 힌디어 등 99개 언어를 이해합니다. 언어를 자동 감지로 두거나 직접 고르면 정확도가 더 좋아집니다. 어떤 언어든 영어로 번역하는 옵션도 있습니다.',
    faq_q5: '전사 정확도는 어떤가요?', faq_a5: 'Whisper Tiny는 빠르고 깨끗한 음성에서 잘 동작하며, Base는 억양·소음·전문 용어에서 눈에 띄게 낫습니다. 깨끗한 한국어·영어 음성은 거의 정확하게 전사되지만 음성 인식기가 완벽하지는 않으니 이름·숫자·중요한 문장은 확인하세요. 더 정확한 Small 모델은 Pro용으로 예정되어 있습니다.',
    faq_q6: 'SRT·VTT 자막은 어떻게 받나요?', faq_a6: '모든 결과는 타임스탬프 구간으로 나옵니다. 각 줄을 수정한 뒤 SRT 다운로드, VTT 다운로드, TXT 다운로드를 누르세요. SRT와 VTT는 YouTube, Premiere, DaVinci Resolve 및 대부분의 플레이어·편집기가 쓰는 표준 시간 형식입니다.',
    faq_q7: '첫 실행이 더 느린 이유는 무엇인가요?', faq_a7: '처음 쓰는 모델은 브라우저가 huggingface.co에서 Whisper 가중치를 다운로드해 캐시합니다(WebAssembly 기준 Tiny 약 45 MB, Base 약 81 MB; WebGPU는 fp32+q4 가중치로 약 124 MB / 210 MB). 다음부터는 캐시에서 불러와 다운로드가 필요 없습니다.',
    faq_q8: '오프라인·휴대폰에서도 되나요?', faq_a8: '페이지와 모델이 캐시된 뒤에는 인터넷 없이도 동작합니다. 휴대폰·태블릿도 짧은 클립은 전사할 수 있지만 느리고 메모리가 적습니다 — 긴 녹음에는 WebGPU가 되는 데스크톱 브라우저를 권장합니다. WebGPU가 없거나 느린 기기에서는 주소 끝에 ?device=wasm을 붙여 WebAssembly로 실행할 수 있습니다.',
    faq_q9: '길이나 분 수 제한이 있나요?', faq_a9: '인위적인 제한은 없습니다. 파일은 최대 500 MB이고, 긴 녹음의 안정성을 위해 오디오를 30초 창과 5초 겹침으로 나눠 처리합니다. 실제로 전사할 수 있는 길이는 기기 속도와 메모리에 달려 있으며, CPU의 WebAssembly는 긴 오디오에서 실시간보다 느릴 수 있습니다.',
    faq_q10: '화자를 구분해 주나요?', faq_a10: '아직 아닙니다. 화자 분리는 이번 첫 버전의 범위 밖이라 모델이 누가 말했는지 알지 못합니다. 수동 화자 태깅은 로드맵에 있으며 Pro와 함께 제공될 수 있습니다.',
    faq_q11: '기기에 무엇이 저장되나요?', faq_a11: '브라우저 Cache Storage의 모델 캐시 파일뿐입니다(다음에 모델을 바로 열기 위해). 쿠키, 분석, localStorage, 계정 모두 없습니다.',
    faq_q12: 'WaveOrbit Pro는 무엇인가요?', faq_a12: 'Pro는 무거운 작업을 위한 $9 일회성 평생 라이선스로 예정되어 있습니다: ZIP 다운로드가 있는 배치 큐, 더 정확한 Small 모델, 단어 단위 타임스탬프, DOCX/CSV 내보내기. 아직 판매하지 않으며 무료 도구는 계속 무료·무제한입니다.',
    faq_q13: '어떤 오픈소스로 만들었나요?', faq_a13: '음성 인식은 OpenAI Whisper(MIT), 브라우저 실행은 Hugging Face transformers.js(Apache-2.0)와 ONNX Runtime Web(MIT)을 사용합니다. 자세한 내용은 THIRD_PARTY_LICENSES.md에 있습니다.',
    faq_q14: '전사 결과를 상업적으로 써도 되나요?', faq_a14: '네. 녹음과 전사 결과는 사용자의 것이며 Whisper는 MIT 라이선스입니다. 무료 도구는 상업적 사용에 제한을 두지 않습니다.',
    faq_q15: 'Otter, Notta, TurboScribe, VEED와 어떻게 다른가요?', faq_a15: '그 서비스들은 녹음을 클라우드에 업로드하고 무료 요금제에 제한이 있습니다: Otter는 평생 파일 가져오기 3회·파일당 30분, Notta는 대화당 3분, TurboScribe는 하루 3개·파일당 30분, VEED는 무료 내보내기에 워터마크를 넣습니다. WaveOrbit은 파일·분 제한이 없고, 파일을 업로드하지 않으며, 워터마크를 넣지 않습니다.',
    footer_tagline: '100% 브라우저에서. 업로드·계정·추적 없음.', footer_faq: 'FAQ', footer_about: '소개', footer_privacy: '개인정보', footer_github: 'GitHub',
    fallback_toast: '이 기기에서 WebGPU를 시작하지 못해 WebAssembly로 전환했습니다. 파일을 다시 선택해 주세요.',
  },

  ja: {
    meta_title: 'WaveOrbit — ブラウザだけで動く無料の音声・動画文字起こし（アップロードなし）',
    meta_desc: 'Whisper をブラウザ内で 100% ローカル実行し、音声・動画をテキストと SRT/VTT 字幕に変換。アップロード・登録・分制限・透かしなし。99 言語対応。',
    nav_how: '使い方', nav_why: 'WaveOrbit の理由', nav_pro: 'Pro', nav_faq: 'FAQ', nav_about: '概要', nav_privacy: 'プライバシー', nav_open: 'ファイルを文字起こし', lang_label: '言語', nav_menu: 'メニューを開く',
    hero_eyebrow: '100% オンデバイス Whisper · 何もアップロードされません',
    hero_h1: '音声・動画を<span class="grad">ブラウザでそのまま</span>文字起こし',
    hero_lead: '会議・講義・インタビュー・ボイスメモを、タイムスタンプ付きテキストと SRT/VTT 字幕に。Whisper があなたの端末で動作します — アップロードなし、登録なし、分制限なし、透かしなし。',
    chip_no_upload: 'アップロードなし', chip_langs: '99 言語', chip_subs: 'TXT · SRT · VTT', chip_unlimited: '無料・無制限',
    drop_title: '音声・動画ファイルをここにドロップ',
    drop_sub: 'または端末からファイルを選択 — 音声はブラウザの外に出ません。',
    drop_choose: 'ファイルを選択',
    drop_note: '100% 端末内で処理 · アップロードなし · アカウント不要',
    drop_limit: 'MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV · 最大 500 MB',
    set_model: 'モデル', set_language: '話されている言語', set_task: 'タスク',
    model_tiny: 'Tiny · 高速', model_tiny_sub: 'メモや短いクリップに · 初回のみ約 {mb} MB',
    model_base: 'Base · 高精度', model_base_sub: '訛りや雑音に強い · 初回のみ約 {mb} MB',
    cached: 'キャッシュ済み',
    lang_auto: '自動検出（おすすめ）',
    task_transcribe: '文字起こし · 元の言語のまま', task_translate: '英語に翻訳',
    engine_label: 'エンジン', engine_fast: '高速 — WebGPU による GPU 加速', engine_compat: '互換 — 最新ブラウザで動作',
    step_decode: '音声を 16 kHz モノラルにデコード', step_model: 'Whisper モデルを読み込み中 <small>（初回のみダウンロード、以後キャッシュ）</small>', step_model_cached: 'Whisper モデルを読み込み中 <small>（この端末にキャッシュ済み）</small>', step_detect: '言語を検出中', step_transcribe: '端末内で文字起こし中',
    proc_title: '端末内で文字起こし中…', proc_note: 'すべてブラウザ内で実行されます — 音声はアップロードされません。', cancel: 'キャンセル',
    result_title: '文字起こし完了',
    stat_duration: '長さ', stat_language: '言語', stat_segments: 'セグメント', stat_words: '単語数', stat_model: 'モデル', stat_engine: 'エンジン', stat_time: '時間',
    lang_detected: '{lang}（自動検出）', lang_selected: '{lang}',
    seg_label: 'タイムスタンプ付き文字起こし — 書き出し前に各行を編集できます', seg_placeholder: '文字起こしテキスト',
    btn_txt: 'TXT をダウンロード', btn_srt: 'SRT をダウンロード', btn_vtt: 'VTT をダウンロード', btn_copy: 'テキストをコピー', btn_new: '新しいファイル',
    copied: '文字起こしをクリップボードにコピーしました', copy_failed: 'コピーできませんでした — テキストを選択して手動でコピーしてください', downloaded: '{name} をダウンロードしました',
    err_title: 'このファイルを文字起こしできませんでした',
    err_unsupported: 'このファイル形式には対応していません。MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV を選択してください。',
    err_empty: '空のファイルです。別のファイルを選択してください。',
    err_too_big: '500 MB を超えるファイルです。より小さい、または圧縮された音声ファイルをお試しください。',
    err_decode: '音声をデコードできませんでした。ファイルが破損しているか、ブラウザが読めないコーデックの可能性があります。非常に長い録音は端末のメモリを超えることもあるため、短いクリップでお試しください。',
    err_model: 'Whisper モデルを読み込めませんでした。初回ダウンロードのため接続を確認して再試行してください。',
    err_transcribe: 'この端末で文字起こしに失敗しました。Tiny モデルか短いファイルでお試しください。',
    retry: '再試行', choose_another: '別のファイルを選択',
    how_kicker: '使い方', how_title: '3 ステップで音声から字幕へ', how_lead: 'アカウント不要、アップロード不要、透かしなし。ファイルはこのブラウザタブ内でデコード・文字起こしされます。',
    how1_t: 'ファイルをドロップ', how1_d: 'MP3, WAV, M4A, OGG, WebM, MP4, MOV などの音声・動画を選ぶだけ。音声トラックはブラウザ内で 16 kHz モノラルにデコードされます。',
    how2_t: 'Whisper がローカルで動作', how2_d: 'OpenAI の Whisper モデルが WebGPU（高速）または WebAssembly（互換）で端末上に動作します。モデルは一度だけダウンロード（Tiny で約 45 MB）され、キャッシュされます。',
    how3_t: '編集して書き出し', how3_d: 'タイムスタンプ付きの結果を確認し、行を直してからコピーするか TXT・SRT・VTT でダウンロードします。サーバーには何も送信されません。',
    proof_kicker: 'プライバシーの証拠', proof_title: '自分の目で確認：アップロードは 0', proof_lead: '言葉だけでなく、ブラウザのネットワークタブがすべてのデータの行き先を教えてくれます。',
    proof1_t: '開発者ツール → ネットワークを開く', proof1_d: 'ファイルを選ぶ前に F12（Mac は ⌥⌘I）を押してネットワークタブを開きます。',
    proof2_t: '音声ファイルをドロップ', proof2_d: 'リクエストを見てください。録音はどこにも送信されません。外部ダウンロードは huggingface.co からの Whisper モデルファイル 1 回だけで、ライブラリはこのサイト自体が配信します。',
    proof3_t: 'オフラインで再実行', proof3_d: 'モデルがキャッシュされた後、インターネットを切って別のファイルを文字起こししてください — それでも動きます。処理が端末で行われているからこそです。',
    proof_item_head: 'データ', proof_leave_head: 'どうなるか',
    proof_r1: '音声・動画ファイル', proof_r1v: 'このブラウザタブから出ません',
    proof_r2: '文字起こし結果', proof_r2v: 'メモリ内のみ — ダウンロードを押したときだけファイル保存',
    proof_r3: 'Whisper モデルの重み', proof_r3v: 'huggingface.co から一度ダウンロードしブラウザにキャッシュ（Cache Storage）',
    proof_r4: 'サイトのライブラリ', proof_r4v: 'transformers.js と ONNX Runtime Web — このサイトが配信',
    proof_r5: 'アカウント・Cookie・分析', proof_r5v: 'なし',
    why_kicker: 'WaveOrbit の理由', why_title: 'Otter・Notta・TurboScribe・VEED のプライベートな代替', why_lead: '無料プランはファイル数や分数を制限し、透かしを入れ、録音をクラウドにアップロードします。WaveOrbit はしません。',
    cmp_feature: '無料プラン', cmp_ours: 'WaveOrbit', cmp_otter: 'Otter.ai Basic', cmp_notta: 'Notta 無料', cmp_turbo: 'TurboScribe 無料', cmp_veed: 'VEED 無料',
    cmp_free: 'ファイル・分の制限',
    v_free_ours: '無制限のファイル · 分制限なし',
    v_free_otter: 'ファイル取り込み生涯 3 回 · 1 ファイル 30 分',
    v_free_notta: '1 会話 3 分 · 月 120 分',
    v_free_turbo: '1 日 3 件 · アップロード 30 分、1 回 1 ファイル',
    v_free_veed: '自動字幕 月 10 分',
    cmp_wm: '透かし / 書き出し',
    v_wm_ours: 'なし',
    v_wm_otter: '透かしなし · TXT/MP3 書き出しのみ',
    v_wm_notta: '文字起こしの書き出しがロック',
    v_wm_turbo: '最初の字幕に宣伝文（第三者報告）',
    v_wm_veed: '書き出しに透かし',
    cmp_upload: '録音のアップロード',
    v_up_ours: 'なし — 端末上で実行',
    v_up_otter: 'クラウドにアップロード', v_up_notta: 'クラウドにアップロード', v_up_turbo: 'クラウドにアップロード', v_up_veed: 'クラウドにアップロード',
    cmp_signup: 'アカウント必要',
    v_su_ours: 'いいえ', v_su_otter: 'はい', v_su_notta: 'はい', v_su_turbo: 'はい', v_su_veed: 'はい',
    cmp_price: '有料プラン',
    v_price_ours: '無料 · Pro $9 買い切り（予定）',
    v_price_otter: 'Pro $16.99/月',
    v_price_notta: 'Pro 年払いで $8.17/月から',
    v_price_turbo: 'Unlimited $10/月',
    v_price_veed: 'Creator $25/月',
    cmp_note: '競合の制限は 2026 年 12 月時点の公式料金・ヘルプページに基づくもので、変更される可能性があります。WaveOrbit の無料版には分・ファイルの上限はなく、端末のメモリと速度だけが制限です。',
    why1_t: '何もアップロードされない', why1_d: '録音、文字起こし、ファイル名までこのブラウザタブの中に留まります。このサイトにアップロード用のエンドポイントはありません。',
    why2_t: '分・ファイル制限なし', why2_d: 'Otter の無料プランは生涯 3 回のファイル取り込み、Notta は 1 会話 3 分まで。WaveOrbit に割り当てはなく、端末の速度とメモリだけが上限です。',
    why3_t: 'すぐ使える字幕', why3_d: 'タイムスタンプ付きセグメントを YouTube・Premiere・DaVinci Resolve などの SRT/VTT として書き出し、プレーンな TXT も取得できます。',
    why4_t: '99 言語', why4_d: '韓国語・日本語・中国語・英語・スペイン語・ドイツ語など 99 言語を自動検出。どの言語も英語に翻訳できます。',
    pro_kicker: 'Pro', pro_title: 'WaveOrbit Pro', pro_badge: '近日公開', pro_lead: '作業量の多い方向けの $9 買い切りアップグレード（将来リリース予定）。無料ツールは無料・無制限のままです。',
    pro1: 'バッチキュー：複数ファイルを順番に文字起こしして 1 つの ZIP でダウンロード',
    pro2: '高精度 Small モデル（約 470 MB、ローカルキャッシュ）',
    pro3: 'カラオケ風字幕向けの単語単位タイムスタンプ',
    pro4: 'DOCX・CSV 書き出し',
    pro_note: 'Pro はまだ販売していません。このページに決済リンクはありません。', faq_cta: 'FAQ を読む',
    faq_kicker: 'FAQ', faq_title: 'よくある質問', faq_lead: 'プライバシー、精度、形式、言語について。',
    faq_q1: 'WaveOrbit は本当に無料ですか？', faq_a1: 'はい。音声・動画の文字起こし、テキスト編集、TXT/SRT/VTT 書き出しは無料・無制限で、登録も透かしもありません。すべて端末で処理されるためファイルごとのサーバー費用がありません。',
    faq_q2: '録音はサーバーにアップロードされますか？', faq_a2: 'いいえ。ファイルはこのサイトが配信するオープンソースライブラリ（transformers.js と ONNX Runtime Web）でブラウザタブ内でデコード・文字起こしされます。アップロード用エンドポイントはありません。作業中にネットワークタブを開くと、静的ファイルと huggingface.co から一度だけ取得する Whisper モデル以外は見えません。',
    faq_q3: '対応しているファイル形式は？', faq_a3: 'MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4, MOV（ブラウザがデコードできれば MKV）、最大 500 MB です。動画は音声トラックを自動抽出し、Whisper 用に 16 kHz モノラルへデコードします。',
    faq_q4: '対応言語は？', faq_a4: 'Whisper は韓国語・日本語・中国語・英語・スペイン語・ドイツ語・フランス語・ポルトガル語・ヒンディー語など 99 言語を理解します。言語は自動検出のままでも、話されている言語を選んでもよく、選ぶと精度が上がります。どの言語も英語に翻訳するオプションもあります。',
    faq_q5: '文字起こしの精度は？', faq_a5: 'Whisper Tiny は速く、はっきりした音声でよく動作します。Base は訛り・雑音・専門語で明らかに優れています。きれいな日本語や英語の音声はほぼ正確に書き起こせますが、音声認識は完璧ではないので名前・数字・重要な文は確認してください。高精度な Small モデルは Pro 向けに予定されています。',
    faq_q6: 'SRT・VTT 字幕はどうやって取得しますか？', faq_a6: '結果はすべてタイムスタンプ付きセグメントです。各行を編集してから SRT をダウンロード、VTT をダウンロード、TXT をダウンロードを押してください。SRT と VTT は YouTube、Premiere、DaVinci Resolve など多くのプレーヤー・編集ソフトの標準時間形式です。',
    faq_q7: '初回だけ遅いのはなぜですか？', faq_a7: '初めて使うモデルは、ブラウザが huggingface.co から Whisper の重みをダウンロードしてキャッシュします（WebAssembly で Tiny 約 45 MB、Base 約 81 MB。WebGPU は fp32 + q4 の重みで約 124 MB / 210 MB）。次回からはキャッシュから読み込むのでダウンロード不要です。',
    faq_q8: 'オフラインやスマホでも使えますか？', faq_a8: 'ページとモデルがキャッシュされた後は、ネット接続なしでも動作します。スマホ・タブレットでも短いクリップなら文字起こしできますが、遅くメモリも少なめです — 長い録音には WebGPU の使えるデスクトップブラウザをおすすめします。WebGPU が使えない、または遅い端末では、URL に ?device=wasm を付けると WebAssembly で実行できます。',
    faq_q9: '長さや分の制限はありますか？', faq_a9: '人為的な上限はありません。ファイルは最大 500 MB、長い録音の安定のため音声は 30 秒の窓と 5 秒の重複で処理します。実際に書き起こせる長さは端末の速度とメモリ次第で、CPU の WebAssembly は長い音声では実時間より遅くなることがあります。',
    faq_q10: '話者を区別できますか？', faq_a10: 'まだできません。話者分離はこの初版の範囲外で、モデルは誰が話したかわかりません。手動の話者タグ付けはロードマップにあり、Pro とともに提供される可能性があります。',
    faq_q11: '端末に何が保存されますか？', faq_a11: 'ブラウザの Cache Storage にモデルのキャッシュファイルだけです（次回すぐ開くため）。Cookie、分析、localStorage、アカウントはありません。',
    faq_q12: 'WaveOrbit Pro とは？', faq_a12: 'Pro は作業量の多い方向けの $9 買い切り永久ライセンス（予定）です：ZIP ダウンロード付きのバッチキュー、高精度 Small モデル、単語単位タイムスタンプ、DOCX/CSV 書き出し。まだ販売しておらず、無料ツールは無料・無制限のままです。',
    faq_q13: 'どんなオープンソースで動いていますか？', faq_a13: '音声認識は OpenAI Whisper（MIT）、ブラウザでの実行は Hugging Face transformers.js（Apache-2.0）と ONNX Runtime Web（MIT）です。詳細は THIRD_PARTY_LICENSES.md にあります。',
    faq_q14: '結果を商用利用してもよいですか？', faq_a14: 'はい。録音と文字起こしはあなたのもので、Whisper は MIT ライセンスです。無料ツールは商用利用に制限を設けていません。',
    faq_q15: 'Otter・Notta・TurboScribe・VEED との違いは？', faq_a15: 'それらは録音をクラウドにアップロードし、無料プランに制限があります：Otter は生涯 3 回のファイル取り込みと 1 ファイル 30 分、Notta は 1 会話 3 分、TurboScribe は 1 日 3 件と 1 ファイル 30 分、VEED は無料書き出しに透かしを入れます。WaveOrbit はファイル・分の上限がなく、アップロードも透かしもありません。',
    footer_tagline: '100% ブラウザ内で。アップロード・アカウント・追跡なし。', footer_faq: 'FAQ', footer_about: '概要', footer_privacy: 'プライバシー', footer_github: 'GitHub',
    fallback_toast: 'この端末では WebGPU を起動できなかったため、WebAssembly に切り替えました。もう一度ファイルを選択してください。',
  },

  es: {
    meta_title: 'WaveOrbit — Transcripción local gratuita de audio y vídeo en tu navegador (sin subidas)',
    meta_desc: 'Transcribe audio y vídeo a texto y subtítulos SRT/VTT con Whisper ejecutándose 100% en tu navegador. Sin subidas, sin registro, sin límite de minutos, sin marca de agua. 99 idiomas.',
    nav_how: 'Cómo funciona', nav_why: 'Por qué WaveOrbit', nav_pro: 'Pro', nav_faq: 'FAQ', nav_about: 'Acerca de', nav_privacy: 'Privacidad', nav_open: 'Transcribir un archivo', lang_label: 'Idioma', nav_menu: 'Abrir menú',
    hero_eyebrow: 'Whisper 100% en tu dispositivo · No se sube nada',
    hero_h1: 'Transcribe audio y vídeo <span class="grad">directamente en tu navegador</span>',
    hero_lead: 'Convierte reuniones, clases, entrevistas y notas de voz en texto con marcas de tiempo y subtítulos SRT/VTT. Whisper se ejecuta en tu dispositivo: sin subidas, sin registro, sin límites de minutos, sin marca de agua.',
    chip_no_upload: 'Sin subidas', chip_langs: '99 idiomas', chip_subs: 'TXT · SRT · VTT', chip_unlimited: 'Gratis e ilimitado',
    drop_title: 'Suelta aquí un archivo de audio o vídeo',
    drop_sub: 'o elige un archivo de tu dispositivo — el audio nunca sale de tu navegador.',
    drop_choose: 'Elegir archivo',
    drop_note: '100% procesado en tu dispositivo · Sin subidas · Sin cuenta',
    drop_limit: 'MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV · hasta 500 MB',
    set_model: 'Modelo', set_language: 'Idioma hablado', set_task: 'Tarea',
    model_tiny: 'Tiny · rápido', model_tiny_sub: 'Notas y clips cortos · ~{mb} MB una sola vez',
    model_base: 'Base · más preciso', model_base_sub: 'Acentos y ruido · ~{mb} MB una sola vez',
    cached: 'En caché',
    lang_auto: 'Detectar automáticamente (recomendado)',
    task_transcribe: 'Transcribir · idioma original', task_translate: 'Traducir al inglés',
    engine_label: 'Motor', engine_fast: 'rápido — aceleración GPU con WebGPU', engine_compat: 'compatible — funciona en cualquier navegador moderno',
    step_decode: 'Decodificando audio a 16 kHz mono', step_model: 'Cargando el modelo Whisper <small>(descarga única, luego en caché)</small>', step_model_cached: 'Cargando el modelo Whisper <small>(en caché en este dispositivo)</small>', step_detect: 'Detectando el idioma hablado', step_transcribe: 'Transcribiendo el habla en tu dispositivo',
    proc_title: 'Transcribiendo en tu dispositivo…', proc_note: 'Todo se ejecuta dentro de tu navegador — tu audio nunca se sube.', cancel: 'Cancelar',
    result_title: 'Transcripción completada',
    stat_duration: 'Duración', stat_language: 'Idioma', stat_segments: 'Segmentos', stat_words: 'Palabras', stat_model: 'Modelo', stat_engine: 'Motor', stat_time: 'Tiempo',
    lang_detected: '{lang} (detectado automáticamente)', lang_selected: '{lang}',
    seg_label: 'Transcripción con marcas de tiempo — edita cualquier línea antes de exportar', seg_placeholder: 'Texto de la transcripción',
    btn_txt: 'Descargar TXT', btn_srt: 'Descargar SRT', btn_vtt: 'Descargar VTT', btn_copy: 'Copiar texto', btn_new: 'Nuevo archivo',
    copied: 'Transcripción copiada al portapapeles', copy_failed: 'No se pudo copiar — selecciona el texto y cópialo manualmente', downloaded: 'Se descargó {name}',
    err_title: 'No se pudo transcribir este archivo',
    err_unsupported: 'Ese tipo de archivo no es compatible. Elige MP3, WAV, M4A, OGG, FLAC, WebM, MP4 o MOV.',
    err_empty: 'El archivo está vacío. Elige otro archivo.',
    err_too_big: 'Este archivo supera los 500 MB. Prueba con un archivo de audio más pequeño o comprimido.',
    err_decode: 'No se pudo decodificar este audio. El archivo puede estar dañado o usar un códec que tu navegador no puede leer. Las grabaciones muy largas también pueden superar la memoria de tu dispositivo: prueba con un clip más corto.',
    err_model: 'No se pudo cargar el modelo Whisper. Comprueba tu conexión para la descarga única e inténtalo de nuevo.',
    err_transcribe: 'La transcripción falló en este dispositivo. Prueba el modelo Tiny o un archivo más corto.',
    retry: 'Reintentar', choose_another: 'Elegir otro archivo',
    how_kicker: 'Cómo funciona', how_title: 'Del audio a los subtítulos en tres pasos', how_lead: 'Sin cuenta, sin subidas, sin marca de agua. Tu archivo se decodifica y transcribe por completo dentro de esta pestaña del navegador.',
    how1_t: 'Suelta un archivo', how1_d: 'Elige cualquier audio o vídeo: MP3, WAV, M4A, OGG, WebM, MP4 o MOV. La pista de audio se decodifica a 16 kHz mono aquí mismo, en tu navegador.',
    how2_t: 'Whisper se ejecuta en local', how2_d: 'El modelo Whisper de OpenAI se ejecuta en tu dispositivo con WebGPU (rápido) o WebAssembly (respaldo). El modelo se descarga una vez (unos 45 MB para Tiny) y queda en caché para futuras visitas.',
    how3_t: 'Edita y exporta', how3_d: 'Revisa la transcripción con marcas de tiempo, corrige cualquier línea y cópiala o descarga TXT, SRT o VTT. Nada se envía nunca a un servidor.',
    proof_kicker: 'Prueba de privacidad', proof_title: 'Compruébalo tú mismo: cero subidas', proof_lead: 'No tienes que fiarte de nuestra palabra: la pestaña Red de tu navegador muestra exactamente adónde va cada byte.',
    proof1_t: 'Abre DevTools → Red', proof1_d: 'Pulsa F12 (o ⌥⌘I en Mac) y abre la pestaña Red antes de elegir un archivo.',
    proof2_t: 'Suelta tu archivo de audio', proof2_d: 'Observa las peticiones. Tu grabación nunca se envía a ningún sitio: las únicas descargas externas son los archivos del modelo Whisper desde huggingface.co, una sola vez. Las bibliotecas las sirve este mismo sitio.',
    proof3_t: 'Desconéctate y repite', proof3_d: 'Cuando el modelo esté en caché, desconéctate de internet y transcribe otro archivo: sigue funcionando. Solo es posible porque el procesamiento ocurre en tu dispositivo.',
    proof_item_head: 'Dato', proof_leave_head: 'Qué pasa con él',
    proof_r1: 'Tu archivo de audio / vídeo', proof_r1v: 'Nunca sale de esta pestaña',
    proof_r2: 'Tu transcripción', proof_r2v: 'Permanece en memoria — solo se guarda en un archivo cuando pulsas descargar',
    proof_r3: 'Pesos del modelo Whisper', proof_r3v: 'Se descargan una vez desde huggingface.co y quedan en caché en tu navegador (Cache Storage)',
    proof_r4: 'Bibliotecas del sitio', proof_r4v: 'transformers.js y ONNX Runtime Web, servidas por este sitio',
    proof_r5: 'Cuentas, cookies, analítica', proof_r5v: 'Ninguna',
    why_kicker: 'Por qué WaveOrbit', why_title: 'La alternativa privada a Otter, Notta, TurboScribe y VEED', why_lead: 'Sus planes gratuitos limitan archivos o minutos, añaden marcas de agua y suben tu grabación a su nube. WaveOrbit no lo hace.',
    cmp_feature: 'Plan gratuito', cmp_ours: 'WaveOrbit', cmp_otter: 'Otter.ai Basic', cmp_notta: 'Notta gratis', cmp_turbo: 'TurboScribe gratis', cmp_veed: 'VEED gratis',
    cmp_free: 'Límites de archivos y minutos',
    v_free_ours: 'Archivos ilimitados · sin tope de minutos',
    v_free_otter: '3 importaciones de archivo de por vida · 30 min por archivo',
    v_free_notta: '3 min por conversación · 120 min al mes',
    v_free_turbo: '3 transcripciones al día · subidas de 30 min, una a la vez',
    v_free_veed: '10 min de subtítulos automáticos al mes',
    cmp_wm: 'Marca de agua / exportación',
    v_wm_ours: 'Ninguna',
    v_wm_otter: 'Sin marca de agua · solo exportación TXT/MP3',
    v_wm_notta: 'Exportación bloqueada',
    v_wm_turbo: 'Línea promocional en el primer subtítulo (según terceros)',
    v_wm_veed: 'Marca de agua en las exportaciones',
    cmp_upload: 'Subida de la grabación',
    v_up_ours: 'No — se ejecuta en tu dispositivo',
    v_up_otter: 'Se sube a la nube', v_up_notta: 'Se sube a la nube', v_up_turbo: 'Se sube a la nube', v_up_veed: 'Se sube a la nube',
    cmp_signup: 'Requiere cuenta',
    v_su_ours: 'No', v_su_otter: 'Sí', v_su_notta: 'Sí', v_su_turbo: 'Sí', v_su_veed: 'Sí',
    cmp_price: 'Plan de pago',
    v_price_ours: 'Gratis · Pro $9 una vez (planificado)',
    v_price_otter: 'Pro $16.99/mes',
    v_price_notta: 'Pro desde $8.17/mes con pago anual',
    v_price_turbo: 'Unlimited $10/mes',
    v_price_veed: 'Creator $25/mes',
    cmp_note: 'Los límites de la competencia provienen de sus páginas públicas de precios y ayuda, comprobadas en diciembre de 2026, y pueden cambiar. El nivel gratuito de WaveOrbit no tiene tope de minutos ni de archivos; solo lo limitan la memoria y la velocidad de tu dispositivo.',
    why1_t: 'Nada se sube', why1_d: 'Tu grabación, la transcripción e incluso el nombre del archivo se quedan dentro de esta pestaña. Este sitio no tiene ningún punto de subida.',
    why2_t: 'Sin límite de minutos ni archivos', why2_d: 'El plan gratuito de Otter permite 3 importaciones de archivo en total y Notta limita cada conversación a 3 minutos. WaveOrbit no tiene cuota: solo la velocidad y la memoria de tu dispositivo.',
    why3_t: 'Subtítulos listos para usar', why3_d: 'Los segmentos con marcas de tiempo se exportan a SRT y VTT para YouTube, Premiere, DaVinci Resolve o cualquier reproductor, además de un TXT plano.',
    why4_t: '99 idiomas', why4_d: 'Coreano, japonés, chino, inglés, español, alemán y más de 90 idiomas, detectados automáticamente, con opción de traducir cualquier idioma al inglés.',
    pro_kicker: 'Pro', pro_title: 'WaveOrbit Pro', pro_badge: 'Próximamente', pro_lead: 'Una mejora de pago único de $9 para flujos de trabajo intensos, planificada para una versión futura. La herramienta gratuita sigue siendo gratis e ilimitada.',
    pro1: 'Cola por lotes: transcribe varios archivos seguidos y descárgalos en un ZIP',
    pro2: 'Modelo Small de alta precisión (unos 470 MB, en caché local)',
    pro3: 'Marcas de tiempo por palabra para subtítulos tipo karaoke',
    pro4: 'Exportación a DOCX y CSV',
    pro_note: 'Pro aún no está a la venta. En esta página no hay enlace de pago.', faq_cta: 'Leer las preguntas frecuentes',
    faq_kicker: 'FAQ', faq_title: 'Preguntas frecuentes', faq_lead: 'Todo sobre privacidad, precisión, formatos e idiomas.',
    faq_q1: '¿WaveOrbit es realmente gratis?', faq_a1: 'Sí. Transcribir audio y vídeo, editar el texto y exportar TXT, SRT o VTT es gratis e ilimitado, sin registro y sin marca de agua. Todo se ejecuta en tu dispositivo, así que no hay coste de servidor por archivo.',
    faq_q2: '¿Se suben mis grabaciones a un servidor?', faq_a2: 'No. Tu archivo se decodifica y transcribe por completo dentro de la pestaña del navegador con bibliotecas de código abierto servidas por este sitio (transformers.js y ONNX Runtime Web). No hay punto de subida: abre la pestaña Red mientras trabajas y solo verás archivos estáticos y, una vez, el modelo Whisper desde huggingface.co.',
    faq_q3: '¿Qué formatos de archivo admite?', faq_a3: 'MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4 y MOV (y MKV si tu navegador puede decodificarlo), hasta 500 MB. En los vídeos, la pista de audio se extrae automáticamente y se decodifica a 16 kHz mono para Whisper.',
    faq_q4: '¿Qué idiomas son compatibles?', faq_a4: 'Whisper entiende 99 idiomas, incluidos coreano, japonés, chino, inglés, español, alemán, francés, portugués e hindi. Deja el idioma en Detección automática o elige el idioma hablado para mayor precisión. También puedes elegir Traducir al inglés para obtener una transcripción en inglés desde cualquier idioma.',
    faq_q5: '¿Qué precisión tiene la transcripción?', faq_a5: 'Whisper Tiny es rápido y funciona bien con voz clara; Base mejora notablemente con acentos, ruido y términos técnicos. La voz clara en inglés o español suele transcribirse casi a la perfección, pero ningún reconocedor es infalible: revisa nombres, números y frases importantes antes de publicar. Un modelo Small más preciso está planificado para Pro.',
    faq_q6: '¿Cómo obtengo subtítulos SRT o VTT?', faq_a6: 'Cada resultado se compone de segmentos con marcas de tiempo. Edita cualquier línea y pulsa Descargar SRT, Descargar VTT o Descargar TXT. SRT y VTT usan el formato de tiempo estándar que aceptan YouTube, Premiere, DaVinci Resolve y la mayoría de reproductores y editores.',
    faq_q7: '¿Por qué la primera ejecución es más lenta?', faq_a7: 'La primera vez que usas un modelo, tu navegador descarga los pesos de Whisper desde huggingface.co (unos 45 MB para Tiny u 81 MB para Base en WebAssembly; unos 124 MB o 210 MB con los pesos fp32 + q4 de WebGPU) y los guarda en caché. Las siguientes ejecuciones cargan desde la caché, sin descarga.',
    faq_q8: '¿Funciona sin conexión y en móviles?', faq_a8: 'Una vez que la página y el modelo están en caché, todo funciona sin conexión a internet. Los móviles y tabletas también pueden transcribir clips cortos, pero son más lentos y tienen menos memoria: se recomienda un navegador de escritorio con WebGPU para grabaciones largas. Si WebGPU no está disponible o es lento en tu equipo, añade ?device=wasm a la URL para usar WebAssembly.',
    faq_q9: '¿Hay límite de duración o de minutos?', faq_a9: 'No hay límite artificial. Los archivos pueden pesar hasta 500 MB y el audio se procesa en ventanas de 30 segundos con 5 segundos de solapamiento para mantener estables las grabaciones largas. La duración real que puedes transcribir depende de la velocidad y la memoria de tu dispositivo; WebAssembly en CPU puede ser más lento que el tiempo real en audio largo.',
    faq_q10: '¿Puede distinguir entre varios hablantes?', faq_a10: 'Todavía no. La diarización de hablantes queda fuera de esta primera versión: el modelo no sabe quién dijo qué. El etiquetado manual de hablantes está en la hoja de ruta y podría llegar con Pro.',
    faq_q11: '¿Qué se guarda en mi dispositivo?', faq_a11: 'Solo la caché de los archivos del modelo en Cache Storage de tu navegador, para que el modelo se abra al instante la próxima vez. No hay cookies, ni analítica, ni entradas en localStorage, ni cuenta.',
    faq_q12: '¿Qué es WaveOrbit Pro?', faq_a12: 'Pro es una licencia vitalicia de pago único de $9, planificada para flujos intensos: cola por lotes con descarga ZIP, el modelo Small de mayor precisión, marcas de tiempo por palabra y exportación a DOCX/CSV. Aún no está a la venta; la herramienta gratuita sigue siendo gratis e ilimitada.',
    faq_q13: '¿Qué proyectos de código abierto hacen funcionar WaveOrbit?', faq_a13: 'OpenAI Whisper (MIT) para el reconocimiento de voz, Hugging Face transformers.js (Apache-2.0) y ONNX Runtime Web (MIT) para ejecutarlo en el navegador. Todos los detalles están en THIRD_PARTY_LICENSES.md.',
    faq_q14: '¿Puedo usar las transcripciones comercialmente?', faq_a14: 'Sí. Tus grabaciones y transcripciones son tuyas y Whisper se publica bajo licencia MIT. La herramienta gratuita no pone restricciones al uso comercial.',
    faq_q15: '¿Cómo se compara WaveOrbit con Otter, Notta, TurboScribe y VEED?', faq_a15: 'Esos servicios suben tu grabación a su nube y sus planes gratuitos tienen límites: Otter da 3 importaciones de archivo de por vida y archivos de 30 minutos, Notta limita las conversaciones a 3 minutos, TurboScribe a 3 archivos al día y 30 minutos por archivo, y VEED pone marca de agua en las exportaciones gratuitas. WaveOrbit no tiene tope de archivos ni de minutos, nunca sube tu archivo y no añade marca de agua.',
    footer_tagline: '100% en tu navegador. Sin subidas, sin cuentas, sin rastreo.', footer_faq: 'FAQ', footer_about: 'Acerca de', footer_privacy: 'Privacidad', footer_github: 'GitHub',
    fallback_toast: 'WebGPU no pudo iniciarse en este dispositivo, así que WaveOrbit cambió a WebAssembly. Vuelve a elegir tu archivo.',
  },

  de: {
    meta_title: 'WaveOrbit — Kostenlose lokale Audio- & Video-Transkription im Browser (kein Upload)',
    meta_desc: 'Transkribiere Audio und Video mit Whisper zu Text und SRT/VTT-Untertiteln — 100 % im Browser. Kein Upload, keine Anmeldung, kein Minutenlimit, kein Wasserzeichen. 99 Sprachen.',
    nav_how: 'So funktioniert’s', nav_why: 'Warum WaveOrbit', nav_pro: 'Pro', nav_faq: 'FAQ', nav_about: 'Über', nav_privacy: 'Datenschutz', nav_open: 'Datei transkribieren', lang_label: 'Sprache', nav_menu: 'Menü öffnen',
    hero_eyebrow: 'Whisper 100 % auf deinem Gerät · Nichts wird hochgeladen',
    hero_h1: 'Audio & Video <span class="grad">direkt im Browser</span> transkribieren',
    hero_lead: 'Verwandle Meetings, Vorlesungen, Interviews und Sprachnotizen in Text mit Zeitstempeln und SRT/VTT-Untertitel. Whisper läuft auf deinem Gerät — kein Upload, keine Anmeldung, kein Minutenlimit, kein Wasserzeichen.',
    chip_no_upload: 'Kein Upload', chip_langs: '99 Sprachen', chip_subs: 'TXT · SRT · VTT', chip_unlimited: 'Kostenlos & unbegrenzt',
    drop_title: 'Audio- oder Videodatei hier ablegen',
    drop_sub: 'oder eine Datei von deinem Gerät wählen — das Audio verlässt deinen Browser nie.',
    drop_choose: 'Datei wählen',
    drop_note: '100 % auf deinem Gerät verarbeitet · Kein Upload · Kein Konto',
    drop_limit: 'MP3, WAV, M4A, OGG, FLAC, WebM, MP4, MOV · bis 500 MB',
    set_model: 'Modell', set_language: 'Gesprochene Sprache', set_task: 'Aufgabe',
    model_tiny: 'Tiny · schnell', model_tiny_sub: 'Notizen & kurze Clips · ~{mb} MB einmalig',
    model_base: 'Base · genauer', model_base_sub: 'Akzente & Rauschen · ~{mb} MB einmalig',
    cached: 'Im Cache',
    lang_auto: 'Automatisch erkennen (empfohlen)',
    task_transcribe: 'Transkribieren · Originalsprache', task_translate: 'Ins Englische übersetzen',
    engine_label: 'Engine', engine_fast: 'schnell — GPU-Beschleunigung über WebGPU', engine_compat: 'kompatibel — läuft in jedem modernen Browser',
    step_decode: 'Audio wird in 16-kHz-Mono dekodiert', step_model: 'Whisper-Modell wird geladen <small>(einmaliger Download, danach im Cache)</small>', step_model_cached: 'Whisper-Modell wird geladen <small>(auf diesem Gerät im Cache)</small>', step_detect: 'Gesprochene Sprache wird erkannt', step_transcribe: 'Sprache wird auf deinem Gerät transkribiert',
    proc_title: 'Transkription auf deinem Gerät…', proc_note: 'Alles läuft in deinem Browser — dein Audio wird niemals hochgeladen.', cancel: 'Abbrechen',
    result_title: 'Transkription abgeschlossen',
    stat_duration: 'Dauer', stat_language: 'Sprache', stat_segments: 'Segmente', stat_words: 'Wörter', stat_model: 'Modell', stat_engine: 'Engine', stat_time: 'Zeit',
    lang_detected: '{lang} (automatisch erkannt)', lang_selected: '{lang}',
    seg_label: 'Transkript mit Zeitstempeln — bearbeite jede Zeile vor dem Export', seg_placeholder: 'Transkripttext',
    btn_txt: 'TXT herunterladen', btn_srt: 'SRT herunterladen', btn_vtt: 'VTT herunterladen', btn_copy: 'Text kopieren', btn_new: 'Neue Datei',
    copied: 'Transkript in die Zwischenablage kopiert', copy_failed: 'Kopieren fehlgeschlagen — markiere den Text und kopiere ihn manuell', downloaded: '{name} heruntergeladen',
    err_title: 'Diese Datei konnte nicht transkribiert werden',
    err_unsupported: 'Dieser Dateityp wird nicht unterstützt. Wähle MP3, WAV, M4A, OGG, FLAC, WebM, MP4 oder MOV.',
    err_empty: 'Die Datei ist leer. Bitte wähle eine andere Datei.',
    err_too_big: 'Diese Datei ist größer als 500 MB. Versuche eine kleinere oder komprimierte Audiodatei.',
    err_decode: 'Dieses Audio konnte nicht dekodiert werden. Die Datei ist vielleicht beschädigt oder nutzt einen Codec, den dein Browser nicht lesen kann. Sehr lange Aufnahmen können auch den Arbeitsspeicher deines Geräts übersteigen — versuche es mit einem kürzeren Ausschnitt.',
    err_model: 'Das Whisper-Modell konnte nicht geladen werden. Prüfe deine Verbindung für den einmaligen Download und versuche es erneut.',
    err_transcribe: 'Die Transkription ist auf diesem Gerät fehlgeschlagen. Versuche das Tiny-Modell oder eine kürzere Datei.',
    retry: 'Erneut versuchen', choose_another: 'Andere Datei wählen',
    how_kicker: 'So funktioniert’s', how_title: 'In drei Schritten von Audio zu Untertiteln', how_lead: 'Kein Konto, kein Upload, kein Wasserzeichen. Deine Datei wird vollständig in diesem Browser-Tab dekodiert und transkribiert.',
    how1_t: 'Datei ablegen', how1_d: 'Wähle eine beliebige Audio- oder Videodatei — MP3, WAV, M4A, OGG, WebM, MP4 oder MOV. Die Tonspur wird direkt hier im Browser in 16-kHz-Mono dekodiert.',
    how2_t: 'Whisper läuft lokal', how2_d: 'OpenAIs Whisper-Modell läuft auf deinem Gerät mit WebGPU (schnell) oder WebAssembly (Fallback). Das Modell wird einmal heruntergeladen (ca. 45 MB für Tiny) und für spätere Besuche zwischengespeichert.',
    how3_t: 'Bearbeiten & exportieren', how3_d: 'Prüfe das Transkript mit Zeitstempeln, korrigiere Zeilen und kopiere es oder lade TXT-, SRT- oder VTT-Dateien herunter. Nichts wird je an einen Server gesendet.',
    proof_kicker: 'Datenschutz-Nachweis', proof_title: 'Überzeuge dich selbst: null Uploads', proof_lead: 'Du musst uns nicht glauben — der Netzwerk-Tab deines Browsers zeigt genau, wohin jedes Byte geht.',
    proof1_t: 'DevTools → Netzwerk öffnen', proof1_d: 'Drücke F12 (oder ⌥⌘I auf dem Mac) und öffne den Netzwerk-Tab, bevor du eine Datei wählst.',
    proof2_t: 'Audiodatei ablegen', proof2_d: 'Beobachte die Anfragen. Deine Aufnahme wird nirgendwohin gesendet: Die einzigen externen Downloads sind die Whisper-Modelldateien von huggingface.co, einmalig. Die Bibliotheken werden von dieser Seite selbst ausgeliefert.',
    proof3_t: 'Offline gehen und erneut starten', proof3_d: 'Sobald das Modell im Cache ist, trenne die Internetverbindung und transkribiere eine weitere Datei — es funktioniert weiterhin. Das ist nur möglich, weil die Verarbeitung auf deinem Gerät stattfindet.',
    proof_item_head: 'Daten', proof_leave_head: 'Was damit passiert',
    proof_r1: 'Deine Audio-/Videodatei', proof_r1v: 'Verlässt diesen Browser-Tab nie',
    proof_r2: 'Dein Transkript', proof_r2v: 'Bleibt im Speicher — wird nur gespeichert, wenn du auf Herunterladen klickst',
    proof_r3: 'Whisper-Modellgewichte', proof_r3v: 'Einmalig von huggingface.co geladen und im Browser gespeichert (Cache Storage)',
    proof_r4: 'Website-Bibliotheken', proof_r4v: 'transformers.js und ONNX Runtime Web, von dieser Seite ausgeliefert',
    proof_r5: 'Konten, Cookies, Analyse', proof_r5v: 'Keine',
    why_kicker: 'Warum WaveOrbit', why_title: 'Die private Alternative zu Otter, Notta, TurboScribe & VEED', why_lead: 'Deren kostenlose Tarife begrenzen Dateien oder Minuten, fügen Wasserzeichen hinzu — und laden deine Aufnahme in ihre Cloud. WaveOrbit nicht.',
    cmp_feature: 'Kostenloser Tarif', cmp_ours: 'WaveOrbit', cmp_otter: 'Otter.ai Basic', cmp_notta: 'Notta Free', cmp_turbo: 'TurboScribe Free', cmp_veed: 'VEED Free',
    cmp_free: 'Datei- und Minutenlimits',
    v_free_ours: 'Unbegrenzt Dateien · kein Minutenlimit',
    v_free_otter: '3 Datei-Importe insgesamt · 30 Min. pro Datei',
    v_free_notta: '3 Min. pro Gespräch · 120 Min./Monat',
    v_free_turbo: '3 Transkripte/Tag · 30-Min.-Uploads, eins nach dem anderen',
    v_free_veed: '10 Min. automatische Untertitel/Monat',
    cmp_wm: 'Wasserzeichen / Export',
    v_wm_ours: 'Keine',
    v_wm_otter: 'Kein Wasserzeichen · nur TXT/MP3-Export',
    v_wm_notta: 'Transkript-Export gesperrt',
    v_wm_turbo: 'Werbeline im ersten Untertitel (laut Drittquellen)',
    v_wm_veed: 'Wasserzeichen bei Exporten',
    cmp_upload: 'Upload der Aufnahme',
    v_up_ours: 'Nein — läuft auf deinem Gerät',
    v_up_otter: 'Wird in die Cloud hochgeladen', v_up_notta: 'Wird in die Cloud hochgeladen', v_up_turbo: 'Wird in die Cloud hochgeladen', v_up_veed: 'Wird in die Cloud hochgeladen',
    cmp_signup: 'Konto erforderlich',
    v_su_ours: 'Nein', v_su_otter: 'Ja', v_su_notta: 'Ja', v_su_turbo: 'Ja', v_su_veed: 'Ja',
    cmp_price: 'Bezahltarif',
    v_price_ours: 'Kostenlos · Pro 9 $ einmalig (geplant)',
    v_price_otter: 'Pro 16,99 $/Monat',
    v_price_notta: 'Pro ab 8,17 $/Monat bei Jahreszahlung',
    v_price_turbo: 'Unlimited 10 $/Monat',
    v_price_veed: 'Creator 25 $/Monat',
    cmp_note: 'Die Limits der Wettbewerber stammen aus deren öffentlichen Preis- und Hilfeseiten (Stand Dezember 2026) und können sich ändern. WaveOrbits kostenloser Tarif hat kein Minuten- oder Dateilimit; nur Speicher und Tempo deines Geräts begrenzen ihn.',
    why1_t: 'Nichts wird hochgeladen', why1_d: 'Aufnahme, Transkript und sogar der Dateiname bleiben in diesem Browser-Tab. Diese Seite hat keinen Upload-Endpunkt.',
    why2_t: 'Keine Minuten- oder Dateilimits', why2_d: 'Otters kostenloser Tarif erlaubt 3 Datei-Importe insgesamt, Notta begrenzt jedes Gespräch auf 3 Minuten. WaveOrbit hat kein Kontingent — nur Tempo und Speicher deines Geräts.',
    why3_t: 'Untertitel sofort nutzbar', why3_d: 'Segmente mit Zeitstempeln lassen sich als SRT und VTT für YouTube, Premiere, DaVinci Resolve oder jeden Player exportieren — plus ein einfaches TXT-Transkript.',
    why4_t: '99 Sprachen', why4_d: 'Koreanisch, Japanisch, Chinesisch, Englisch, Spanisch, Deutsch und über 90 weitere, automatisch erkannt — mit Option, jede Sprache ins Englische zu übersetzen.',
    pro_kicker: 'Pro', pro_title: 'WaveOrbit Pro', pro_badge: 'Demnächst', pro_lead: 'Ein einmaliges 9-$-Upgrade für intensive Workflows — für eine spätere Version geplant. Das kostenlose Tool bleibt kostenlos und unbegrenzt.',
    pro1: 'Batch-Warteschlange: mehrere Dateien nacheinander transkribieren und als ein ZIP herunterladen',
    pro2: 'Hochpräzises Small-Modell (ca. 470 MB, lokal zwischengespeichert)',
    pro3: 'Zeitstempel pro Wort für Karaoke-Untertitel',
    pro4: 'DOCX- und CSV-Export',
    pro_note: 'Pro ist noch nicht im Verkauf. Auf dieser Seite gibt es keinen Bezahllink.', faq_cta: 'FAQ lesen',
    faq_kicker: 'FAQ', faq_title: 'Häufige Fragen', faq_lead: 'Alles zu Datenschutz, Genauigkeit, Formaten und Sprachen.',
    faq_q1: 'Ist WaveOrbit wirklich kostenlos?', faq_a1: 'Ja. Audio und Video transkribieren, den Text bearbeiten und TXT, SRT oder VTT exportieren ist kostenlos und unbegrenzt, ohne Anmeldung und ohne Wasserzeichen. Alles läuft auf deinem Gerät, daher gibt es keine Serverkosten pro Datei.',
    faq_q2: 'Werden meine Aufnahmen auf einen Server hochgeladen?', faq_a2: 'Nein. Deine Datei wird vollständig im Browser-Tab dekodiert und transkribiert, mit Open-Source-Bibliotheken, die diese Seite ausliefert (transformers.js und ONNX Runtime Web). Es gibt keinen Upload-Endpunkt — öffne während der Arbeit den Netzwerk-Tab und du siehst nur statische Dateien und einmalig das Whisper-Modell von huggingface.co.',
    faq_q3: 'Welche Dateiformate werden unterstützt?', faq_a3: 'MP3, WAV, M4A, OGG/Opus, FLAC, WebM, MP4 und MOV (sowie MKV, wenn dein Browser es dekodieren kann), bis 500 MB. Bei Videos wird die Tonspur automatisch extrahiert und für Whisper in 16-kHz-Mono dekodiert.',
    faq_q4: 'Welche Sprachen werden unterstützt?', faq_a4: 'Whisper versteht 99 Sprachen, darunter Koreanisch, Japanisch, Chinesisch, Englisch, Spanisch, Deutsch, Französisch, Portugiesisch und Hindi. Lass die Sprache auf Automatisch erkennen oder wähle die gesprochene Sprache selbst für die beste Genauigkeit. Mit Ins Englische übersetzen erhältst du aus jeder Sprache ein englisches Transkript.',
    faq_q5: 'Wie genau ist die Transkription?', faq_a5: 'Whisper Tiny ist schnell und funktioniert gut bei klarer Sprache; Base ist deutlich besser bei Akzenten, Rauschen und Fachbegriffen. Klare englische oder deutsche Sprache wird meist fast fehlerfrei transkribiert, aber kein Spracherkennungssystem ist unfehlbar — prüfe Namen, Zahlen und wichtige Zeilen vor der Veröffentlichung. Ein genaueres Small-Modell ist für Pro geplant.',
    faq_q6: 'Wie bekomme ich SRT- oder VTT-Untertitel?', faq_a6: 'Jedes Ergebnis besteht aus Segmenten mit Zeitstempeln. Bearbeite beliebige Zeilen und klicke dann auf SRT herunterladen, VTT herunterladen oder TXT herunterladen. SRT und VTT verwenden das Standard-Zeitformat, das YouTube, Premiere, DaVinci Resolve und die meisten Player und Editoren akzeptieren.',
    faq_q7: 'Warum ist der erste Lauf langsamer?', faq_a7: 'Beim ersten Einsatz eines Modells lädt dein Browser die Whisper-Gewichte von huggingface.co (etwa 45 MB für Tiny oder 81 MB für Base mit WebAssembly; etwa 124 MB bzw. 210 MB mit den fp32-+-q4-Gewichten für WebGPU) und speichert sie im Cache. Spätere Läufe laden aus dem Cache, ohne Download.',
    faq_q8: 'Funktioniert es offline und auf Smartphones?', faq_a8: 'Sobald Seite und Modell im Cache sind, funktioniert alles ohne Internetverbindung. Smartphones und Tablets können kurze Clips ebenfalls transkribieren, sind aber langsamer und haben weniger Speicher — für lange Aufnahmen wird ein Desktop-Browser mit WebGPU empfohlen. Wenn WebGPU auf deinem Gerät nicht verfügbar oder langsam ist, hänge ?device=wasm an die URL, um WebAssembly zu verwenden.',
    faq_q9: 'Gibt es ein Längen- oder Minutenlimit?', faq_a9: 'Kein künstliches Limit. Einzelne Dateien können bis 500 MB groß sein, und Audio wird in 30-Sekunden-Fenstern mit 5 Sekunden Überlappung verarbeitet, damit lange Aufnahmen stabil bleiben. Wie lange eine Datei tatsächlich geht, hängt von Tempo und Speicher deines Geräts ab; WebAssembly auf der CPU kann bei langem Audio langsamer als Echtzeit sein.',
    faq_q10: 'Können verschiedene Sprecher gekennzeichnet werden?', faq_a10: 'Noch nicht. Sprechertrennung (Diarisierung) liegt außerhalb dieser ersten Version — das Modell weiß nicht, wer was gesagt hat. Manuelles Sprecher-Tagging steht auf der Roadmap und könnte mit Pro kommen.',
    faq_q11: 'Was wird auf meinem Gerät gespeichert?', faq_a11: 'Nur die zwischengespeicherten Modelldateien im Cache Storage deines Browsers, damit das Modell beim nächsten Mal sofort öffnet. Es gibt keine Cookies, keine Analyse, keine localStorage-Einträge und kein Konto.',
    faq_q12: 'Was ist WaveOrbit Pro?', faq_a12: 'Pro ist eine geplante einmalige 9-$-Lifetime-Lizenz für intensive Workflows: Batch-Warteschlange mit ZIP-Download, das genauere Small-Modell, Zeitstempel pro Wort und DOCX/CSV-Export. Sie ist noch nicht im Verkauf; das kostenlose Tool bleibt kostenlos und unbegrenzt.',
    faq_q13: 'Welche Open-Source-Projekte stecken in WaveOrbit?', faq_a13: 'OpenAI Whisper (MIT) für die Spracherkennung, Hugging Face transformers.js (Apache-2.0) und ONNX Runtime Web (MIT) für die Ausführung im Browser. Alle Details stehen in THIRD_PARTY_LICENSES.md.',
    faq_q14: 'Darf ich die Transkripte kommerziell nutzen?', faq_a14: 'Ja. Deine Aufnahmen und Transkripte gehören dir, und Whisper steht unter der MIT-Lizenz. Das kostenlose Tool schränkt die kommerzielle Nutzung nicht ein.',
    faq_q15: 'Wie unterscheidet sich WaveOrbit von Otter, Notta, TurboScribe und VEED?', faq_a15: 'Diese Dienste laden deine Aufnahme in ihre Cloud und ihre kostenlosen Tarife sind begrenzt: Otter erlaubt 3 Datei-Importe insgesamt und Dateien bis 30 Minuten, Notta begrenzt Gespräche auf 3 Minuten, TurboScribe auf 3 Dateien pro Tag und 30 Minuten pro Datei, und VEED versieht kostenlose Exporte mit Wasserzeichen. WaveOrbit hat kein Datei- oder Minutenlimit, lädt niemals hoch und fügt kein Wasserzeichen hinzu.',
    footer_tagline: '100 % in deinem Browser. Keine Uploads, keine Konten, kein Tracking.', footer_faq: 'FAQ', footer_about: 'Über', footer_privacy: 'Datenschutz', footer_github: 'GitHub',
    fallback_toast: 'WebGPU konnte auf diesem Gerät nicht gestartet werden, daher hat WaveOrbit auf WebAssembly umgeschaltet. Bitte wähle deine Datei erneut.',
  },
};

/* ====================================================================== */
/*  State & DOM refs                                                      */
/* ====================================================================== */

const S = {
  lang: 'en',
  file: null,
  fileName: '',
  fileSize: 0,
  duration: 0,
  model: 'tiny',
  language: 'auto',
  task: 'transcribe',
  device: 'wasm',
  segments: [],
  detectedCode: null,
  detectedAuto: false,
  elapsedMs: 0,
  transcribeMs: 0,
  modelCached: false,
  runToken: 0,
  busy: false,
};

const els = {};
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const IDS = [
  'langSelect', 'navToggle', 'siteNav',
  'panelIdle', 'panelProcessing', 'panelResult', 'panelError',
  'dropzone', 'fileInput', 'chooseFileBtn',
  'modelTiny', 'modelBase', 'modelTinySub', 'modelBaseSub', 'langSelectVoice', 'taskSelect',
  'engineLine',
  'procFile', 'btnCancel', 'stepDecode', 'stepModel', 'stepDetect', 'stepTranscribe',
  'stepModelLabel',
  'resultMeta', 'resultStats', 'segList', 'resultTitle',
  'btnDownloadTxt', 'btnDownloadSrt', 'btnDownloadVtt', 'btnCopy', 'btnNew',
  'errorTitle', 'errorMsg', 'btnRetry', 'btnErrorNew',
  'toast',
];

function cacheEls() {
  IDS.forEach((id) => { els[id] = document.getElementById(id); });
}

/* ====================================================================== */
/*  Small helpers                                                         */
/* ====================================================================== */

function t(key, params) {
  const dict = I18N[S.lang] || I18N.en;
  let str = dict[key] ?? I18N.en[key] ?? key;
  if (params) {
    for (const [k, v] of Object.entries(params)) str = str.replaceAll(`{${k}}`, String(v));
  }
  return str;
}

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function formatBytes(n) {
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${n} B`;
}

function splitTime(sec) {
  sec = Math.max(0, Number(sec) || 0);
  const totalMs = Math.round(sec * 1000);
  const h = Math.floor(totalMs / 3600000);
  const m = Math.floor((totalMs % 3600000) / 60000);
  const s = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return { h, m, s, ms };
}
const pad = (n, len = 2) => String(n).padStart(len, '0');

function clockShort(sec) {
  const { h, m, s } = splitTime(sec);
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}
function clockSub(sec, sep = '.') {
  const { h, m, s, ms } = splitTime(sec);
  return `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(ms, 3)}`;
}
function fmtDuration(sec) {
  const { m, s } = splitTime(sec);
  const totalMin = Math.floor(sec / 60);
  if (totalMin >= 60) return `${Math.floor(totalMin / 60)}h ${totalMin % 60}m`;
  if (sec < 60) return `${Math.round(sec * 10) / 10}s`;
  return `${m}m ${pad(s)}s`;
}

function langDisplayName(code) {
  try {
    const dn = new Intl.DisplayNames([S.lang], { type: 'language' });
    const n = dn.of(code);
    if (n) return n;
  } catch (_) { /* ignore */ }
  const hit = WHISPER_LANGS.find((l) => l[0] === code);
  return hit ? hit[1] : code;
}

let toastTimer = null;
function showToast(msg) {
  if (!els.toast) return;
  els.toast.textContent = msg;
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 3200);
}

/* ====================================================================== */
/*  i18n application                                                      */
/* ====================================================================== */

function detectLang() {
  try {
    const q = new URLSearchParams(location.search).get('lang');
    if (q) {
      const q2 = q.slice(0, 2).toLowerCase();
      if (SUPPORTED_LANGS.includes(q2)) return q2;
    }
  } catch (_) { /* ignore */ }
  const nav = (navigator.language || 'en').slice(0, 2).toLowerCase();
  return SUPPORTED_LANGS.includes(nav) ? nav : 'en';
}

function applyStaticI18n() {
  document.documentElement.lang = S.lang;
  document.title = t('meta_title');
  const md = document.querySelector('meta[name="description"]');
  if (md) md.setAttribute('content', t('meta_desc'));
  $$('[data-i18n]').forEach((node) => { node.textContent = t(node.dataset.i18n); });
  $$('[data-i18n-html]').forEach((node) => { node.innerHTML = t(node.dataset.i18nHtml); });
  $$('[data-i18n-placeholder]').forEach((node) => { node.setAttribute('placeholder', t(node.dataset.i18nPlaceholder)); });
  $$('[data-i18n-title]').forEach((node) => { node.title = t(node.dataset.i18nTitle); });
  $$('[data-i18n-aria]').forEach((node) => { node.setAttribute('aria-label', t(node.dataset.i18nAria)); });
  if (els.langSelect) els.langSelect.value = S.lang;
  if (els.navToggle) els.navToggle.setAttribute('aria-label', t('nav_menu'));
  refreshVoiceLanguageOptions();
  updateEngineLine();
  if (S.segments.length) renderResult();
}

function setLang(lang) {
  if (!SUPPORTED_LANGS.includes(lang)) lang = 'en';
  S.lang = lang;
  try {
    const url = new URL(location.href);
    url.searchParams.set('lang', lang);
    history.replaceState(null, '', url.toString());
  } catch (_) { /* ignore */ }
  applyStaticI18n();
  renderStepModelLabel();
}

function refreshVoiceLanguageOptions() {
  const sel = els.langSelectVoice;
  if (!sel) return;
  const prev = S.language;
  sel.innerHTML = '';
  const auto = document.createElement('option');
  auto.value = 'auto';
  auto.textContent = t('lang_auto');
  sel.appendChild(auto);
  for (const [code, en, native] of WHISPER_LANGS) {
    const opt = document.createElement('option');
    opt.value = code;
    opt.textContent = native === en ? en : `${native} (${en})`;
    sel.appendChild(opt);
  }
  sel.value = prev;
}

/* ====================================================================== */
/*  Engine (WebGPU / WASM) & cached model badges                          */
/* ====================================================================== */

async function detectDevice() {
  const forced = (new URLSearchParams(location.search).get('device') || '').toLowerCase();
  if (forced === 'wasm') return 'wasm';
  if (forced === 'webgpu') return 'webgpu';
  try {
    if (typeof navigator !== 'undefined' && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        // Software / virtualised GPUs (SwiftShader, WARP, Basic Render Driver, llvmpipe...)
        // are slower than WebAssembly, so skip them.
        const info = adapter.info || {};
        const desc = `${info.vendor || ''} ${info.architecture || ''} ${info.description || ''}`.toLowerCase();
        const isSoftware = ['swiftshader', 'llvmpipe', 'basic render', 'warp', 'software'].some((k) => desc.includes(k));
        if (!isSoftware) {
          // Some drivers expose an adapter that cannot create a device.
          // Probe it first so ONNX Runtime never gets stuck on a broken WebGPU backend.
          const dev = await adapter.requestDevice();
          if (dev) {
            try { if (typeof dev.destroy === 'function') dev.destroy(); } catch (_) { /* ignore */ }
            return 'webgpu';
          }
        }
      }
    }
  } catch (_) { /* ignore */ }
  return 'wasm';
}

function reloadWithWasm() {
  try {
    const url = new URL(location.href);
    url.searchParams.set('device', 'wasm');
    url.searchParams.set('fallback', '1');
    location.href = url.toString();
  } catch (_) {
    fail('model');
  }
}

function engineName() {
  return S.device === 'webgpu' ? 'WebGPU' : 'WebAssembly';
}

function updateEngineLine() {
  if (els.engineLine) {
    const desc = S.device === 'webgpu' ? t('engine_fast') : t('engine_compat');
    els.engineLine.innerHTML = `${escapeHtml(t('engine_label'))}: <span class="engine-pill">${engineName()}</span> · ${escapeHtml(desc)}`;
  }
  updateModelSubLabels();
}

function updateModelSubLabels() {
  if (els.modelTinySub) els.modelTinySub.textContent = t('model_tiny_sub', { mb: MODELS.tiny.mb[S.device] });
  if (els.modelBaseSub) els.modelBaseSub.textContent = t('model_base_sub', { mb: MODELS.base.mb[S.device] });
}

async function isModelCached(modelKey, device) {
  try {
    if (!('caches' in window)) return false;
    if (!(await caches.has('transformers-cache'))) return false;
    const cache = await caches.open('transformers-cache');
    const base = `${HF_ROOT}${MODELS[modelKey].id}/resolve/main/`;
    for (const f of Object.keys(MODELS[modelKey].core[device])) {
      const hit = await cache.match(base + f);
      if (!hit) return false;
    }
    return true;
  } catch (_) { return false; }
}

async function refreshCachedBadges() {
  for (const key of Object.keys(MODELS)) {
    const cached = await isModelCached(key, S.device);
    const btn = key === 'tiny' ? els.modelTiny : els.modelBase;
    if (btn) btn.classList.toggle('is-cached', cached);
  }
}

/* ====================================================================== */
/*  Whisper engine (transformers.js)                                      */
/* ====================================================================== */

env.allowLocalModels = false;
env.useBrowserCache = true;
env.logLevel = 'error';
env.backends.onnx.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;

const pipeCache = new Map();

function makeProgressTracker(modelKey, device) {
  const m = MODELS[modelKey];
  const files = { ...SMALL_FILES, ...m.core[device] };
  const total = Object.values(files).reduce((a, b) => a + b, 0);
  const got = new Map();
  return {
    total,
    onEvent(ev) {
      if (!ev || typeof ev !== 'object') return null;
      const name = ev.file;
      if (!name) return null;
      const exp = files[name];
      let frac = null;
      if (ev.status === 'done') frac = 1;
      else if (ev.status === 'progress' || ev.status === 'download') {
        if (typeof ev.progress === 'number' && Number.isFinite(ev.progress)) frac = clamp(ev.progress / 100, 0, 1);
        else if (exp && typeof ev.loaded === 'number') frac = clamp(ev.loaded / exp, 0, 1);
        else frac = 0;
      } else if (ev.status === 'initiate') frac = 0;
      if (frac === null) return null;
      got.set(name, (exp || 0) * frac);
      let done = 0;
      for (const v of got.values()) done += v;
      return { pct: clamp((done / total) * 100, 0, 100), done, total };
    },
  };
}

async function loadPipeline(modelKey, device, onProgress) {
  const m = MODELS[modelKey];
  const dtype = m.dtype[device];
  const key = `${modelKey}:${device}`;
  if (pipeCache.has(key)) return pipeCache.get(key);
  const promise = pipeline('automatic-speech-recognition', m.id, {
    dtype,
    device,
    progress_callback: (ev) => { if (onProgress) onProgress(ev); },
  }).catch((err) => { pipeCache.delete(key); throw err; });
  pipeCache.set(key, promise);
  return promise;
}

/**
 * Whisper language detection: run the encoder + one decoder step on the
 * <|startoftranscript|> token and pick the most likely <|lang|> token.
 */
async function detectLanguage(pipe, audio) {
  const model = pipe.model;
  const fe = await pipe.processor(audio);
  const enc = await model.sessions.model.run({ input_features: fe.input_features });
  const hidden = enc.last_hidden_state;
  const sot = model.config.decoder_start_token_id;
  const heads = model.config.decoder_attention_heads;
  const headDim = Math.floor(model.config.d_model / heads);
  const layers = model.config.decoder_layers;
  const kvType = hidden.type === 'float16' ? 'float16' : 'float32';
  const kvData = kvType === 'float16' ? new Uint16Array(0) : new Float32Array(0);
  const feeds = {
    input_ids: new Tensor('int64', BigInt64Array.from([BigInt(sot)]), [1, 1]),
    encoder_hidden_states: hidden,
  };
  for (let i = 0; i < layers; i++) {
    for (const kind of ['decoder.key', 'decoder.value', 'encoder.key', 'encoder.value']) {
      feeds[`past_key_values.${i}.${kind}`] = new Tensor(kvType, kvData, [1, heads, 0, headDim]);
    }
  }
  feeds.use_cache_branch = new Tensor('bool', Uint8Array.from([0]), [1]);
  const out = await model.sessions.decoder_model_merged.run(feeds);
  const logits = out.logits;
  const vocab = logits.dims[2];
  const offset = (logits.dims[1] - 1) * vocab;
  const langToId = model.configs.generation_config.lang_to_id;
  let bestCode = 'en';
  let bestVal = -Infinity;
  for (const [tok, id] of Object.entries(langToId)) {
    const v = logits.data[offset + id];
    if (v > bestVal) {
      bestVal = v;
      bestCode = tok.replace(/[<|>]/g, '');
    }
  }
  return bestCode;
}

/* ====================================================================== */
/*  Audio decoding (any browser-decodable format → 16 kHz mono Float32)   */
/* ====================================================================== */

async function decodeAudioFile(file) {
  const ab = await file.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  const ac = new AC();
  let decoded;
  try {
    decoded = await ac.decodeAudioData(ab);
  } finally {
    try { ac.close(); } catch (_) { /* ignore */ }
  }
  if (!decoded || !decoded.duration) throw new Error('empty audio');
  const frames = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
  const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const off = new Offline(1, frames, SAMPLE_RATE);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start(0);
  const rendered = await off.startRendering();
  return rendered.getChannelData(0);
}

/* ====================================================================== */
/*  Phases & steps                                                        */
/* ====================================================================== */

function setPhase(phase) {
  for (const p of ['Idle', 'Processing', 'Result', 'Error']) {
    const el = els[`panel${p}`];
    if (el) el.classList.toggle('active', p.toLowerCase() === phase);
  }
}

function setStep(name, state, meta) {
  const el = els[`step${name}`];
  if (!el) return;
  el.dataset.state = state;
  if (meta !== undefined) {
    const metaEl = el.querySelector('.step-meta');
    if (metaEl) metaEl.textContent = meta;
  }
  const fill = el.querySelector('.progress-fill');
  if (fill) {
    if (state === 'done') {
      fill.classList.remove('indeterminate');
      fill.classList.add('done');
      fill.style.width = '100%';
    } else if (state === 'active') {
      fill.classList.remove('done');
      if (el.dataset.progress === 'true') fill.classList.remove('indeterminate');
      else fill.classList.add('indeterminate');
    } else {
      fill.classList.remove('done');
      fill.classList.add('indeterminate');
      fill.style.width = '';
    }
  }
}

function resetSteps() {
  const modelStep = els.stepModel;
  if (modelStep) {
    modelStep.dataset.progress = 'true';
    const fill = modelStep.querySelector('.progress-fill');
    if (fill) { fill.classList.remove('done'); fill.classList.add('indeterminate'); fill.style.width = '0%'; }
  }
  setStep('Decode', 'pending', '');
  setStep('Model', 'pending', '');
  setStep('Detect', 'pending', '');
  setStep('Transcribe', 'pending', '');
  renderStepModelLabel();
}

function renderStepModelLabel() {
  if (!els.stepModelLabel) return;
  els.stepModelLabel.innerHTML = t(S.modelCached ? 'step_model_cached' : 'step_model');
}

function updateModelProgress(state) {
  const step = els.stepModel;
  if (!step) return;
  const fill = step.querySelector('.progress-fill');
  if (fill) { fill.classList.remove('indeterminate', 'done'); fill.style.width = `${state.pct.toFixed(1)}%`; }
  const metaEl = step.querySelector('.step-meta');
  if (metaEl) metaEl.textContent = `${(state.done / 1e6).toFixed(1)} / ${Math.round(state.total / 1e6)} MB`;
}

function resetToIdle() {
  S.runToken++;
  S.busy = false;
  S.file = null;
  S.segments = [];
  S.detectedCode = null;
  if (els.fileInput) els.fileInput.value = '';
  if (els.segList) els.segList.innerHTML = '';
  if (els.resultStats) els.resultStats.innerHTML = '';
  if (els.resultMeta) els.resultMeta.textContent = '';
  if (els.stepModelLabel) renderStepModelLabel();
  setPhase('idle');
  refreshCachedBadges();
}

function cancelRun() {
  S.runToken++;
  S.busy = false;
  setPhase('idle');
}

function fail(code) {
  S.busy = false;
  setPhase('error');
  if (els.errorTitle) els.errorTitle.textContent = t('err_title');
  if (els.errorMsg) els.errorMsg.textContent = t(`err_${code}`);
  if (els.btnRetry) els.btnRetry.hidden = !S.file;
}

function validateFile(file) {
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  const mimeOk = /^(audio|video)\//i.test(file.type || '');
  if (!AUDIO_EXT.includes(ext) && !mimeOk) return 'unsupported';
  if (!file.size) return 'empty';
  if (file.size > MAX_FILE_BYTES) return 'too_big';
  return null;
}

function handleFile(file) {
  if (!file || S.busy) return;
  const problem = validateFile(file);
  if (problem) {
    S.file = null;
    S.fileName = file.name || '';
    fail(problem);
    return;
  }
  startTranscription(file);
}

/* ====================================================================== */
/*  Main transcription flow                                               */
/* ====================================================================== */

async function startTranscription(file) {
  if (S.busy) return;
  const token = ++S.runToken;
  S.busy = true;
  S.file = file;
  S.fileName = file.name || 'audio';
  S.fileSize = file.size;
  S.segments = [];
  S.detectedCode = null;
  S.detectedAuto = S.language === 'auto';

  resetSteps();
  if (els.procFile) {
    els.procFile.textContent = `${S.fileName} · ${formatBytes(S.fileSize)}`;
  }
  setPhase('processing');

  // 1. Decode
  setStep('Decode', 'active');
  let audio;
  const t0 = performance.now();
  try {
    audio = await decodeAudioFile(file);
  } catch (err) {
    console.warn('decode failed', err);
    if (token === S.runToken) { setStep('Decode', 'error'); fail('decode'); }
    return;
  }
  if (token !== S.runToken) return;
  S.duration = audio.length / SAMPLE_RATE;
  setStep('Decode', 'done', fmtDuration(S.duration));

  // 2. Load model (WebGPU first, WASM fallback)
  let device = S.device;
  let modelTracker = makeProgressTracker(S.model, device);
  S.modelCached = await isModelCached(S.model, device);
  renderStepModelLabel();
  setStep('Model', 'active');
  const modelStart = performance.now();
  let pipe = null;
  try {
    pipe = await loadPipeline(S.model, device, (ev) => {
      const st = modelTracker.onEvent(ev);
      if (st && token === S.runToken) updateModelProgress(st);
    });
  } catch (err) {
    console.warn('model load failed on', device, err);
    if (token !== S.runToken) return;
    if (device === 'webgpu') {
      device = 'wasm';
      S.device = 'wasm';
      modelTracker = makeProgressTracker(S.model, device);
      updateEngineLine();
      await refreshCachedBadges();
      S.modelCached = await isModelCached(S.model, device);
      renderStepModelLabel();
      if (token !== S.runToken) return;
      try {
        pipe = await loadPipeline(S.model, device, (ev) => {
          const st = modelTracker.onEvent(ev);
          if (st && token === S.runToken) updateModelProgress(st);
        });
      } catch (err2) {
        console.warn('model load failed on wasm fallback — reloading with WebAssembly forced', err2);
        if (token === S.runToken) reloadWithWasm();
        return;
      }
    } else {
      setStep('Model', 'error');
      fail('model');
      return;
    }
  }
  if (token !== S.runToken) return;
  const mb = MODELS[S.model].mb[device];
  setStep('Model', 'done', S.modelCached ? `${t('cached')} · ${mb} MB` : `${mb} MB · ${Math.round((performance.now() - modelStart) / 100) / 10}s`);
  await refreshCachedBadges();

  // 3 + 4. Detect language and transcribe (with a full WebGPU → WebAssembly retry)
  const runInference = async (activePipe) => {
    let langCode = S.language;
    if (S.language === 'auto') {
      setStep('Detect', 'active');
      try {
        langCode = await detectLanguage(activePipe, audio);
      } catch (err) {
        console.warn('language detection failed, defaulting to en', err);
        langCode = 'en';
      }
      if (token !== S.runToken) return null;
      S.detectedCode = langCode;
      setStep('Detect', 'done', langDisplayName(langCode));
    } else {
      S.detectedCode = langCode;
      setStep('Detect', 'done', langDisplayName(langCode));
    }

    setStep('Transcribe', 'active');
    const tStart = performance.now();
    const opts = {
      task: S.task === 'translate' && langCode !== 'en' ? 'translate' : 'transcribe',
      return_timestamps: true,
      chunk_length_s: 30,
      stride_length_s: 5,
    };
    if (langCode) opts.language = langCode;
    const out = await activePipe(audio, opts);
    S.transcribeMs = performance.now() - tStart;
    return out;
  };

  let out = null;
  try {
    out = await runInference(pipe);
    if (out === null) return;
  } catch (err) {
    console.warn('inference failed on', device, err);
    if (token !== S.runToken) return;
    if (device !== 'webgpu') {
      setStep('Transcribe', 'error');
      fail('transcribe');
      return;
    }
    // WebGPU loaded but crashed mid-run (weak / virtualised GPU): redo the run on WebAssembly
    device = 'wasm';
    S.device = 'wasm';
    modelTracker = makeProgressTracker(S.model, device);
    updateEngineLine();
    await refreshCachedBadges();
    S.modelCached = await isModelCached(S.model, device);
    renderStepModelLabel();
    setStep('Detect', 'pending', '');
    setStep('Transcribe', 'pending', '');
    if (token !== S.runToken) return;
    try {
      setStep('Model', 'active');
      pipe = await loadPipeline(S.model, device, (ev) => {
        const st = modelTracker.onEvent(ev);
        if (st && token === S.runToken) updateModelProgress(st);
      });
    } catch (err2) {
      console.warn('wasm fallback load failed after WebGPU inference error — reloading with WebAssembly forced', err2);
      if (token === S.runToken) reloadWithWasm();
      return;
    }
    if (token !== S.runToken) return;
    setStep('Model', 'done', S.modelCached ? `${t('cached')} · ${MODELS[S.model].mb[device]} MB` : `${MODELS[S.model].mb[device]} MB`);
    await refreshCachedBadges();
    try {
      out = await runInference(pipe);
      if (out === null) return;
    } catch (err3) {
      console.warn('inference failed on wasm after fallback', err3);
      if (token === S.runToken) { setStep('Transcribe', 'error'); fail('transcribe'); }
      return;
    }
  }

  if (token !== S.runToken) return;
  S.elapsedMs = performance.now() - t0;
  S.segments = buildSegments(out, S.duration);
  setStep('Transcribe', 'done', `${(S.transcribeMs / 1000).toFixed(1)}s`);
  S.busy = false;
  showResult();
}

function buildSegments(out, duration) {
  const chunks = Array.isArray(out?.chunks) && out.chunks.length
    ? out.chunks
    : [{ timestamp: [0, duration], text: out?.text || '' }];
  const segs = [];
  for (const c of chunks) {
    const text = String(c?.text || '').replace(/\s+/g, ' ').trim();
    if (!text) continue;
    let start = Number.isFinite(c?.timestamp?.[0]) ? Math.max(0, c.timestamp[0]) : 0;
    let end = Number.isFinite(c?.timestamp?.[1]) ? c.timestamp[1] : duration;
    start = clamp(start, 0, duration || start);
    end = clamp(end, start, duration || end);
    segs.push({ start, end, text });
  }
  return segs;
}

/* ====================================================================== */
/*  Result rendering                                                      */
/* ====================================================================== */

function wordCount() {
  return S.segments.reduce((n, seg) => n + (seg.text.trim() ? seg.text.trim().split(/\s+/).length : 0), 0);
}

function showResult() {
  setPhase('result');
  renderResult();
  els.segList.querySelectorAll('textarea').forEach(autoGrow);
}

function renderResult() {
  if (!els.resultMeta) return;
  const modelLabel = MODELS[S.model].label;
  const secs = (S.elapsedMs / 1000).toFixed(1);
  els.resultMeta.textContent = `${S.fileName} · ${formatBytes(S.fileSize)} · ${modelLabel} · ${engineName()} · ${secs}s`;
  if (els.resultTitle) els.resultTitle.textContent = t('result_title');

  const langName = langDisplayName(S.detectedCode || (S.language === 'auto' ? 'en' : S.language));
  const langText = S.detectedAuto ? t('lang_detected', { lang: langName }) : t('lang_selected', { lang: langName });
  const pills = [
    ['duration', t('stat_duration'), fmtDuration(S.duration)],
    ['language', t('stat_language'), langText],
    ['segments', t('stat_segments'), String(S.segments.length)],
    ['words', t('stat_words'), String(wordCount())],
    ['model', t('stat_model'), modelLabel],
    ['engine', t('stat_engine'), engineName()],
    ['time', t('stat_time'), `${secs}s`],
  ];
  els.resultStats.innerHTML = pills.map(([k, label, val]) =>
    `<span class="stat-pill" data-stat="${k}"><span>${escapeHtml(label)}</span><b>${escapeHtml(val)}</b></span>`).join('');

  if (!S.segments.length) {
    els.segList.innerHTML = `<div class="seg-empty">${escapeHtml(t('seg_label'))}</div>`;
    return;
  }
  els.segList.innerHTML = '';
  S.segments.forEach((seg, i) => {
    const row = document.createElement('div');
    row.className = 'seg-row';
    const time = document.createElement('span');
    time.className = 'seg-time';
    time.textContent = `${clockShort(seg.start)} → ${clockShort(seg.end)}`;
    const ta = document.createElement('textarea');
    ta.className = 'seg-text';
    ta.rows = 1;
    ta.value = seg.text;
    ta.setAttribute('aria-label', `${t('seg_placeholder')} ${i + 1}`);
    ta.setAttribute('data-i18n-placeholder', 'seg_placeholder');
    ta.addEventListener('input', () => {
      S.segments[i].text = ta.value;
      autoGrow(ta);
    });
    row.appendChild(time);
    row.appendChild(ta);
    els.segList.appendChild(row);
  });
  els.segList.querySelectorAll('textarea').forEach(autoGrow);
}

function autoGrow(ta) {
  ta.style.height = 'auto';
  if (ta.scrollHeight > 0) ta.style.height = `${ta.scrollHeight}px`;
}

/* ====================================================================== */
/*  Exports                                                               */
/* ====================================================================== */

function plainText() {
  return S.segments.map((s) => s.text.trim()).filter(Boolean).join('\n');
}
function srtText() {
  return `${S.segments.map((s, i) => `${i + 1}\n${clockSub(s.start, ',')} --> ${clockSub(s.end, ',')}\n${s.text.trim()}\n`).join('\n')}`;
}
function vttText() {
  return `WEBVTT\n\n${S.segments.map((s) => `${clockSub(s.start, '.')} --> ${clockSub(s.end, '.')}\n${s.text.trim()}\n`).join('\n')}`;
}

function baseName() {
  const n = S.fileName || 'transcript';
  return n.replace(/\.[^.]+$/, '').replace(/[\\/:*?"<>|]+/g, '_') || 'transcript';
}

function downloadText(ext, content, mime) {
  const name = `${baseName()}.${ext}`;
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
  showToast(t('downloaded', { name }));
}

async function copyTranscript() {
  const text = plainText();
  try {
    await navigator.clipboard.writeText(text);
    showToast(t('copied'));
  } catch (_) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      showToast(ok ? t('copied') : t('copy_failed'));
    } catch (_2) {
      showToast(t('copy_failed'));
    }
  }
}

/* ====================================================================== */
/*  Events & init                                                         */
/* ====================================================================== */

function setModel(modelKey) {
  if (!MODELS[modelKey]) return;
  S.model = modelKey;
  for (const [key, btn] of [['tiny', els.modelTiny], ['base', els.modelBase]]) {
    if (!btn) continue;
    const active = key === modelKey;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  }
  refreshCachedBadges();
}

function bindEvents() {
  if (els.chooseFileBtn) els.chooseFileBtn.addEventListener('click', () => els.fileInput.click());
  if (els.fileInput) {
    els.fileInput.addEventListener('change', () => {
      const f = els.fileInput.files && els.fileInput.files[0];
      if (f) handleFile(f);
    });
  }
  if (els.dropzone) {
    els.dropzone.addEventListener('click', (e) => {
      if (e.target.closest('button, a, select, input, label')) return;
      els.fileInput.click();
    });
    els.dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.fileInput.click(); }
    });
    ['dragenter', 'dragover'].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); els.dropzone.classList.add('dragover'); });
    });
    ['dragleave', 'dragend'].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); els.dropzone.classList.remove('dragover'); });
    });
    els.dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      els.dropzone.classList.remove('dragover');
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) handleFile(f);
    });
  }
  // Prevent the browser from navigating away when a file is dropped outside the dropzone.
  ['dragover', 'drop'].forEach((evt) => {
    window.addEventListener(evt, (e) => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) e.preventDefault();
    });
  });

  if (els.modelTiny) els.modelTiny.addEventListener('click', () => setModel('tiny'));
  if (els.modelBase) els.modelBase.addEventListener('click', () => setModel('base'));

  if (els.langSelectVoice) {
    els.langSelectVoice.addEventListener('change', () => { S.language = els.langSelectVoice.value || 'auto'; });
  }
  if (els.taskSelect) {
    els.taskSelect.addEventListener('change', () => { S.task = els.taskSelect.value === 'translate' ? 'translate' : 'transcribe'; });
  }
  if (els.langSelect) {
    els.langSelect.addEventListener('change', () => setLang(els.langSelect.value));
  }
  if (els.navToggle) {
    els.navToggle.addEventListener('click', () => {
      const open = els.siteNav.classList.toggle('open');
      els.navToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }
  if (els.btnCancel) els.btnCancel.addEventListener('click', cancelRun);
  if (els.btnNew) els.btnNew.addEventListener('click', resetToIdle);
  if (els.btnErrorNew) els.btnErrorNew.addEventListener('click', resetToIdle);
  if (els.btnRetry) els.btnRetry.addEventListener('click', () => { if (S.file) startTranscription(S.file); });
  if (els.btnDownloadTxt) els.btnDownloadTxt.addEventListener('click', () => downloadText('txt', plainText(), 'text/plain;charset=utf-8'));
  if (els.btnDownloadSrt) els.btnDownloadSrt.addEventListener('click', () => downloadText('srt', srtText(), 'application/x-subrip;charset=utf-8'));
  if (els.btnDownloadVtt) els.btnDownloadVtt.addEventListener('click', () => downloadText('vtt', vttText(), 'text/vtt;charset=utf-8'));
  if (els.btnCopy) els.btnCopy.addEventListener('click', copyTranscript);
}

async function init() {
  cacheEls();
  S.lang = detectLang();
  bindEvents();
  applyStaticI18n();
  setModel('tiny');
  S.device = await detectDevice();
  updateEngineLine();
  await refreshCachedBadges();
  try {
    const params = new URLSearchParams(location.search);
    if (params.get('fallback') === '1') {
      params.delete('fallback');
      const qs = params.toString();
      history.replaceState(null, '', `${location.pathname}${qs ? `?${qs}` : ''}${location.hash}`);
      showToast(t('fallback_toast'));
    }
  } catch (_) { /* ignore */ }
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
