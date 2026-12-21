#!/usr/bin/env python3
"""WaveOrbit end-to-end test — local static server + headless Chromium (WebAssembly path).

Drives the real UI with real speech fixtures:
  * static pages, SEO metadata, JSON-LD, sitemap, robots, licenses, internal links
  * five-language UI (en / ko / ja / es / de), ?lang= and navigator.language detection
  * Whisper Tiny transcription on WebAssembly: model download progress, auto language
    detection, timestamped editable segments, TXT / SRT / VTT downloads (contents
    verified), clipboard copy, browser cache reuse (no re-download on 2nd run)
  * explicit language + Translate-to-English
  * Whisper Base model (MP3 input, second model download)
  * formats: WAV, MP3, M4A, OGG, WebM, MP4, MOV, Japanese MP3
  * error handling (unsupported type, empty file, corrupt audio, retry, recovery)
  * cancel flow and recovery
  * mobile layout (390x844, Korean locale)
  * network audit: every request is a GET to the local server, huggingface.co or its
    file CDN; zero uploads; no fixture file name in any URL; zero console / page errors.

Run from anywhere:
    FONTCONFIG_FILE=/workspace/work/ocr-tool/tests_dev/fonts.conf \
    LD_LIBRARY_PATH=/workspace/.tmp/sysroot/usr/lib/x86_64-linux-gnu \
    python3 tests/e2e.py
"""
import asyncio
import functools
import http.server
import json
import pathlib
import re
import socket
import sys
import threading
import time
import urllib.request
import urllib.error
import warnings
from urllib.parse import urlparse

warnings.filterwarnings("ignore")
from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent          # site/
FIX = ROOT / "tests" / "fixtures"
SHOTS = ROOT.parent / "screenshots"
OUT = ROOT.parent / "test-output"
SHOTS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

BASE_URL = ""
results = []
console_errors = []
page_errors = []
failed_requests = []
bad_responses = []
requests_log = []
downloads = []
START = time.monotonic()


def log(msg=""):
    print(msg, flush=True)


def check(cond, label, detail=""):
    ok = bool(cond)
    results.append((ok, label, detail))
    mark = "PASS" if ok else "FAIL"
    line = f"[{mark}] {label}"
    if detail and not ok:
        line += f" — {str(detail)[:300]}"
    elif detail and ok:
        line += f" ({str(detail)[:160]})"
    log(line)
    return ok


def section(name):
    log("")
    log(f"=== {name} ===")


def allowed_host(netloc):
    host = netloc.split(":")[0].lower()
    if host in ("127.0.0.1", "localhost"):
        return True
    if host == "huggingface.co" or host.endswith(".hf.co"):
        return True
    return False


def wire(page, tag=""):
    page.on("console", lambda m: console_errors.append(f"[{tag}] {m.text[:300]}") if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errors.append(f"[{tag}] {str(e)[:400]}"))
    page.on("requestfailed", lambda r: failed_requests.append(f"[{tag}] {r.method} {r.url[:160]} {r.failure}"))

    def on_req(r):
        parsed = urlparse(r.url)
        requests_log.append({
            "tag": tag, "method": r.method, "url": r.url, "host": parsed.netloc,
            "scheme": parsed.scheme, "resource": r.resource_type,
            "post": bool(r.post_data) if r.method not in ("GET", "HEAD", "OPTIONS") else False,
        })

    def on_resp(resp):
        if resp.status >= 400:
            bad_responses.append(f"[{tag}] {resp.status} {resp.url[:160]}")

    page.on("request", on_req)
    page.on("response", on_resp)


def http_get(path):
    url = BASE_URL + path
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)
    except Exception as e:  # noqa
        return 0, str(e).encode(), {}


class Server:
    def __init__(self, directory):
        self.directory = directory
        self.httpd = None
        self.port = None

    def __enter__(self):
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(self.directory))

        class Quiet(http.server.ThreadingHTTPServer):
            daemon_threads = True

        self.httpd = Quiet(("127.0.0.1", 0), h)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self.port

    def __exit__(self, *a):
        if self.httpd:
            self.httpd.shutdown()


# ---------------------------------------------------------------------------
# helpers driving the UI
# ---------------------------------------------------------------------------

async def on_result(page):
    return await page.evaluate("document.getElementById('panelResult').classList.contains('active')")


async def on_error(page):
    return await page.evaluate("document.getElementById('panelError').classList.contains('active')")


async def goto_idle(page):
    """Return from result/error to the idle panel."""
    if await on_result(page):
        await page.click("#btnNew")
    elif await on_error(page):
        await page.click("#btnErrorNew")
    await page.wait_for_selector("#panelIdle.active", timeout=5000)


async def wait_done(page, timeout=240000):
    await page.wait_for_selector("#panelResult.active, #panelError.active", timeout=timeout)
    return await on_result(page)


async def seg_texts(page):
    return await page.eval_on_selector_all(".seg-text", "els => els.map(e => e.value)")


async def seg_times(page):
    return await page.eval_on_selector_all(".seg-time", "els => els.map(e => e.textContent)")


async def stat(page, key):
    return (await page.inner_text(f'[data-stat="{key}"] b')).strip()


async def set_controls(page, lang=None, task=None, model=None):
    if lang is not None:
        await page.select_option("#langSelectVoice", lang)
    if task is not None:
        await page.select_option("#taskSelect", task)
    if model == "tiny":
        await page.click("#modelTiny")
    elif model == "base":
        await page.click("#modelBase")


async def upload_and_wait(page, path, timeout=240000):
    await page.set_input_files("#fileInput", str(path))
    return await wait_done(page, timeout=timeout)


async def download(page, selector, filename):
    async with page.expect_download(timeout=15000) as info:
        await page.click(selector)
    d = await info.value
    target = OUT / filename
    await d.save_as(str(target))
    data = target.read_text(encoding="utf-8")
    downloads.append(d.suggested_filename)
    return d.suggested_filename, data


def hf_requests():
    return [r for r in requests_log if r["host"].lower() == "huggingface.co"]


# ---------------------------------------------------------------------------
# test sections
# ---------------------------------------------------------------------------

def test_static_and_seo():
    section("A. Static pages, SEO, licenses")
    pages = {
        "": (b"<title>WaveOrbit", "text/html"),
        "index.html": (b"WaveOrbit", "text/html"),
        "faq.html": (b"Frequently asked questions", "text/html"),
        "about.html": (b"About WaveOrbit", "text/html"),
        "privacy.html": (b"Privacy Policy", "text/html"),
        "404.html": (b"404", "text/html"),
        "robots.txt": (b"Sitemap:", "text/plain"),
        "sitemap.xml": (b"<urlset", None),
        "THIRD_PARTY_LICENSES.md": (b"MIT", None),
        "README.md": (b"WaveOrbit", None),
        "assets/app.js": (b"pipeline(", None),
        "assets/style.css": (b":root", None),
        "assets/favicon.svg": (b"<svg", None),
        "assets/og-image.png": (b"\x89PNG", None),
        "assets/vendor/transformers/transformers.min.js": (b"pipeline", None),
        "assets/vendor/transformers/LICENSE": (b"Apache License", None),
        "assets/vendor/ort/ort-wasm-simd-threaded.jsep.mjs": (b"", None),
        "assets/vendor/ort/ort-wasm-simd-threaded.jsep.wasm": (b"", None),
    }
    for path, (marker, ctype) in pages.items():
        status, body, headers = http_get(path)
        ok = status == 200 and (marker in body if marker else len(body) > 1000)
        if ctype and ctype in headers.get("Content-Type", ""):
            ok = ok and True
        check(ok, f"GET /{path} → 200 + marker", f"status={status} bytes={len(body)}")
    status, _, _ = http_get("does-not-exist-xyz.html")
    check(status == 404, "missing page returns 404 (404.html served by Pages later)", f"status={status}")

    index = (ROOT / "index.html").read_text(encoding="utf-8")
    faq = (ROOT / "faq.html").read_text(encoding="utf-8")
    about = (ROOT / "about.html").read_text(encoding="utf-8")
    privacy = (ROOT / "privacy.html").read_text(encoding="utf-8")
    nf = (ROOT / "404.html").read_text(encoding="utf-8")
    robots = (ROOT / "robots.txt").read_text(encoding="utf-8")
    sitemap = (ROOT / "sitemap.xml").read_text(encoding="utf-8")
    third = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    check('rel="canonical" href="https://runlocaltools.com/WaveOrbit/"' in index, "index canonical URL")
    check('property="og:image" content="https://runlocaltools.com/WaveOrbit/assets/og-image.png"' in index, "index OG image")
    check("twitter:card" in index and 'name="description"' in index, "index description + twitter card")
    check('id="proof"' in index and "zero uploads" in index.lower(), "privacy-proof section present")
    check('id="pro"' in index and "Coming soon" in index and "$9" in index, "Pro $9 coming-soon section present")
    check("Batch queue" in index and "Word-level timestamps" in index and "DOCX and CSV export" in index and "Small model" in index,
          "Pro planned features listed (batch+ZIP, Small, word timestamps, DOCX/CSV)")
    check(re.search(r"gumroad|paypal|stripe|lemonsqueezy|ko-fi", index, re.I) is None, "no payment link on MVP page")
    check("googletagmanager" not in index and "google-analytics" not in index and "gtag(" not in index, "no analytics scripts on MVP page")
    check('id="privacy-proof"' not in index and 'id="proof"' in index, "proof anchor id=proof")
    check("huggingface.co" in index and "Network tab" in index, "proof explains Network tab + huggingface.co model download")

    # JSON-LD
    ld_blocks = re.findall(r'<script type="application/ld\+json">\s*(.*?)\s*</script>', index, re.S)
    ld_ok = False
    faq_count_idx = 0
    webapp = False
    try:
        graph = json.loads(ld_blocks[0])["@graph"]
        types = [g["@type"] for g in graph]
        webapp = "WebApplication" in types and "WebSite" in types
        for g in graph:
            if g["@type"] == "FAQPage":
                faq_count_idx = len(g["mainEntity"])
        ld_ok = True
    except Exception as e:  # noqa
        log(f"index ld parse error {e}")
    check(ld_ok and webapp and faq_count_idx == 6, "index JSON-LD valid: WebSite + WebApplication + FAQPage(6)", f"faq={faq_count_idx}")

    ld_faq = re.findall(r'<script type="application/ld\+json">\s*(.*?)\s*</script>', faq, re.S)
    faq_n = 0
    try:
        obj = json.loads(ld_faq[0])
        faq_n = len(obj["mainEntity"])
        all_have_answers = all(q["acceptedAnswer"]["text"] for q in obj["mainEntity"])
    except Exception:
        all_have_answers = False
    check(faq_n == 15 and all_have_answers, "faq.html JSON-LD FAQPage with 15 Q&As", f"n={faq_n}")
    check(faq.count('class="faq-item"') == 15, "faq.html renders 15 visible FAQ items", str(faq.count('class="faq-item"')))
    check('rel="canonical" href="https://runlocaltools.com/WaveOrbit/faq.html"' in faq, "faq canonical")
    check("About WaveOrbit" in about and "transformers.js" in about and "MIT" in about and "124 MB" in about and "fp32" in about, "about page content (models, fp32+q4 WebGPU mix)")
    check("Privacy Policy" in privacy and "Cache Storage" in privacy and "transformers-cache" in privacy and "No cookies" in privacy.replace("no cookies", "No cookies"),
          "privacy page content (cache storage, no cookies)")
    check("huggingface.co" in privacy and "localStorage" in privacy, "privacy lists network destinations + localStorage statement")
    check('name="robots" content="noindex"' in nf and 'href="index.html#tool"' in nf, "404 page noindex + link back")
    check("Sitemap: https://runlocaltools.com/WaveOrbit/sitemap.xml" in robots, "robots.txt points to sitemap")
    locs = re.findall(r"<loc>(.*?)</loc>", sitemap)
    check(locs == ["https://runlocaltools.com/WaveOrbit/", "https://runlocaltools.com/WaveOrbit/faq.html",
                   "https://runlocaltools.com/WaveOrbit/about.html", "https://runlocaltools.com/WaveOrbit/privacy.html"],
          "sitemap.xml has the 4 canonical URLs", ", ".join(locs))
    check("OpenAI Whisper" in third and "Apache License 2.0" in third and "onnxruntime-web" in third and "MIT" in third,
          "THIRD_PARTY_LICENSES covers Whisper / transformers.js / ONNX Runtime Web")
    check("https://runlocaltools.com/WaveOrbit/" in readme and "python3 -m http.server" in readme, "README has live URL + local run")

    # internal links resolve
    broken = []
    for name, text in [("index.html", index), ("faq.html", faq), ("about.html", about), ("privacy.html", privacy), ("404.html", nf)]:
        for href in re.findall(r'href="([^"#]+?\.html)(?:#[^"]*)?"', text):
            if href.startswith("http://") or href.startswith("https://"):
                continue
            if not (ROOT / href).exists():
                broken.append(f"{name}->{href}")
        for anchor in re.findall(r'href="#([A-Za-z0-9_-]+)"', text):
            if name == "index.html" and f'id="{anchor}"' not in index:
                broken.append(f"{name}#{anchor}")
    check(not broken, "all internal page/anchor links resolve", ", ".join(broken))
    check(len(re.findall(r'data-i18n(?:-html|-placeholder|-title|-aria)?="', index)) > 120,
          "index carries i18n bindings (>120)", str(len(re.findall(r'data-i18n(?:-html|-placeholder|-title|-aria)?="', index))))


async def test_initial(pw, ctx, page):
    section("B. Initial load (en, WebAssembly forced)")
    await page.goto(BASE_URL + "index.html", wait_until="load")
    await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
    check(await page.title() == "WaveOrbit — Free Local Audio & Video Transcription in Your Browser (No Upload)", "title")
    check(await page.evaluate("document.documentElement.lang") == "en", "html lang en")
    h1 = await page.inner_text("h1")
    check("Transcribe audio & video" in h1 and "right in your browser" in h1, "hero h1", h1)
    chips = await page.eval_on_selector_all(".trust-row .chip", "els => els.map(e => e.textContent.trim())")
    check(chips == ["No Uploads", "99 Languages", "TXT · SRT · VTT", "Free & Unlimited"], "hero chips", str(chips))
    check(await page.evaluate("typeof navigator.gpu") == "undefined", "WebGPU disabled in test → WASM path")
    eng = await page.inner_text("#engineLine")
    check("Engine" in eng and "WebAssembly" in eng and "compatible" in eng, "engine line shows WebAssembly", eng)
    n_opts = await page.evaluate("document.querySelectorAll('#langSelectVoice option').length")
    check(n_opts == 100, "voice language select: auto + 99 languages", str(n_opts))
    first_opt = await page.evaluate("(() => { const o = document.querySelector('#langSelectVoice option'); return [o.value, o.textContent]; })()")
    check(first_opt == ["auto", "Auto-detect (recommended)"], "default language option is auto-detect", str(first_opt))
    ko_opt = await page.evaluate("document.querySelector('#langSelectVoice option[value=ko]').textContent")
    check("한국어" in ko_opt and "Korean" in ko_opt, "Korean option labelled native + English", ko_opt)
    check(await page.get_attribute("#modelTiny", "aria-pressed") == "true" and await page.get_attribute("#modelBase", "aria-pressed") == "false",
          "Tiny selected by default")
    check(await page.evaluate("document.getElementById('modelTiny').classList.contains('is-cached')") is False, "Tiny not cached before first run")
    tiny_sub = await page.inner_text("#modelTinySub")
    base_sub = await page.inner_text("#modelBaseSub")
    check("45 MB" in tiny_sub and "81 MB" in base_sub, "model size labels show WebAssembly sizes (45 / 81 MB)", f"{tiny_sub} | {base_sub}")
    check(await page.evaluate("localStorage.length") == 0 and await page.evaluate("sessionStorage.length") == 0, "no localStorage/sessionStorage entries")
    check(await page.evaluate("caches.keys().then(k => k.length)") == 0, "no Cache Storage entries before first run")
    await page.screenshot(path=str(SHOTS / "e2e-initial.png"))
    return True


async def check_all_i18n(page):
    bad = await page.evaluate("""() => {
        const out = [];
        document.querySelectorAll('[data-i18n]').forEach(el => {
            const k = el.dataset.i18n;
            const txt = (el.textContent || '').trim();
            if (!txt || txt === k) out.push(k);
        });
        return out;
    }""")
    return bad


async def test_languages(browser, ctx, page):
    section("C. Five-language UI (en/ko/ja/es/de)")
    en_title = await page.title()
    en_h1 = await page.inner_text("h1")
    expectations = {
        "ko": ("전사", "WaveOrbit — 브라우저에서 무료 로컬 음성·영상 전사 (업로드 없음)"),
        "ja": ("文字起こし", None),
        "es": ("Transcribe", None),
        "de": ("transkribieren", None),
    }
    for lang, (needle, title) in expectations.items():
        await page.select_option("#langSelect", lang)
        await page.wait_for_timeout(150)
        hl = await page.evaluate("document.documentElement.lang")
        h1 = await page.inner_text("h1")
        ttl = await page.title()
        url = page.url
        bad = await check_all_i18n(page)
        check(hl == lang, f"[{lang}] html lang attribute", hl)
        check(needle in h1, f"[{lang}] hero h1 translated", h1[:60])
        check(ttl != en_title and (title is None or ttl == title), f"[{lang}] document.title translated", ttl[:60])
        check(f"lang={lang}" in url, f"[{lang}] URL updated with ?lang", url)
        check(len(bad) == 0, f"[{lang}] all data-i18n elements translated (no raw keys)", str(bad[:5]))
        if lang == "ko":
            await page.screenshot(path=str(SHOTS / "e2e-ko.png"))
            drop = await page.inner_text("#dropzone h2")
            check(drop == "음성·영상 파일을 여기에 놓으세요", "[ko] dropzone title", drop)
            labels = await page.eval_on_selector_all(".settings .setting-label, .settings label", "els => els.map(e => e.textContent.trim())")
            check(labels == ["모델", "말한 언어", "작업"], "[ko] settings labels", str(labels))
            tasks = await page.eval_on_selector_all("#taskSelect option", "els => els.map(e => e.textContent.trim())")
            check(tasks == ["전사 · 원래 언어 그대로", "영어로 번역"], "[ko] task options", str(tasks))
            check(await page.inner_text("#chooseFileBtn") == "파일 선택", "[ko] choose button")
            seg_label = await page.inner_text(".seg-label")
            check("타임스탬프" in seg_label, "[ko] segment label translated", seg_label[:40])
    # back to English
    await page.select_option("#langSelect", "en")
    await page.wait_for_timeout(100)
    check(await page.title() == en_title and await page.inner_text("h1") == en_h1, "switch back to English restores title/h1")
    check("lang=en" in page.url, "URL has lang=en after switching back")

    # ?lang= direct
    p2 = await ctx.new_page()
    wire(p2, "lang-url")
    await p2.goto(BASE_URL + "index.html?lang=ja", wait_until="load")
    await p2.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
    check(await p2.evaluate("document.documentElement.lang") == "ja" and "文字起こし" in await p2.inner_text("h1"), "?lang=ja direct URL gives Japanese UI")
    await p2.close()
    # navigator.language detection in a fresh context (ko-KR) of the same browser
    ctx3 = await browser.new_context(locale="ko-KR", viewport={"width": 1280, "height": 900})
    await ctx3.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
    p3 = await ctx3.new_page()
    wire(p3, "locale-ko")
    await p3.goto(BASE_URL + "index.html", wait_until="load")
    await p3.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
    check(await p3.evaluate("document.documentElement.lang") == "ko" and "전사" in await p3.inner_text("h1"),
          "navigator.language=ko-KR auto-selects Korean UI")
    await p3.close()
    await ctx3.close()
    return True


async def test_first_transcription(pw, ctx, page):
    section("D. First transcription — Whisper Tiny, auto-detect (sample-jfk.wav)")
    await goto_idle(page)
    await set_controls(page, lang="auto", task="transcribe", model="tiny")
    hf_before = len(hf_requests())
    req_before = len(requests_log)
    t0 = time.monotonic()
    # record every step-state change inside the page (the WASM inference blocks the main thread,
    # so polling from outside cannot observe the short Detect / Transcribe phases)
    await page.evaluate("""() => {
        window.__stepLog = [];
        const names = ['Decode','Model','Detect','Transcribe'];
        const snap = () => window.__stepLog.push(names.map(n => document.getElementById('step' + n).dataset.state).join(','));
        snap();
        window.__stepObs = new MutationObserver(snap);
        names.forEach(n => window.__stepObs.observe(document.getElementById('step' + n), {attributes: true, attributeFilter: ['data-state']}));
    }""")
    await page.set_input_files("#fileInput", str(FIX / "sample-jfk.wav"))

    # Poll processing steps for progress evidence
    saw_model_active = False
    saw_partial = False
    saw_detect_active = False
    saw_transcribe_active = False
    max_pct = 0.0
    samples = []
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        st = await page.evaluate("""() => {
            const g = n => document.getElementById('step' + n).dataset.state;
            const m = document.getElementById('stepModel');
            const f = m.querySelector('.progress-fill');
            return {
                result: document.getElementById('panelResult').classList.contains('active'),
                error: document.getElementById('panelError').classList.contains('active'),
                steps: [g('Decode'), g('Model'), g('Detect'), g('Transcribe')],
                modelMeta: m.querySelector('.step-meta').textContent,
                fill: f.style.width,
                proc: document.getElementById('panelProcessing').classList.contains('active'),
            };
        }""")
        if st["steps"][1] == "active":
            saw_model_active = True
            if "MB" in st["modelMeta"]:
                m = re.match(r"([\d.]+) / (\d+) MB", st["modelMeta"])
                if m and float(m.group(1)) > 0 and float(m.group(1)) < float(m.group(2)):
                    saw_partial = True
                samples.append(st["modelMeta"])
                pct = float(st["fill"].rstrip("%") or 0)
                max_pct = max(max_pct, pct)
        if st["steps"][2] == "active":
            saw_detect_active = True
        if st["steps"][3] == "active":
            saw_transcribe_active = True
        if st["result"] or st["error"]:
            break
        await page.wait_for_timeout(80)
    step_log = await page.evaluate("window.__stepLog")
    saw_detect_active = saw_detect_active or any(s.split(",")[2] == "active" for s in step_log)
    saw_transcribe_active = saw_transcribe_active or any(s.split(",")[3] == "active" for s in step_log)
    log(f"    step log: {' | '.join(step_log)}")
    check(saw_model_active, "step 2 (model) becomes active during download")
    check(saw_partial and max_pct > 0, "model download progress shows MB + percent fill", f"max={max_pct:.1f}% samples={samples[:3]}")
    check(saw_detect_active, "step 3 (language detect) becomes active for auto-detect")
    check(saw_transcribe_active, "step 4 (transcribe) becomes active")
    check(step_log[-1] == "done,done,done,done", "all four steps finish in done state", step_log[-1])
    check(await on_result(page), "result panel shown after processing")
    check(time.monotonic() - t0 < 90, "first run completes within 90 s", f"{time.monotonic()-t0:.1f}s")
    check(await page.evaluate("document.getElementById('stepModel').dataset.state") == "done", "model step ends in done state")
    check(await page.evaluate("document.getElementById('stepTranscribe').dataset.state") == "done", "transcribe step ends in done state")
    detect_meta = await page.inner_text("#stepDetect .step-meta")
    check("English" in detect_meta, "detected language shown on step", detect_meta)

    meta = await page.inner_text("#resultMeta")
    check("sample-jfk.wav" in meta and "Whisper Tiny" in meta and "WebAssembly" in meta, "result meta (file, model, engine)", meta)
    check(await stat(page, "language") == "English (auto-detected)", "stat language: English (auto-detected)")
    check("11" in await stat(page, "duration"), "stat duration ~11s", await stat(page, "duration"))
    check(await stat(page, "model") == "Whisper Tiny" and await stat(page, "engine") == "WebAssembly", "stats model/engine")
    check(await stat(page, "segments") == "1" and int(await stat(page, "words")) >= 20, "stats segments=1, words>=20")
    check((await stat(page, "time")).endswith("s"), "stat time in seconds", await stat(page, "time"))

    texts = await seg_texts(page)
    joined = " ".join(texts)
    check(len(texts) == 1 and "fellow Americans" in joined and "ask what you can do for your country" in joined,
          "transcript text matches JFK sample", joined[:90])
    times = await seg_times(page)
    check(times == ["00:00 → 00:11"], "timestamp row 00:00 → 00:11", str(times))
    await page.screenshot(path=str(SHOTS / "e2e-result-en.png"))

    # editing reflected in exports
    edited = texts[0].strip() + " [edited]"
    ta = page.locator(".seg-text").first
    await ta.fill(edited)
    await page.wait_for_timeout(100)

    # TXT
    fname, txt = await download(page, "#btnDownloadTxt", "e2e-result.txt")
    check(fname == "sample-jfk.txt", "TXT filename sample-jfk.txt", fname)
    check(txt == edited, "TXT content = edited transcript (plain text)", txt[:80])
    # SRT
    fname, srt = await download(page, "#btnDownloadSrt", "e2e-result.srt")
    check(fname == "sample-jfk.srt", "SRT filename sample-jfk.srt", fname)
    srt_ok = srt.startswith("1\n00:00:00,000 --> 00:00:11,000\n" + edited) and "\n" in srt and "WEBVTT" not in srt
    check(srt_ok, "SRT format: index, HH:MM:SS,mmm --> ... and edited text", repr(srt[:80]))
    # VTT
    fname, vtt = await download(page, "#btnDownloadVtt", "e2e-result.vtt")
    check(fname == "sample-jfk.vtt", "VTT filename sample-jfk.vtt", fname)
    check(vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:11.000\n" + edited), "VTT format: WEBVTT header + dotted milliseconds", repr(vtt[:80]))

    # clipboard
    await page.click("#btnCopy")
    await page.wait_for_timeout(250)
    clip = await page.evaluate("navigator.clipboard.readText()")
    toast = await page.inner_text("#toast")
    check(clip == edited, "copy puts edited transcript on clipboard", clip[:60])
    check("copied" in toast.lower(), "copy toast feedback", toast)

    # cache evidence
    cached = await page.evaluate("document.getElementById('modelTiny').classList.contains('is-cached')")
    check(cached is True, "Tiny shows Cached badge after first run")
    keys = await page.evaluate("caches.keys()")
    check(keys == ["transformers-cache"], "Cache Storage contains transformers-cache only", str(keys))
    cache_urls = await page.evaluate("caches.open('transformers-cache').then(c => c.keys()).then(k => k.map(r => r.url))")
    has_enc = any(u.endswith("/onnx/encoder_model_quantized.onnx") for u in cache_urls)
    has_dec = any(u.endswith("/onnx/decoder_model_merged_quantized.onnx") for u in cache_urls)
    has_tok = any(u.endswith("/tokenizer.json") for u in cache_urls)
    check(has_enc and has_dec and has_tok, "cache holds encoder + decoder + tokenizer files", f"{len(cache_urls)} entries")
    check(all(urlparse(u).netloc in ("huggingface.co",) or urlparse(u).netloc.endswith(".hf.co") for u in cache_urls),
          "cached files came from huggingface.co")

    # network audit for this phase
    phase = requests_log[req_before:]
    methods = sorted(set(r["method"] for r in phase))
    check(methods == ["GET"], "first run: only GET requests", str(methods))
    check(any(r["host"] == "huggingface.co" for r in phase), f"first run downloads model from huggingface.co ({len(hf_requests()) - hf_before} reqs)")
    check(not any("sample-jfk" in r["url"] for r in phase), "no request URL contains the audio file name")
    return True


async def test_second_cached_ko(pw, ctx, page):
    section("E. Second run — cached model, Korean auto-detect (sample-ko.wav)")
    await page.click("#btnNew")
    await page.wait_for_selector("#panelIdle.active", timeout=5000)
    check(await page.evaluate("document.getElementById('segList').children.length") == 0, "new file clears previous transcript")
    hf_before = len(hf_requests())
    req_before = len(requests_log)
    await set_controls(page, lang="auto", task="transcribe")
    t0 = time.monotonic()
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
    # watch model step meta while running
    metas = []
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        done = await on_result(page) or await on_error(page)
        try:
            metas.append(await page.inner_text("#stepModel .step-meta"))
        except Exception:
            pass
        if done:
            break
        await page.wait_for_timeout(80)
    check(await on_result(page), "second run completes")
    model_meta = await page.inner_text("#stepModel .step-meta")
    check("Cached" in model_meta, "model step reports cached load", model_meta)
    elapsed = time.monotonic() - t0
    check(elapsed < 30, "cached run is fast (<30 s)", f"{elapsed:.1f}s")
    phase = requests_log[req_before:]
    phase_hf = [r for r in phase if r["host"] == "huggingface.co"]
    check(len(phase_hf) == 0, "second run makes zero huggingface.co requests (served from cache)", f"{len(phase_hf)}")
    check(await stat(page, "language") == "Korean (auto-detected)", "stat language: Korean (auto-detected)", await stat(page, "language"))
    texts = await seg_texts(page)
    joined = " ".join(texts)
    check("안녕하세요" in joined and "신제품" in joined and "일정" in joined, "Korean transcript text", joined[:80])
    check("7.4" in await stat(page, "duration"), "stat duration 7.4s", await stat(page, "duration"))
    wc = await stat(page, "words")
    check(wc.isdigit() and int(wc) >= 5, "Korean word count", wc)
    await page.screenshot(path=str(SHOTS / "e2e-result-ko.png"))
    fname, vtt = await download(page, "#btnDownloadVtt", "e2e-result-ko.vtt")
    check(fname == "sample-ko.vtt" and "WEBVTT" in vtt and "안녕하세요" in vtt and ".000 --> " in vtt, "Korean VTT download", repr(vtt[:70]))
    fname, srt = await download(page, "#btnDownloadSrt", "e2e-result-ko.srt")
    check(fname == "sample-ko.srt" and "00:00:00,000 --> 00:00:07," in srt and "안녕하세요" in srt, "Korean SRT download", repr(srt[:70]))
    return True


async def test_translate(pw, ctx, page):
    section("F. Explicit language + Translate to English (sample-ko.wav → en)")
    await goto_idle(page)
    await set_controls(page, lang="ko", task="translate")
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
    check(await wait_done(page, timeout=60000), "translate run completes")
    check(await stat(page, "language") == "Korean", "explicit language shown without (auto-detected)", await stat(page, "language"))
    detect_meta = await page.inner_text("#stepDetect .step-meta")
    check(detect_meta.strip() == "Korean", "detect step shows the chosen language", detect_meta)
    texts = await seg_texts(page)
    joined = " ".join(texts)
    has_hangul = bool(re.search(r"[\uac00-\ud7a3]", joined))
    check(len(texts) >= 1 and "Hello" in joined and not has_hangul, "translated output is English (no Hangul)", joined[:90])
    low = joined.lower()
    check("product" in low or "today" in low, "translation mentions the product/today", joined[:90])
    fname, srt = await download(page, "#btnDownloadSrt", "e2e-result-translate.srt")
    blocks = re.findall(r"(?m)^\d+\n\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}\n", srt)
    check(fname == "sample-ko.srt" and len(blocks) == len(texts), "multi-segment SRT block count matches segments", f"blocks={len(blocks)} segs={len(texts)}")
    check(srt.startswith("1\n00:00:00,000 --> "), "SRT starts at index 1, 00:00:00,000")
    check(not re.search(r"[\uac00-\ud7a3]", srt), "SRT has no Korean characters (translated)")
    await goto_idle(page)
    await set_controls(page, lang="auto", task="transcribe")
    return True


async def test_base_model(pw, ctx, page):
    section("G. Whisper Base model (sample-en.mp3, auto)")
    await goto_idle(page)
    await page.click("#modelBase")
    await page.wait_for_timeout(150)
    check(await page.get_attribute("#modelBase", "aria-pressed") == "true" and await page.get_attribute("#modelTiny", "aria-pressed") == "false",
          "Base model selected")
    check(await page.evaluate("document.getElementById('modelBase').classList.contains('is-cached')") is False, "Base not cached yet")
    hf_before = len(hf_requests())
    req_before = len(requests_log)
    t0 = time.monotonic()
    await page.set_input_files("#fileInput", str(FIX / "sample-en.mp3"))
    check(await wait_done(page, timeout=240000), "Base transcription completes")
    elapsed = time.monotonic() - t0
    check(elapsed < 120, "Base first run completes within 120 s", f"{elapsed:.1f}s")
    meta = await page.inner_text("#resultMeta")
    check("Whisper Base" in meta and "sample-en.mp3" in meta and "WebAssembly" in meta, "result meta shows Whisper Base + MP3", meta)
    check(await stat(page, "model") == "Whisper Base", "stat model Whisper Base")
    check(await stat(page, "language") == "English (auto-detected)", "language English auto-detected")
    joined = " ".join(await seg_texts(page))
    check("Hello everyone" in joined and "marketing plan" in joined and "launch schedule" in joined, "Base transcript accurate", joined[:100])
    check("7" in await stat(page, "duration"), "duration ~7 s", await stat(page, "duration"))
    check(await page.evaluate("document.getElementById('modelBase').classList.contains('is-cached')") is True, "Base shows Cached badge after download")
    cache_urls = await page.evaluate("caches.open('transformers-cache').then(c => c.keys()).then(k => k.map(r => r.url))")
    check(any(u.endswith("/whisper-base/resolve/main/onnx/encoder_model_quantized.onnx") for u in cache_urls), "cache holds whisper-base encoder")
    check(any(u.endswith("/whisper-base/resolve/main/onnx/decoder_model_merged_quantized.onnx") for u in cache_urls), "cache holds whisper-base decoder")
    phase = requests_log[req_before:]
    check(any(r["host"] == "huggingface.co" for r in phase), f"Base model downloaded from huggingface.co ({len(hf_requests()) - hf_before} reqs)")
    await page.screenshot(path=str(SHOTS / "e2e-result-base.png"))
    # switch back to tiny for the remaining runs
    await goto_idle(page)
    await page.click("#modelTiny")
    await page.wait_for_timeout(100)
    return True


async def test_formats(pw, ctx, page):
    section("H. Input formats matrix (Tiny, auto)")
    cases = [
        ("sample-ko.m4a", "Korean", ["안녕하세요", "신제품"]),
        ("sample-ko.ogg", "Korean", ["안녕하세요"]),
        ("sample-ko.webm", "Korean", ["안녕하세요"]),
        ("sample-ko.mov", "Korean", ["안녕하세요"]),
        ("sample-video.mp4", "English", ["Hello everyone", "marketing plan"]),
        ("sample-ja.mp3", "Japanese", ["こんにちは", "製品"]),
    ]
    for fname, lang, needles in cases:
        await goto_idle(page)
        await set_controls(page, lang="auto", task="transcribe")
        hf_before = len(hf_requests())
        await page.set_input_files("#fileInput", str(FIX / fname))
        ok = await wait_done(page, timeout=90000)
        joined = " ".join(await seg_texts(page)) if ok else ""
        lang_stat = await stat(page, "language") if ok else ""
        dur = await stat(page, "duration") if ok else ""
        found = all(n in joined for n in needles)
        check(ok and lang_stat == f"{lang} (auto-detected)" and found and "s" in dur and dur != "0.0s",
              f"{fname} → {lang} transcript ({'/'.join(needles)})", f"lang={lang_stat} dur={dur} text={joined[:70]}")
        check(len(hf_requests()) == hf_before, f"{fname}: no model re-download", f"{len(hf_requests()) - hf_before} hf reqs")
    await goto_idle(page)
    return True


async def test_errors(pw, ctx, page):
    section("I. Error handling, retry, recovery")
    txt = OUT / "notes.txt"
    txt.write_text("this is not audio", encoding="utf-8")
    empty = OUT / "empty.mp3"
    empty.write_bytes(b"")
    broken = OUT / "broken.wav"
    broken.write_bytes(b"RIFF" + b"\x00\x01\x02\x03" * 500 + b"WAVEfmt broken")

    # 1) unsupported type
    await set_input_files_safe(page, txt)
    check(await page.wait_for_selector("#panelError.active", timeout=10000) is not None, "unsupported file → error panel")
    msg = await page.inner_text("#errorMsg")
    check("MP3" in msg and "supported" in msg.lower() and "file type" in msg.lower(), "unsupported error message", msg[:80])
    check(await page.is_visible("#btnRetry") is False, "retry hidden when no valid file was accepted")
    await page.screenshot(path=str(SHOTS / "e2e-error.png"))
    await page.click("#btnErrorNew")
    await page.wait_for_selector("#panelIdle.active", timeout=5000)

    # 2) empty file
    await set_input_files_safe(page, empty)
    await page.wait_for_selector("#panelError.active", timeout=10000)
    msg = await page.inner_text("#errorMsg")
    check("empty" in msg.lower(), "empty file error message", msg[:80])
    await page.click("#btnErrorNew")
    await page.wait_for_selector("#panelIdle.active", timeout=5000)

    # 3) corrupt audio → decode error
    await set_input_files_safe(page, broken)
    await page.wait_for_selector("#panelError.active", timeout=30000)
    msg = await page.inner_text("#errorMsg")
    check("decode" in msg.lower(), "corrupt audio decode error", msg[:80])
    check(await page.is_visible("#btnRetry") is True, "retry button visible for a valid-but-corrupt file")
    # retry same file → error again
    await page.click("#btnRetry")
    await page.wait_for_selector("#panelProcessing.active", timeout=5000)
    await page.wait_for_selector("#panelError.active", timeout=30000)
    msg2 = await page.inner_text("#errorMsg")
    check("decode" in msg2.lower(), "retry re-attempts and reports the decode error again")
    await page.click("#btnErrorNew")
    await page.wait_for_selector("#panelIdle.active", timeout=5000)

    # 4) recovery: valid MP3 after errors (Tiny cached)
    await set_controls(page, lang="auto", task="transcribe", model="tiny")
    await set_input_files_safe(page, FIX / "sample-ko.mp3")
    ok = await wait_done(page, timeout=90000)
    joined = " ".join(await seg_texts(page)) if ok else ""
    check(ok and "안녕하세요" in joined and await stat(page, "language") == "Korean (auto-detected)", "recovery: valid MP3 transcribes after errors", joined[:70])
    await goto_idle(page)
    return True


async def set_input_files_safe(page, path):
    await page.set_input_files("#fileInput", str(path))


async def test_cancel(pw, port):
    section("J. Cancel flow and recovery (fresh context, during model download)")
    browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
    ctx = await browser.new_context(locale="en-US", viewport={"width": 1360, "height": 950}, accept_downloads=True)
    await ctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
    page = await ctx.new_page()
    wire(page, "cancel")
    await page.goto(BASE_URL + "index.html?lang=en", wait_until="load")
    await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
    await page.set_input_files("#fileInput", str(FIX / "sample-jfk.wav"))
    await page.wait_for_selector("#panelProcessing.active", timeout=5000)
    # cancel while the model is still downloading (non-blocking network phase)
    await page.wait_for_function("document.querySelector('#stepModel .step-meta').textContent.includes('MB')", timeout=30000)
    meta_at_cancel = await page.inner_text("#stepModel .step-meta")
    await page.click("#btnCancel")
    await page.wait_for_selector("#panelIdle.active", timeout=5000)
    check(True, "cancel during model download returns to idle", meta_at_cancel)
    await page.wait_for_timeout(8000)
    check(await page.evaluate("document.getElementById('panelIdle').classList.contains('active')") is True
          and await on_result(page) is False and await on_error(page) is False,
          "cancelled run is discarded (still idle after background work would finish)")
    check(await page.evaluate("document.getElementById('segList').children.length") == 0, "cancelled run leaves no transcript rows")
    # run again after cancel (model finished downloading in the background / cache)
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.mp3"))
    ok = await wait_done(page, timeout=90000)
    joined = " ".join(await seg_texts(page)) if ok else ""
    check(ok and "안녕하세요" in joined, "run works after cancel", joined[:70])
    check(await page.evaluate("document.getElementById('modelTiny').classList.contains('is-cached')") is True,
          "model became cached after cancelled run completed in background")
    await browser.close()
    return True


async def test_webgpu_fallback(pw, port):
    section("K2. WebGPU resilience: software / broken adapters are skipped; a mid-run GPU failure reloads to WebAssembly")

    async def fresh_page(tag, init_js):
        browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1360, "height": 950}, accept_downloads=True)
        await ctx.add_init_script(init_js)
        page = await ctx.new_page()
        wire(page, tag)
        await page.goto(BASE_URL + "index.html?lang=en", wait_until="load")
        await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
        await page.wait_for_timeout(300)
        return browser, ctx, page

    # --- A1) software adapter (SwiftShader-like) is skipped without even requesting a device
    b, c, page = await fresh_page("webgpu-software", """
        window.__deviceRequested = false;
        const fakeAdapter = {
            features: { has: () => false },
            info: { vendor: 'google', architecture: 'swiftshader', description: 'software' },
            requestDevice: async () => { window.__deviceRequested = true; return { destroy(){} }; },
        };
        Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => fakeAdapter } });
    """)
    check("WebAssembly" in await page.inner_text("#engineLine"), "software WebGPU adapter skipped → WebAssembly engine", await page.inner_text("#engineLine"))
    check(await page.evaluate("window.__deviceRequested") is False, "software adapter never gets requestDevice() called")
    check("45 MB" in await page.inner_text("#modelTinySub"), "software-skip keeps WebAssembly size label (45 MB)")
    await b.close()

    # --- A2) adapter exists but requestDevice throws → probe keeps WASM, run succeeds normally
    b, c, page = await fresh_page("webgpu-probe", """
        const fakeAdapter = {
            features: { has: () => false },
            info: { vendor: 'test', architecture: 'fake', description: 'fake gpu' },
            requestDevice: async () => { throw new Error('fake WebGPU device unavailable'); },
        };
        Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => fakeAdapter } });
    """)
    check("WebAssembly" in await page.inner_text("#engineLine"), "broken WebGPU adapter rejected by probe → WebAssembly engine", await page.inner_text("#engineLine"))
    check("45 MB" in await page.inner_text("#modelTinySub"), "probe rejection keeps WebAssembly size label (45 MB)", await page.inner_text("#modelTinySub"))
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
    check(await wait_done(page, timeout=120000) and await on_result(page), "run completes on WebAssembly without ever touching the broken GPU")
    joined = " ".join(await seg_texts(page))
    check("안녕하세요" in joined and "WebAssembly" in await page.inner_text("#resultMeta"), "transcript correct on probed WebAssembly path", joined[:50])
    check("device=" not in page.url, "no reload needed when the probe already rejected WebGPU")
    await b.close()

    # --- B) fake adapter whose requestDevice succeeds → WebGPU chosen → ORT fails → reload with ?device=wasm
    b, c, page = await fresh_page("webgpu-fallback", """
        const fakeDevice = { destroy(){}, features: { has: () => false }, limits: {} };
        const fakeAdapter = {
            features: { has: () => false },
            info: { vendor: 'test', architecture: 'fake', description: 'fake gpu' },
            requestDevice: async () => fakeDevice,
        };
        Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => fakeAdapter } });
    """)
    check("WebGPU" in await page.inner_text("#engineLine"), "usable WebGPU adapter → engine line shows WebGPU", await page.inner_text("#engineLine"))
    check("124 MB" in await page.inner_text("#modelTinySub") and "210 MB" in await page.inner_text("#modelBaseSub"),
          "WebGPU model size labels (124 / 210 MB)", f"{await page.inner_text('#modelTinySub')} | {await page.inner_text('#modelBaseSub')}")
    t0 = time.monotonic()
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
    # the broken GPU makes the WebGPU pipeline fail; the WASM fallback inside the same page then fails too
    # (ONNX Runtime stays poisoned), so the app reloads itself with ?device=wasm&fallback=1
    await page.wait_for_url(lambda u: "device=wasm" in u, timeout=90000)
    await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
    check(True, "app reloads with ?device=wasm after WebGPU failure", f"{time.monotonic()-t0:.1f}s")
    await page.wait_for_function("() => !location.search.includes('fallback')", timeout=8000)
    await page.wait_for_function("() => document.getElementById('toast').classList.contains('show')", timeout=8000)
    toast = await page.inner_text("#toast")
    check("WebAssembly" in toast, "fallback toast shown after reload", toast[:80])
    check("device=wasm" in page.url and "fallback=" not in page.url, "URL keeps device=wasm and consumes fallback flag", page.url)
    check("WebAssembly" in await page.inner_text("#engineLine") and "45 MB" in await page.inner_text("#modelTinySub"),
          "after reload: WebAssembly engine + 45 MB label", await page.inner_text("#engineLine"))
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
    check(await wait_done(page, timeout=120000) and await on_result(page), "re-upload after automatic reload completes")
    meta = await page.inner_text("#resultMeta")
    joined = " ".join(await seg_texts(page))
    check("WebAssembly" in meta and "Whisper Tiny" in meta, "result reports WebAssembly after reload fallback", meta)
    check("안녕하세요" in joined and await stat(page, "engine") == "WebAssembly", "transcript correct after reload fallback", joined[:60])
    check(await page.evaluate("document.getElementById('modelTiny').classList.contains('is-cached')") is True, "Tiny cached badge after fallback download")
    log(f"    fallback scenario completed in {time.monotonic() - t0:.1f}s")
    await b.close()
    return True


async def test_mobile(pw):
    section("K. Mobile layout (390×844, ko-KR locale)")
    browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
    ctx = await browser.new_context(locale="ko-KR", viewport={"width": 390, "height": 844}, accept_downloads=True)
    await ctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
    page = await ctx.new_page()
    wire(page, "mobile")
    await page.goto(BASE_URL + "index.html", wait_until="load")
    await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=15000)
    check(await page.evaluate("document.documentElement.lang") == "ko", "mobile locale ko-KR → Korean UI")
    overflow = await page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    check(overflow <= 1, "no horizontal overflow on mobile (idle)", f"overflow={overflow}px")
    check(await page.is_visible("#navToggle") is True, "hamburger visible on mobile")
    check(await page.is_visible("#siteNav") is False, "nav hidden until toggled")
    await page.click("#navToggle")
    await page.wait_for_timeout(150)
    check(await page.is_visible("#siteNav") is True, "nav opens on toggle")
    await page.click("#navToggle")
    await page.wait_for_timeout(150)
    check(await page.is_visible("#siteNav") is False, "nav closes on second toggle")
    cols = await page.evaluate("getComputedStyle(document.querySelector('.settings')).gridTemplateColumns")
    check(" " not in cols.strip(), "settings stack into one column", cols)
    await page.screenshot(path=str(SHOTS / "e2e-mobile-ko.png"), full_page=False)
    # scroll to tool and run a transcription on mobile
    await page.evaluate("document.getElementById('tool').scrollIntoView()")
    await page.wait_for_timeout(200)
    await page.set_input_files("#fileInput", str(FIX / "sample-ko.mp3"))
    ok = await wait_done(page, timeout=180000)
    check(ok, "mobile transcription completes")
    joined = " ".join(await seg_texts(page)) if ok else ""
    check("안녕하세요" in joined, "mobile Korean transcript", joined[:60])
    overflow2 = await page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    check(overflow2 <= 1, "no horizontal overflow on mobile (result)", f"overflow={overflow2}px")
    btns = await page.evaluate("""() => {
        const vw = window.innerWidth;
        return Array.from(document.querySelectorAll('.result-actions button')).map(b => {
            const r = b.getBoundingClientRect();
            return {id: b.id, w: r.width, h: r.height, left: r.left, right: r.right, vw};
        });
    }""")
    check(len(btns) == 4 and all(b["w"] > 60 and b["h"] >= 36 and b["left"] >= 0 and b["right"] <= btns[0]["vw"] + 1 for b in btns),
          "all 4 export buttons fit inside 390px viewport", str([(b["id"], round(b["w"])) for b in btns]))
    ta_ok = await page.evaluate("(() => { const t = document.querySelector('.seg-text'); const r = t.getBoundingClientRect(); return t.value.length > 5 && r.width > 200 && r.height > 20; })()")
    check(ta_ok is True, "mobile transcript textarea visible with text")
    await page.screenshot(path=str(SHOTS / "e2e-mobile-result.png"))
    await page.evaluate("document.getElementById('panelResult').scrollIntoView()")
    await page.wait_for_timeout(150)
    await page.screenshot(path=str(SHOTS / "e2e-mobile-result.png"))
    await browser.close()
    return True


def test_final_audit():
    section("L. Final network, storage & error audit")
    non_get = [r for r in requests_log if r["method"] not in ("GET", "HEAD", "OPTIONS")]
    check(len(non_get) == 0, "zero non-GET requests (no POST/PUT uploads)", str([(r['method'], r['url'][:80]) for r in non_get[:3]]))
    check(not any(r["post"] for r in requests_log), "zero requests with a request body")
    bad_hosts = sorted(set(r["host"] for r in requests_log if not allowed_host(r["host"])))
    check(not bad_hosts, "only allowed hosts contacted (local server, huggingface.co, *.hf.co)", str(bad_hosts))
    named = [r["url"] for r in requests_log if re.search(r"sample-|fixtures|\.wav|\.mp3|\.m4a|\.ogg|\.mp4|\.mov|\.webm", r["url"], re.I)]
    check(not named, "no request URL mentions a fixture/audio file", str(named[:2]))
    hosts = sorted(set(urlparse(r["url"]).netloc for r in requests_log if r["host"]))
    log(f"    hosts contacted: {hosts}")
    log(f"    total requests: {len(requests_log)} (huggingface.co: {len(hf_requests())})")
    check(len(console_errors) == 0, "zero console errors", "; ".join(console_errors[:3]))
    check(len(page_errors) == 0, "zero page errors", "; ".join(page_errors[:3]))
    check(len(failed_requests) == 0, "zero failed requests", "; ".join(failed_requests[:3]))
    check(len(bad_responses) == 0, "zero HTTP 4xx/5xx responses", "; ".join(bad_responses[:3]))
    dls = sorted(set(downloads))
    check(dls == ["sample-jfk.srt", "sample-jfk.txt", "sample-jfk.vtt", "sample-ko.srt", "sample-ko.vtt"],
          "downloaded files list as expected", str(dls))
    check(not any(d.startswith("blob:") or d.startswith("filesystem:") for d in [r["url"] for r in requests_log]),
          "no blob/file requests in log")


async def main():
    global BASE_URL
    with Server(ROOT) as port:
        BASE_URL = f"http://127.0.0.1:{port}/"
        log(f"serving {ROOT} at {BASE_URL}")
        test_static_and_seo()
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            ctx = await browser.new_context(viewport={"width": 1360, "height": 950}, accept_downloads=True, locale="en-US")
            await ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=f"http://127.0.0.1:{port}")
            await ctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
            page = await ctx.new_page()
            wire(page, "main")
            try:
                await test_initial(pw, ctx, page)
                await test_languages(browser, ctx, page)
                await test_first_transcription(pw, ctx, page)
                await test_second_cached_ko(pw, ctx, page)
                await test_translate(pw, ctx, page)
                await test_base_model(pw, ctx, page)
                await test_formats(pw, ctx, page)
                await test_errors(pw, ctx, page)
                cookies = await ctx.cookies()
                check(len(cookies) == 0, "no cookies set in main context", str(cookies[:1]))
                ls = await page.evaluate("localStorage.length")
                ss = await page.evaluate("sessionStorage.length")
                check(ls == 0 and ss == 0, "localStorage & sessionStorage empty in main context", f"{ls}/{ss}")
                ck = await page.evaluate("caches.keys()")
                check(ck == ["transformers-cache"], "Cache Storage only holds transformers-cache", str(ck))
            finally:
                await browser.close()
            await test_cancel(pw, port)
            await test_webgpu_fallback(pw, port)
            await test_mobile(pw)
        test_final_audit()

    passed = sum(1 for ok, _, _ in results if ok)
    total = len(results)
    log("")
    log(f"E2E RESULT: {passed}/{total} passed in {time.monotonic() - START:.1f}s")
    if passed != total:
        log("FAILED CHECKS:")
        for ok, label, detail in results:
            if not ok:
                log(f"  - {label} — {detail}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
