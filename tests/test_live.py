#!/usr/bin/env python3
"""WaveOrbit live end-to-end test against the GitHub Pages deployment.

Requires network access. Forcing the WebAssembly path (navigator.gpu removed) so the test
is deterministic. Real speech fixtures are uploaded through the real UI; the model is
downloaded from huggingface.co on the first run and served from the browser cache later.

    FONTCONFIG_FILE=/workspace/work/ocr-tool/tests_dev/fonts.conf \
    LD_LIBRARY_PATH=/workspace/.tmp/sysroot/usr/lib/x86_64-linux-gnu \
    python3 tests/test_live.py
"""
import asyncio
import json
import pathlib
import re
import sys
import time
import urllib.request
import urllib.error
import warnings
from urllib.parse import urlparse

warnings.filterwarnings("ignore")
from playwright.async_api import async_playwright

BASE = "https://runlocaltools.com/WaveOrbit/"
ROOT = pathlib.Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
SHOTS = ROOT.parent / "screenshots"
OUT = ROOT.parent / "test-output"
SHOTS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

results = []
console_errors = []
page_errors = []
failed_requests = []
bad_responses = []
requests_log = []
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
    return host == "runlocaltools.com" or host == "huggingface.co" or host.endswith(".hf.co")


def wire(page, tag):
    page.on("console", lambda m: console_errors.append(f"[{tag}] {m.text[:300]}") if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errors.append(f"[{tag}] {str(e)[:400]}"))
    page.on("requestfailed", lambda r: failed_requests.append(f"[{tag}] {r.method} {r.url[:160]} {r.failure}"))

    def on_req(r):
        parsed = urlparse(r.url)
        requests_log.append({"tag": tag, "method": r.method, "url": r.url, "host": parsed.netloc,
                             "resource": r.resource_type, "post": bool(r.post_data)})

    def on_resp(resp):
        # GitHub Pages returns 404 for the missing-page probe on purpose
        if resp.status >= 400 and "does-not-exist-waveorbit" not in resp.url:
            bad_responses.append(f"[{tag}] {resp.status} {resp.url[:160]}")

    page.on("request", on_req)
    page.on("response", on_resp)


def http_get(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:  # noqa
        return 0, str(e).encode()


async def on_result(page):
    return await page.evaluate("document.getElementById('panelResult').classList.contains('active')")


async def on_error(page):
    return await page.evaluate("document.getElementById('panelError').classList.contains('active')")


async def goto_idle(page):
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


async def download(page, selector, filename):
    async with page.expect_download(timeout=20000) as info:
        await page.click(selector)
    d = await info.value
    target = OUT / filename
    await d.save_as(str(target))
    return d.suggested_filename, target.read_text(encoding="utf-8")


def hf_requests():
    return [r for r in requests_log if r["host"].lower() == "huggingface.co"]


def test_http():
    section("A. Live pages & assets (HTTP)")
    assets = {
        "": b"<title>WaveOrbit",
        "index.html": b"WaveOrbit",
        "faq.html": b"Frequently asked questions",
        "about.html": b"About WaveOrbit",
        "privacy.html": b"Privacy Policy",
        "robots.txt": b"Sitemap: https://runlocaltools.com/WaveOrbit/sitemap.xml",
        "sitemap.xml": b"https://runlocaltools.com/WaveOrbit/faq.html",
        "THIRD_PARTY_LICENSES.md": b"OpenAI Whisper",
        "README.md": b"WaveOrbit",
        "assets/app.js": b"pipeline(",
        "assets/style.css": b":root",
        "assets/favicon.svg": b"<svg",
        "assets/og-image.png": b"\x89PNG",
        "assets/vendor/transformers/transformers.min.js": b"pipeline",
        "assets/vendor/transformers/LICENSE": b"Apache License",
        "assets/vendor/ort/ort-wasm-simd-threaded.jsep.mjs": b"",
    }
    for path, marker in assets.items():
        status, body = http_get(BASE + path)
        ok = status == 200 and (marker in body if marker else len(body) > 1000)
        check(ok, f"GET /{path} → 200 + marker", f"status={status} bytes={len(body)}")
    # the 21.6 MB wasm is verified through the browser below (HEAD here to keep the log small)
    req = urllib.request.Request(BASE + "assets/vendor/ort/ort-wasm-simd-threaded.jsep.wasm", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            status, clen = r.status, r.headers.get("Content-Length")
    except Exception as e:  # noqa
        status, clen = 0, str(e)
    check(status == 200 and clen and int(clen) > 20_000_000, "HEAD ort wasm → 200, ~21.6 MB", f"{status} {clen}")

    status, body = http_get(BASE + "does-not-exist-waveorbit.html")
    text = body.decode("utf-8", "ignore")
    check(status == 404 and "404" in text and "index.html#tool" in text, "missing URL → GitHub Pages 404 with custom 404.html", f"status={status}")

    status, sm = http_get(BASE + "sitemap.xml")
    locs = re.findall(r"<loc>(.*?)</loc>", sm.decode("utf-8", "ignore"))
    check(locs == ["https://runlocaltools.com/WaveOrbit/", "https://runlocaltools.com/WaveOrbit/faq.html",
                   "https://runlocaltools.com/WaveOrbit/about.html", "https://runlocaltools.com/WaveOrbit/privacy.html"],
          "live sitemap.xml lists the 4 URLs", ", ".join(locs))
    # the old GitHub Pages URL redirects to the custom domain path
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        r = opener.open(urllib.request.Request("https://2chil.github.io/WaveOrbit/", method="HEAD"), timeout=20)
        old_status, old_loc = r.status, r.headers.get("Location")
    except urllib.error.HTTPError as e:
        old_status, old_loc = e.code, e.headers.get("Location")
    except Exception as e:  # noqa
        old_status, old_loc = 0, str(e)
    check(old_status == 301 and old_loc and old_loc.rstrip("/") == "https://runlocaltools.com/WaveOrbit",
          "legacy 2chil.github.io/WaveOrbit/ 301-redirects to runlocaltools.com/WaveOrbit/", f"{old_status} {old_loc}")


async def main():
    test_http()
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1360, "height": 950}, accept_downloads=True)
        await ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin="https://runlocaltools.com")
        await ctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
        page = await ctx.new_page()
        wire(page, "live")

        section("B. Live page load (en, WASM forced)")
        await page.goto(BASE, wait_until="load")
        await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=20000)
        check(await page.title() == "WaveOrbit — Free Local Audio & Video Transcription in Your Browser (No Upload)", "live title")
        check("right in your browser" in await page.inner_text("h1"), "live hero h1")
        check("WebAssembly" in await page.inner_text("#engineLine"), "engine line shows WebAssembly", await page.inner_text("#engineLine"))
        check(await page.evaluate("document.querySelectorAll('#langSelectVoice option').length") == 100, "100 voice-language options")
        check(await page.evaluate("localStorage.length") == 0, "localStorage empty")
        check(await page.evaluate("caches.keys().then(k => k.length)") == 0, "no Cache Storage entries before first run")
        await page.screenshot(path=str(SHOTS / "live-initial.png"))
        cache_urls0 = await page.evaluate("caches.has('transformers-cache')")
        check(cache_urls0 is False, "transformers-cache not created before first run")

        section("C. Live transcription — Tiny, auto-detect (sample-jfk.wav)")
        await page.select_option("#langSelectVoice", "auto")
        await page.select_option("#taskSelect", "transcribe")
        await page.evaluate("""() => {
            window.__stepLog = [];
            const names = ['Decode','Model','Detect','Transcribe'];
            const snap = () => window.__stepLog.push(names.map(n => document.getElementById('step' + n).dataset.state).join(','));
            snap();
            window.__stepObs = new MutationObserver(snap);
            names.forEach(n => window.__stepObs.observe(document.getElementById('step' + n), {attributes: true, attributeFilter: ['data-state']}));
        }""")
        hf_before = len(hf_requests())
        t0 = time.monotonic()
        await page.set_input_files("#fileInput", str(FIX / "sample-jfk.wav"))
        check(await wait_done(page, timeout=120000), "live first run completes")
        elapsed = time.monotonic() - t0
        check(elapsed < 120, "live first run within 120 s", f"{elapsed:.1f}s")
        step_log = await page.evaluate("window.__stepLog")
        log(f"    step log: {' | '.join(step_log)}")
        check(any(s.split(",")[1] == "active" for s in step_log), "model step active during download")
        check(any(s.split(",")[2] == "active" for s in step_log) and any(s.split(",")[3] == "active" for s in step_log),
              "detect + transcribe steps active")
        check(step_log[-1] == "done,done,done,done", "all steps done", step_log[-1])
        meta = await page.inner_text("#resultMeta")
        check("sample-jfk.wav" in meta and "Whisper Tiny" in meta and "WebAssembly" in meta, "live result meta", meta)
        check(await stat(page, "language") == "English (auto-detected)", "live language English (auto-detected)")
        joined = " ".join(await seg_texts(page))
        check("fellow Americans" in joined and "your country" in joined, "live transcript matches JFK sample", joined[:90])
        times = await seg_times(page)
        check(times == ["00:00 → 00:11"], "live timestamp 00:00 → 00:11", str(times))
        await page.screenshot(path=str(SHOTS / "live-result-en.png"))
        check(len(hf_requests()) - hf_before >= 10, f"model downloaded from huggingface.co ({len(hf_requests()) - hf_before} reqs)")
        check(await page.evaluate("document.getElementById('modelTiny').classList.contains('is-cached')") is True, "Tiny cached badge after run")
        keys = await page.evaluate("caches.keys()")
        check(keys == ["transformers-cache"], "Cache Storage only transformers-cache", str(keys))

        # downloads
        fname, txt = await download(page, "#btnDownloadTxt", "live-result.txt")
        check(fname == "sample-jfk.txt" and "fellow Americans" in txt and "-->" not in txt, "live TXT download", repr(txt[:70]))
        fname, srt = await download(page, "#btnDownloadSrt", "live-result.srt")
        check(fname == "sample-jfk.srt" and srt.startswith("1\n00:00:00,000 --> 00:00:11,000\n") and "fellow Americans" in srt, "live SRT download", repr(srt[:70]))
        fname, vtt = await download(page, "#btnDownloadVtt", "live-result.vtt")
        check(fname == "sample-jfk.vtt" and vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:11.000\n") and "fellow Americans" in vtt, "live VTT download", repr(vtt[:70]))
        await page.click("#btnCopy")
        await page.wait_for_timeout(250)
        clip = await page.evaluate("navigator.clipboard.readText()")
        check("fellow Americans" in clip and "copied" in (await page.inner_text("#toast")).lower(), "live copy to clipboard + toast")

        section("D. Live second run — cached, Korean auto-detect (sample-ko.wav)")
        await page.click("#btnNew")
        await page.wait_for_selector("#panelIdle.active", timeout=5000)
        hf_before = len(hf_requests())
        t0 = time.monotonic()
        await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
        check(await wait_done(page, timeout=60000), "live second run completes")
        check(time.monotonic() - t0 < 30, "live cached run fast (<30 s)", f"{time.monotonic()-t0:.1f}s")
        check(len(hf_requests()) == hf_before, "no huggingface.co requests on cached run", str(len(hf_requests()) - hf_before))
        check("Cached" in await page.inner_text("#stepModel .step-meta"), "model step says Cached", await page.inner_text("#stepModel .step-meta"))
        check(await stat(page, "language") == "Korean (auto-detected)", "live Korean auto-detect")
        joined = " ".join(await seg_texts(page))
        check("안녕하세요" in joined and "신제품" in joined, "live Korean transcript", joined[:70])
        await page.screenshot(path=str(SHOTS / "live-result-ko.png"))
        fname, vtt = await download(page, "#btnDownloadVtt", "live-result-ko.vtt")
        check(fname == "sample-ko.vtt" and vtt.startswith("WEBVTT\n") and "안녕하세요" in vtt, "live Korean VTT download", repr(vtt[:70]))

        section("E. Live language switch + translate option (sample-ko.mp3 → en)")
        await page.select_option("#langSelect", "ko")
        await page.wait_for_timeout(200)
        check(await page.evaluate("document.documentElement.lang") == "ko" and "전사" in await page.inner_text("h1"), "live Korean UI switch")
        await page.select_option("#langSelect", "en")
        await page.wait_for_timeout(150)
        await goto_idle(page)
        await page.select_option("#langSelectVoice", "ko")
        await page.select_option("#taskSelect", "translate")
        await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
        check(await wait_done(page, timeout=60000), "live translate run completes")
        joined = " ".join(await seg_texts(page))
        check("Hello" in joined and not re.search(r"[\uac00-\ud7a3]", joined), "live translate-to-English output", joined[:80])
        check(await stat(page, "language") == "Korean", "live explicit language label")
        await goto_idle(page)
        await page.select_option("#taskSelect", "transcribe")
        await page.select_option("#langSelectVoice", "auto")

        section("F. Live mobile layout (390×844)")
        await ctx.close()
        mctx = await browser.new_context(locale="ko-KR", viewport={"width": 390, "height": 844}, accept_downloads=True)
        await mctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
        mpage = await mctx.new_page()
        wire(mpage, "live-mobile")
        await mpage.goto(BASE, wait_until="load")
        await mpage.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=20000)
        check(await mpage.evaluate("document.documentElement.lang") == "ko", "live mobile ko-KR locale → Korean UI")
        ov = await mpage.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        check(ov <= 1, "live mobile: no horizontal overflow", f"{ov}px")
        check(await mpage.is_visible("#navToggle") is True and await mpage.is_visible("#siteNav") is False, "live mobile: hamburger menu collapsed")
        await mpage.click("#navToggle")
        await mpage.wait_for_timeout(150)
        check(await mpage.is_visible("#siteNav") is True, "live mobile: menu opens")
        await mpage.click("#navToggle")
        await mpage.screenshot(path=str(SHOTS / "live-mobile.png"))
        cols = await mpage.evaluate("getComputedStyle(document.querySelector('.settings')).gridTemplateColumns")
        check(" " not in cols.strip(), "live mobile: settings single column", cols)
        await mctx.close()
        await browser.close()

    section("G. Live network, storage & error audit")
    non_get = [r for r in requests_log if r["method"] not in ("GET", "HEAD", "OPTIONS")]
    check(len(non_get) == 0, "zero non-GET requests (no uploads)", str([(r["method"], r["url"][:80]) for r in non_get[:3]]))
    check(not any(r["post"] for r in requests_log), "zero request bodies")
    bad_hosts = sorted(set(r["host"] for r in requests_log if not allowed_host(r["host"])))
    check(not bad_hosts, "only allowed hosts contacted (runlocaltools.com, huggingface.co, *.hf.co)", str(bad_hosts))
    named = [r["url"] for r in requests_log if re.search(r"sample-|fixtures|\.wav|\.mp3", r["url"], re.I)]
    check(not named, "no request URL mentions a fixture/audio file", str(named[:2]))
    hosts = sorted(set(urlparse(r["url"]).netloc for r in requests_log if r["host"]))
    log(f"    hosts contacted: {hosts}")
    log(f"    total requests: {len(requests_log)} (huggingface.co: {len(hf_requests())})")
    check(len(console_errors) == 0, "zero console errors", "; ".join(console_errors[:3]))
    check(len(page_errors) == 0, "zero page errors", "; ".join(page_errors[:3]))
    check(len(failed_requests) == 0, "zero failed requests", "; ".join(failed_requests[:3]))
    check(len(bad_responses) == 0, "zero unexpected HTTP 4xx/5xx responses", "; ".join(bad_responses[:3]))

    passed = sum(1 for ok, _, _ in results if ok)
    total = len(results)
    log("")
    log(f"LIVE RESULT: {passed}/{total} passed in {time.monotonic() - START:.1f}s")
    if passed != total:
        log("FAILED CHECKS:")
        for ok, label, detail in results:
            if not ok:
                log(f"  - {label} — {detail}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
