#!/usr/bin/env python3
"""WaveOrbit live end-to-end test against https://waveorbit.runlocaltools.com/.

Requires network access. Forces the WebAssembly path (navigator.gpu removed) so the test is
deterministic. GA4 and the Gumroad license API / product page are stubbed locally so the audit
is repeatable and no real license or analytics hit is needed.

    FONTCONFIG_FILE=/workspace/work/ocr-tool/tests_dev/fonts.conf \
    LD_LIBRARY_PATH=/workspace/.tmp/sysroot/usr/lib/x86_64-linux-gnu \
    python3 tests/test_live.py
"""
import asyncio
import io
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import urllib.error
import warnings
import xml.etree.ElementTree as ET
import zipfile
from urllib.parse import urlparse

warnings.filterwarnings("ignore")
from playwright.async_api import async_playwright

BASE = "https://waveorbit.runlocaltools.com/"
ROOT = pathlib.Path(__file__).resolve().parent.parent
_BIG_TMP = ROOT.parents[2] / ".tmp" / "pw"
if _BIG_TMP.parent.exists() and os.environ.get("TMPDIR") in (None, "", "/tmp"):
    _BIG_TMP.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(_BIG_TMP)
    tempfile.tempdir = str(_BIG_TMP)

FIX = ROOT / "tests" / "fixtures"
SHOTS = ROOT.parent / "screenshots"
OUT = ROOT.parent / "test-output"
SHOTS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

GA_ID = "G-TGQ2DCW80C"
GUMROAD_VERIFY_URL = "https://api.gumroad.com/v2/licenses/verify"
GUMROAD_PRODUCT_URL = "https://2chil.gumroad.com/l/waveorbit-pro"
PRO_ID = "LwiYxwX74N4YheGT2MquFQ=="
GA_SUFFIXES = ("google-analytics.com", "analytics.google.com", "googletagmanager.com")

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


def is_ga_host(host):
    host = (host or "").lower().split(":")[0]
    return any(host == sfx or host.endswith("." + sfx) for sfx in GA_SUFFIXES)


def allowed_host(netloc):
    host = netloc.split(":")[0].lower()
    return (host == "waveorbit.runlocaltools.com" or host == "huggingface.co" or host.endswith(".hf.co")
            or is_ga_host(host) or host in ("api.gumroad.com", "2chil.gumroad.com"))


def wire(page, tag):
    def on_console(m):
        if m.type != "error":
            return
        loc = ""
        try:
            loc = (m.location or {}).get("url", "") or ""
        except Exception:
            pass
        if "api.gumroad.com" in loc:
            return
        console_errors.append(f"[{tag}] {m.text[:300]}")

    page.on("console", on_console)
    page.on("pageerror", lambda e: page_errors.append(f"[{tag}] {str(e)[:400]}"))
    page.on("requestfailed", lambda r: failed_requests.append(f"[{tag}] {r.method} {r.url[:160]} {r.failure}"))

    def on_req(r):
        parsed = urlparse(r.url)
        requests_log.append({"tag": tag, "method": r.method, "url": r.url, "host": parsed.netloc,
                             "resource": r.resource_type, "post": bool(r.post_data),
                             "post_body": (r.post_data or "") if r.method not in ("GET", "HEAD", "OPTIONS") else ""})

    def on_resp(resp):
        if resp.status >= 400 and "api.gumroad.com/v2/licenses/verify" not in resp.url and "does-not-exist-waveorbit" not in resp.url:
            bad_responses.append(f"[{tag}] {resp.status} {resp.url[:160]}")

    page.on("request", on_req)
    page.on("response", on_resp)


async def stub_ga(context):
    async def handler(route):
        if "googletagmanager.com" in route.request.url:
            await route.fulfill(status=200, content_type="application/javascript", body="/* GA stub for live test audit */")
        else:
            await route.fulfill(status=204, content_type="text/plain", body="")
    await context.route("https://www.googletagmanager.com/**", handler)
    await context.route("https://*.google-analytics.com/**", handler)
    await context.route("https://*.analytics.google.com/**", handler)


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


async def choose_consent(page, value):
    await page.wait_for_selector("#cookie-banner.is-open", timeout=8000)
    await page.click(f'#cookie-banner [data-consent-choice="{value}"]')
    await page.wait_for_timeout(350)


async def download(page, selector, filename):
    async with page.expect_download(timeout=20000) as info:
        await page.click(selector)
    d = await info.value
    target = OUT / filename
    await d.save_as(str(target))
    downloads.append(d.suggested_filename)
    return d.suggested_filename, target.read_text(encoding="utf-8")


async def download_raw(page, selector, filename):
    async with page.expect_download(timeout=20000) as info:
        await page.click(selector)
    d = await info.value
    target = OUT / filename
    await d.save_as(str(target))
    downloads.append(d.suggested_filename)
    return d.suggested_filename, target.read_bytes()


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
        "transcribe-audio-to-text.html": b"Transcribe audio to text",
        "mp3-to-text.html": b"MP3 to text",
        "video-to-text.html": b"Video to text",
        "otter-ai-alternative.html": b"Otter.ai alternative",
        "notta-alternative.html": b"Notta alternative",
        "korean-audio-to-text.html": b"Korean audio to text",
        "robots.txt": f"Sitemap: {BASE}sitemap.xml".encode(),
        "sitemap.xml": f"{BASE}faq.html".encode(),
        "THIRD_PARTY_LICENSES.md": b"OpenAI Whisper",
        "README.md": b"WaveOrbit",
        "assets/app.js": b"pipeline(",
        "assets/consent.js": b"waveorbit_consent",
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
    req = urllib.request.Request(BASE + "assets/vendor/ort/ort-wasm-simd-threaded.jsep.wasm", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            status, clen = r.status, r.headers.get("Content-Length")
    except Exception as e:  # noqa
        status, clen = 0, str(e)
    check(status == 200 and clen and int(clen) > 20_000_000, "HEAD ort wasm → 200, ~21.6 MB", f"{status} {clen}")

    status, body = http_get(BASE + "does-not-exist-waveorbit.html")
    text = body.decode("utf-8", "ignore")
    check(status == 404 and "404" in text and "index.html#tool" in text and GA_ID in text, "missing URL → custom 404 with GA/consent snippet", f"status={status}")

    status, sm = http_get(BASE + "sitemap.xml")
    locs = re.findall(r"<loc>(.*?)</loc>", sm.decode("utf-8", "ignore"))
    expected = [BASE, f"{BASE}transcribe-audio-to-text.html", f"{BASE}mp3-to-text.html", f"{BASE}video-to-text.html",
                f"{BASE}otter-ai-alternative.html", f"{BASE}korean-audio-to-text.html", f"{BASE}notta-alternative.html", f"{BASE}faq.html",
                f"{BASE}about.html", f"{BASE}privacy.html"]
    check(locs == expected, "live sitemap.xml lists the 10 custom-domain URLs", ", ".join(locs))

    status, idx = http_get(BASE)
    html = idx.decode("utf-8", "ignore")
    check(f'rel="canonical" href="{BASE}"' in html and GA_ID in html and "gtag('consent', 'default'" in html and "assets/consent.js" in html,
          "live home: custom-domain canonical + GA4 + Consent Mode default denied + consent.js")
    check(GUMROAD_PRODUCT_URL in html and 'id="proModal"' in html and 'id="modelSmall"' in html and 'id="batchPanel"' in html,
          "live home: Gumroad Pro CTA/modal + Small model + batch panel present")
    check('href="https://runlocaltools.com/"' in html and "snipbg.runlocaltools.com" in html and "signlane.runlocaltools.com" in html,
          "live home: RunLocalTools hub + sister-tool footer links")
    status, g = http_get(BASE + "korean-audio-to-text.html")
    gh = g.decode("utf-8", "ignore")
    check(status == 200 and f'rel="canonical" href="{BASE}korean-audio-to-text.html"' in gh and "FAQPage" in gh and "BreadcrumbList" in gh and GA_ID in gh,
          "live guide page: canonical + JSON-LD graph + GA snippet")

    # legacy URLs redirect to the custom domain
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(_NoRedirect)
    for legacy, label in [("https://runlocaltools.com/WaveOrbit/", "runlocaltools.com/WaveOrbit/"), ("https://2chil.github.io/WaveOrbit/", "2chil.github.io/WaveOrbit/")]:
        try:
            r = opener.open(urllib.request.Request(legacy, method="HEAD"), timeout=20)
            st, loc = r.status, r.headers.get("Location")
        except urllib.error.HTTPError as e:
            st, loc = e.code, e.headers.get("Location")
        except Exception as e:  # noqa
            st, loc = 0, str(e)
        check(st == 301 and loc and loc.rstrip("/") == "https://waveorbit.runlocaltools.com", f"legacy {label} 301 → https://waveorbit.runlocaltools.com/", f"{st} {loc}")


async def main():
    test_http()
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1360, "height": 950}, accept_downloads=True)
        await ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin="https://waveorbit.runlocaltools.com")
        await stub_ga(ctx)
        await ctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")

        async def handle_verify(route):
            body = route.request.post_data or ""
            if "VALID-KEY-1234" in body:
                await route.fulfill(status=200, content_type="application/json", body=json.dumps({
                    "success": True,
                    "purchase": {"email": "buyer@example.com", "product_id": PRO_ID, "refunded": False, "chargebacked": False, "disputed": False},
                }))
            else:
                await route.fulfill(status=404, content_type="application/json", body=json.dumps({"success": False, "message": "That license does not exist for the provided product."}))

        async def handle_shop(route):
            await route.fulfill(status=200, content_type="text/html", body="<html><body>WaveOrbit Pro — $9 (stub)</body></html>")

        await ctx.route(GUMROAD_VERIFY_URL, handle_verify)
        await ctx.route("https://2chil.gumroad.com/**", handle_shop)

        def _shop_req(r):
            if urlparse(r.url).hostname == "2chil.gumroad.com":
                _p = urlparse(r.url)
                requests_log.append({"tag": "live-popup", "method": r.method, "url": r.url, "host": _p.netloc,
                                     "resource": r.resource_type, "post": False, "post_body": ""})

        ctx.on("request", _shop_req)

        page = await ctx.new_page()
        wire(page, "live")

        section("B. Live page load, Consent Mode v2 + cookie banner (en, WASM forced)")
        await page.goto(BASE, wait_until="load")
        await page.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=20000)
        check(await page.title() == "WaveOrbit — Free Local Audio & Video Transcription in Your Browser (No Upload)", "live title")
        check("right in your browser" in await page.inner_text("h1"), "live hero h1")
        check("WebAssembly" in await page.inner_text("#engineLine"), "engine line shows WebAssembly", await page.inner_text("#engineLine"))
        check(await page.evaluate("document.querySelectorAll('#langSelectVoice option').length") == 100, "100 voice-language options")
        check(await page.evaluate("localStorage.length") == 0, "localStorage empty before any choice")
        dl = await page.evaluate("window.dataLayer.map(a => Array.from(a))")
        check(len(dl) >= 3 and dl[0][0] == "consent" and dl[0][1] == "default" and dl[0][2].get("analytics_storage") == "denied",
              "live dataLayer[0] consent default denied (Consent Mode v2)", str(dl[0])[:120])
        check(any(a[0] == "config" and a[1] == GA_ID for a in dl), "live gtag config G-TGQ2DCW80C")
        check(await page.is_visible("#cookie-banner") is True, "live cookie banner visible on first visit")
        await page.screenshot(path=str(SHOTS / "live-initial.png"))
        await choose_consent(page, "granted")
        check(await page.evaluate("localStorage.getItem('waveorbit_consent')") == "granted", "live Accept stores waveorbit_consent=granted")
        ups = await page.evaluate("window.dataLayer.filter(a => a[0]==='consent' && a[1]==='update').map(a => a[2])")
        check(ups and ups[-1].get("analytics_storage") == "granted", "live consent update grants analytics_storage", str(ups)[-80:])
        check(await page.evaluate("!!document.querySelector('.site-footer [data-cookie-settings]')") is True, "live footer Cookie settings button")
        check(await page.evaluate("caches.keys().then(k => k.length)") == 0, "no Cache Storage entries before first run")

        section("C. Live transcription — Tiny, auto-detect (sample-jfk.wav)")
        await page.select_option("#langSelectVoice", "auto")
        await page.select_option("#taskSelect", "transcribe")
        hf_before = len(hf_requests())
        t0 = time.monotonic()
        await page.set_input_files("#fileInput", str(FIX / "sample-jfk.wav"))
        check(await wait_done(page, timeout=120000), "live first run completes")
        elapsed = time.monotonic() - t0
        check(elapsed < 120, "live first run within 120 s", f"{elapsed:.1f}s")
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
        evs = await page.evaluate("window.dataLayer.filter(a => a[0]==='event').map(a => a[1])")
        check("transcribe_start" in evs and "transcribe_complete" in evs, "live GA events transcribe_start + transcribe_complete in dataLayer", str(evs[-6:]))

        fname, txt = await download(page, "#btnDownloadTxt", "live-result.txt")
        check(fname == "sample-jfk.txt" and "fellow Americans" in txt and "-->" not in txt, "live TXT download", repr(txt[:70]))
        fname, srt = await download(page, "#btnDownloadSrt", "live-result.srt")
        check(fname == "sample-jfk.srt" and srt.startswith("1\n00:00:00,000 --> 00:00:11,000\n") and "fellow Americans" in srt, "live SRT download", repr(srt[:70]))
        fname, vtt = await download(page, "#btnDownloadVtt", "live-result.vtt")
        check(fname == "sample-jfk.vtt" and vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:11.000\n") and "fellow Americans" in vtt, "live VTT download", repr(vtt[:70]))
        evs2 = await page.evaluate("window.dataLayer.filter(a => a[0]==='event' && a[1]==='transcript_export').map(a => a[2] || {})")
        check([e.get("format") for e in evs2][-3:] == ["txt", "srt", "vtt"], "transcript_export events for txt/srt/vtt", str([e.get("format") for e in evs2]))

        section("D. Live Pro CTA, license modal, structured exports (CSV/JSON/DOCX), Small model, batch ZIP")
        await goto_idle(page)
        await page.click("#modelSmall")
        await page.wait_for_timeout(200)
        check(await page.is_visible("#proModal") is True and "Whisper Small" in await page.inner_text("#proGateNote"), "live free gate: Small model opens Pro modal")
        await page.click("#proModalClose")
        async with ctx.expect_page() as popup_info:
            await page.click("#proBuyBtn")
        popup = await popup_info.value
        await popup.wait_for_load_state("domcontentloaded")
        check(popup.url == GUMROAD_PRODUCT_URL and "WaveOrbit Pro" in await popup.content(), "live Buy button opens Gumroad product page (stub)", popup.url)
        await popup.close()
        evs = await page.evaluate("window.dataLayer.filter(a => a[0]==='event' && a[1]==='pro_cta_click').map(a => a[2] || {})")
        check(any(e.get("placement") == "section" for e in evs), "live pro_cta_click fired {placement: section}", str(evs))

        await page.click("#proActivateBtn")
        await page.wait_for_timeout(200)
        await page.fill("#licenseKeyInput", "INVALID-KEY-0000")
        await page.click("#btnActivate")
        await page.wait_for_function("document.getElementById('licenseStatus').className.includes('is-error')", timeout=10000)
        check("recognized" in (await page.inner_text("#licenseStatus")).lower(), "live invalid key → not recognized message")
        await page.fill("#licenseKeyInput", "VALID-KEY-1234")
        await page.click("#btnActivate")
        await page.wait_for_function("document.body.classList.contains('pro-active')", timeout=10000)
        check(await page.evaluate("JSON.parse(localStorage.getItem('waveorbit_pro_license') || 'null')?.key") == "VALID-KEY-1234", "live valid key unlocks Pro and stores waveorbit_pro_license")
        check(await page.evaluate("document.getElementById('modelSmall').classList.contains('is-locked')") is False, "live Small model unlocked")
        await page.screenshot(path=str(SHOTS / "live-pro-active.png"))
        await page.click("#proModalClose")

        # run Tiny again (cached) so a result is open for the Pro exports
        await page.click("#modelTiny")
        await page.set_input_files("#fileInput", str(FIX / "sample-jfk.wav"))
        check(await wait_done(page, timeout=60000), "live cached Tiny run completes for exports")
        await page.wait_for_timeout(200)

        # exports on the current result (sample-jfk.wav)
        fname, csv_doc = await download(page, "#btnDownloadCsv", "live-result.csv")
        check(fname == "sample-jfk.csv" and csv_doc.startswith("\ufeffindex,start,end,start_seconds,end_seconds,words,text") and "fellow Americans" in csv_doc,
              "live CSV download (BOM + header + row)", repr(csv_doc[:70]))
        fname, js = await download(page, "#btnDownloadJson", "live-result.json")
        obj = json.loads(js)
        check(fname == "sample-jfk.json" and obj.get("file") == "sample-jfk.wav" and obj.get("model") == "Whisper Tiny" and len(obj.get("segments", [])) >= 1,
              "live JSON download (metadata + timestamped segments)")
        fname, docx_bytes = await download_raw(page, "#btnDownloadDocx", "live-result.docx")
        z = zipfile.ZipFile(io.BytesIO(docx_bytes))
        doc_xml = z.read("word/document.xml").decode("utf-8")
        try:
            ET.fromstring(doc_xml)
            xml_ok = True
        except Exception:
            xml_ok = False
        check(fname == "sample-jfk.docx" and xml_ok and "fellow Americans" in doc_xml and "00:00:00.000" in doc_xml, "live DOCX download (OOXML with transcript + timestamps)")

        await goto_idle(page)
        await page.click("#modelSmall")
        await page.wait_for_timeout(150)
        check(await page.get_attribute("#modelSmall", "aria-pressed") == "true" and "253 MB" in await page.inner_text("#modelSmallSub"),
              "live Small selected after Pro activation + 253 MB label")
        await page.click("#modelTiny")
        await page.wait_for_timeout(100)

        # batch queue + ZIP (Tiny cached)
        await goto_idle(page)
        await page.click("#modeBatch")
        await page.wait_for_timeout(200)
        check(await page.is_visible("#batchPanel") is True and await page.is_hidden("#dropzone") is True, "live batch mode shows batch panel")
        await page.click("#modelTiny")
        await page.wait_for_timeout(100)
        await page.set_input_files("#batchInput", [str(FIX / "sample-jfk.wav"), str(FIX / "sample-ko.wav")])
        await page.wait_for_timeout(200)
        check(await page.evaluate("document.querySelectorAll('#batchList .batch-item').length") == 2 and await page.inner_text("#batchCount") == "2 / 20",
              "live 2 files queued (2 / 20)")
        await page.click("#batchRun")
        await page.wait_for_function("document.getElementById('batchStatus').textContent.includes('2 of 2')", timeout=180000)
        check("2 of 2 files transcribed" in await page.inner_text("#batchStatus"), "live batch completes 2 of 2")
        await page.screenshot(path=str(SHOTS / "live-batch-done.png"))
        fname, zip_bytes = await download_raw(page, "#batchZip", "live-batch.zip")
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        names = sorted(zf.namelist())
        expected_zip = sorted([f"{b}.{e}" for b in ("sample-jfk", "sample-ko") for e in ("txt", "srt", "vtt", "csv", "json", "docx")] + ["manifest.json"])
        check(fname == "waveorbit-batch.zip" and names == expected_zip and zf.testzip() is None, "live batch ZIP: 13 entries + CRC ok", str(names))
        check("안녕하세요" in zf.read("sample-ko.txt").decode("utf-8") and "fellow Americans" in zf.read("sample-jfk.txt").decode("utf-8"), "live ZIP TXT contents")
        man = json.loads(zf.read("manifest.json"))
        check(len(man.get("files", [])) == 2, "live manifest.json lists 2 files")

        # deactivate
        await page.click("#proActivateBtn")
        await page.wait_for_timeout(200)
        await page.click("#btnDeactivate")
        await page.wait_for_timeout(250)
        check(await page.evaluate("document.body.classList.contains('pro-active')") is False and await page.evaluate("localStorage.getItem('waveorbit_pro_license')") is None,
              "live Deactivate removes Pro state + stored license")
        check(await page.evaluate("document.getElementById('batchPanel').hidden") is True and await page.evaluate("document.getElementById('dropzone').hidden") is False,
              "live deactivation returns to single mode")
        await page.click("#proModalClose")
        await page.unroute(GUMROAD_VERIFY_URL)
        await page.unroute("https://2chil.gumroad.com/**")
        await ctx.unroute(GUMROAD_VERIFY_URL)
        await ctx.unroute("https://2chil.gumroad.com/**")

        section("E. Live language switch (Korean UI) + second run (cached, sample-ko.wav)")
        await goto_idle(page)
        await page.select_option("#langSelect", "ko")
        await page.wait_for_timeout(200)
        check(await page.evaluate("document.documentElement.lang") == "ko" and "전사" in await page.inner_text("h1"), "live Korean UI switch")
        await page.screenshot(path=str(SHOTS / "live-ko.png"))
        await page.select_option("#langSelect", "en")
        await page.wait_for_timeout(150)
        await goto_idle(page)
        await page.click("#modelTiny")
        await page.wait_for_timeout(100)
        hf_before = len(hf_requests())
        await page.set_input_files("#fileInput", str(FIX / "sample-ko.wav"))
        check(await wait_done(page, timeout=60000), "live second run completes")
        check(len(hf_requests()) == hf_before, "no huggingface.co requests on cached run", str(len(hf_requests()) - hf_before))
        check("Cached" in await page.inner_text("#stepModel .step-meta"), "model step says Cached", await page.inner_text("#stepModel .step-meta"))
        joined = " ".join(await seg_texts(page))
        check(await stat(page, "language") == "Korean (auto-detected)" and "안녕하세요" in joined, "live Korean auto-detect transcript", joined[:60])
        fname, vtt2 = await download(page, "#btnDownloadVtt", "live-result-ko.vtt")
        check(fname == "sample-ko.vtt" and vtt2.startswith("WEBVTT\n") and "안녕하세요" in vtt2, "live Korean VTT download")
        await page.screenshot(path=str(SHOTS / "live-result-ko.png"))

        await ctx.close()

        section("D2. Live Whisper Small model (isolated context, stored license)")
        small_profile = ROOT.parents[2] / ".tmp" / "pw-small-profile-live"
        shutil.rmtree(small_profile, ignore_errors=True)
        sctx = await pw.chromium.launch_persistent_context(str(small_profile), headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"], locale="en-US", viewport={"width": 1360, "height": 950}, accept_downloads=True)
        await stub_ga(sctx)
        await sctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
        spage = await sctx.new_page()
        wire(spage, "live-small")
        await spage.goto(BASE, wait_until="load")
        await spage.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=20000)
        await spage.evaluate("localStorage.setItem('waveorbit_pro_license', JSON.stringify({key: 'VALID-KEY-1234', productId: 'LwiYxwX74N4YheGT2MquFQ==', email: 'buyer@example.com', activatedAt: Date.now(), checkedAt: Date.now()}))")
        await spage.reload(wait_until="load")
        await spage.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=20000)
        await spage.wait_for_function("document.body.classList.contains('pro-active')", timeout=5000)
        check(True, "live stored license unlocks Pro on load")
        await choose_consent(spage, "denied")
        await spage.click("#modelSmall")
        await spage.wait_for_timeout(150)
        check(await spage.get_attribute("#modelSmall", "aria-pressed") == "true", "live Small selected (Pro from stored license)")
        hf_before = len(hf_requests())
        t0 = time.monotonic()
        await spage.set_input_files("#fileInput", str(FIX / "sample-en.mp3"))
        check(await wait_done(spage, timeout=300000), "live Whisper Small run completes")
        small_elapsed = time.monotonic() - t0
        check(small_elapsed < 300, "live Small run within 300 s", f"{small_elapsed:.1f}s")
        m2 = await spage.inner_text("#resultMeta")
        check("Whisper Small" in m2 and "sample-en.mp3" in m2, "live Small result meta", m2)
        check(await stat(spage, "model") == "Whisper Small", "live stat model Whisper Small")
        j2 = " ".join(await seg_texts(spage))
        check("Hello everyone" in j2 and "marketing plan" in j2, "live Small transcript accurate", j2[:90])
        check(len(hf_requests()) - hf_before >= 2, f"Small model downloaded from huggingface.co ({len(hf_requests()) - hf_before} reqs)")
        try:
            await spage.wait_for_function("document.getElementById('modelSmall').classList.contains('is-cached')", timeout=5000)
            small_cached = True
        except Exception:
            small_cached = False
        check(small_cached, "live Small cached badge after download")
        await spage.screenshot(path=str(SHOTS / "live-result-small.png"))
        await sctx.close()

        section("F. Live mobile layout (390×844, ko-KR)")
        mctx = await browser.new_context(locale="ko-KR", viewport={"width": 390, "height": 844}, accept_downloads=True)
        await stub_ga(mctx)
        await mctx.add_init_script("delete Navigator.prototype.gpu; Object.defineProperty(navigator, 'gpu', {get: () => undefined});")
        mpage = await mctx.new_page()
        wire(mpage, "live-mobile")
        await mpage.goto(BASE, wait_until="load")
        await mpage.wait_for_function("document.querySelectorAll('#langSelectVoice option').length === 100", timeout=20000)
        check(await mpage.evaluate("document.documentElement.lang") == "ko", "live mobile ko-KR locale → Korean UI")
        check(await mpage.is_visible("#cookie-banner") is True, "live mobile: cookie banner visible")
        await choose_consent(mpage, "denied")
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
    def req_host(r):
        return (r["host"] or "").split(":")[0].lower()

    api_reqs = [r for r in requests_log if req_host(r) == "api.gumroad.com"]
    ga_reqs = [r for r in requests_log if is_ga_host(req_host(r))]
    shop_reqs = [r for r in requests_log if req_host(r) == "2chil.gumroad.com"]
    doc_reqs = [r for r in requests_log if req_host(r) not in ("api.gumroad.com", "2chil.gumroad.com") and not is_ga_host(req_host(r))]
    non_get = [r for r in doc_reqs if r["method"] not in ("GET", "HEAD", "OPTIONS")]
    check(len(non_get) == 0, "zero non-GET document requests (no uploads)", str([(r["method"], r["url"][:80]) for r in non_get[:3]]))
    check(not any(r["post"] for r in doc_reqs), "zero request bodies on document requests")
    check(len(api_reqs) == 2 and all(r["method"] == "POST" and r["url"] == GUMROAD_VERIFY_URL for r in api_reqs),
          "live Gumroad API: exactly 2 license verify POSTs (invalid + valid)", str([(r["method"], r["url"]) for r in api_reqs]))
    check(len(shop_reqs) >= 1 and all(r["method"] == "GET" for r in shop_reqs), "live Gumroad product page opened via GET (buy CTA)", str(len(shop_reqs)))
    check(all(req_host(r) == "www.googletagmanager.com" for r in ga_reqs) and len(ga_reqs) >= 1,
          "live GA requests: only the gtag.js script (others stubbed / blocked by consent)", str(sorted(set(req_host(r) for r in ga_reqs))))
    bad_hosts = sorted(set(req_host(r) for r in requests_log if not allowed_host(r["host"])))
    check(not bad_hosts, "only allowed hosts contacted (waveorbit.runlocaltools.com, huggingface.co, *.hf.co, GA + Gumroad stubs)", str(bad_hosts))
    named = [r["url"] for r in doc_reqs if re.search(r"sample-|fixtures|sample-en", r["url"], re.I) or re.search(r"\.(wav|mp3|m4a|ogg|mp4|mov|webm)(\?|$)", r["url"], re.I)]
    check(not named, "no document request URL mentions an audio/video fixture", str(named[:2]))
    hosts = sorted(set(urlparse(r["url"]).netloc for r in requests_log if r["host"]))
    log(f"    hosts contacted: {hosts}")
    log(f"    total requests: {len(requests_log)} (huggingface.co: {len(hf_requests())})")
    check(len(console_errors) == 0, "zero console errors", "; ".join(console_errors[:3]))
    check(len(page_errors) == 0, "zero page errors", "; ".join(page_errors[:3]))
    check(len(failed_requests) == 0, "zero failed requests", "; ".join(failed_requests[:3]))
    check(len(bad_responses) == 0, "zero unexpected HTTP 4xx/5xx responses", "; ".join(bad_responses[:3]))
    dls = sorted(set(downloads))
    check(all(x in dls for x in ["sample-jfk.txt", "sample-jfk.srt", "sample-jfk.vtt", "sample-jfk.csv", "sample-jfk.json", "sample-jfk.docx", "sample-ko.vtt", "waveorbit-batch.zip"]),
          "live downloads include free + Pro exports + batch ZIP", str(dls))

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
