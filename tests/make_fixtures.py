#!/usr/bin/env python3
"""Build the speech fixtures used by tests/e2e.py and tests/test_live.py.

Requirements: curl, ffmpeg/ffprobe. Network access is only needed to (re)generate the clips.

Sources
  * sample-en / sample-ko / sample-ja: short synthetic speech phrases generated with
    Google Translate TTS (translate.google.com/translate_tts) — for testing only.
  * sample-jfk: the public-domain John F. Kennedy 1961 inaugural address sample shipped in
    the OpenAI Whisper repository (tests/jfk.flac), 11.0 seconds.

The resulting clips are trimmed to 16 kHz mono and kept small (< 350 KB each).
"""
import pathlib
import subprocess
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
FIX = HERE / "fixtures"
FIX.mkdir(parents=True, exist_ok=True)

PHRASES = {
    "en": ("Hello everyone. Today we will review the quarterly marketing plan and the new product launch schedule.", "en"),
    "ko": ("안녕하세요. 오늘은 신제품 출시 일정과 마케팅 계획을 함께 검토하겠습니다.", "ko"),
    "ja": ("こんにちは。今日は新しい製品の発売スケジュールについて話し合います。", "ja"),
}


def run(*args):
    print("+", " ".join(str(a) for a in args))
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def google_tts(text, lang, out):
    url = "https://translate.google.com/translate_tts?" + urllib.parse.urlencode(
        {"ie": "UTF-8", "q": text, "tl": lang, "client": "tw-ob"}
    )
    run("curl", "-s", "-A", "Mozilla/5.0", "-o", str(out), url)


def main():
    tmp = FIX / "_raw"
    tmp.mkdir(exist_ok=True)
    for key, (text, lang) in PHRASES.items():
        raw = tmp / f"tts_{key}.mp3"
        google_tts(text, lang, raw)
        run("ffmpeg", "-y", "-v", "error", "-i", str(raw), "-ar", "16000", "-ac", "1", str(FIX / f"sample-{key}.wav"))
        run("ffmpeg", "-y", "-v", "error", "-i", str(raw), "-ar", "16000", "-ac", "1", "-b:a", "32k", str(FIX / f"sample-{key}.mp3"))
    # extra container formats for the Korean clip
    run("ffmpeg", "-y", "-v", "error", "-i", str(tmp / "tts_ko.mp3"), "-c:a", "aac", "-b:a", "48k", str(FIX / "sample-ko.m4a"))
    run("ffmpeg", "-y", "-v", "error", "-i", str(tmp / "tts_ko.mp3"), "-c:a", "libopus", "-b:a", "24k", str(FIX / "sample-ko.ogg"))
    run("ffmpeg", "-y", "-v", "error", "-i", str(tmp / "tts_ko.mp3"), "-c:a", "libopus", "-b:a", "24k", str(FIX / "sample-ko.webm"))
    # video containers: colour video track + speech
    for src, lang_code, out, dur in [
        ("tts_en.mp3", "en", "sample-video.mp4", 7.032),
        ("tts_ko.mp3", "ko", "sample-ko.mov", 7.44),
    ]:
        run(
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=0x1e293b:s=320x180:r=5:d={dur}",
            "-i", str(tmp / src), "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "48k",
            str(FIX / out),
        )
    # JFK public-domain sample from the OpenAI Whisper test suite
    jfk = tmp / "jfk.flac"
    if not jfk.exists():
        run("curl", "-sL", "-o", str(jfk), "https://github.com/openai/whisper/raw/main/tests/jfk.flac")
    run("ffmpeg", "-y", "-v", "error", "-i", str(jfk), "-ar", "16000", "-ac", "1", str(FIX / "sample-jfk.wav"))
    run("ffmpeg", "-y", "-v", "error", "-i", str(jfk), "-ar", "16000", "-ac", "1", "-b:a", "32k", str(FIX / "sample-jfk.mp3"))
    for p in sorted(FIX.iterdir()):
        if p.is_file():
            print(f"  {p.name:22s} {p.stat().st_size:>8d} bytes")


if __name__ == "__main__":
    main()
