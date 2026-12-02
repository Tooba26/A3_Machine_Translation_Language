"""Build the narrated project video: demo/Khowar_MT_Demo.mp4

Pipeline
  1. render 1920x1080 slides (PIL) in the visual style of the web app
  2. record a scripted session of the real React frontend + FastAPI backend (Playwright)
  3. synthesise narration offline with Windows SAPI (pyttsx3)
  4. mux each segment and concatenate with ffmpeg (imageio-ffmpeg binary)

Prerequisites: backend on :8000 and frontend on :3000 must be running for step 2.
Usage:  python demo/make_video.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import wave
from pathlib import Path

import arabic_reshaper
import imageio_ffmpeg
import pyttsx3
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "demo" / "_build"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "demo" / "Khowar_MT_Demo.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1920, 1080

FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"
FONT_L = "C:/Windows/Fonts/segoeuil.ttf"
SERIES = {"general": "#5b9cf0", "multiplicative": "#f08a5d", "additive": "#3cc492"}  # dark-surface steps
WHITE, DIM = (255, 255, 255), (205, 210, 220)


def f(path, size):
    return ImageFont.truetype(path, size)


def rtl(text):
    return get_display(arabic_reshaper.reshape(text))


_BG = None


def background():
    global _BG
    if _BG is None:
        im = Image.open(ROOT / "app/frontend/public/mount.jpg").convert("RGB")
        r = max(W / im.width, H / im.height)
        im = im.resize((int(im.width * r), int(im.height * r)))
        im = im.crop(((im.width - W) // 2, (im.height - H) // 2, (im.width - W) // 2 + W, (im.height - H) // 2 + H))
        im = im.filter(ImageFilter.GaussianBlur(6))
        _BG = Image.blend(im, Image.new("RGB", (W, H), (8, 12, 20)), 0.72)
    return _BG.copy()


def wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def slide(name, title, bullets=(), image=None, kicker="", big=None, image_box=None):
    im = background()
    d = ImageDraw.Draw(im)
    x0 = 120
    if kicker:
        d.text((x0, 90), kicker.upper(), font=f(FONT_B, 26), fill=(150, 190, 240))
    d.text((x0, 130), title, font=f(FONT_B, 62), fill=WHITE)
    d.line([(x0, 230), (x0 + 160, 230)], fill=(150, 190, 240), width=5)
    y = 280
    text_w = 760 if image else 1650
    for b in bullets:
        color = WHITE
        if isinstance(b, tuple):
            b, color = b
        lines = wrap(d, b, f(FONT, 34), text_w - 40)
        d.ellipse([x0, y + 17, x0 + 12, y + 29], fill=(150, 190, 240))
        for ln in lines:
            d.text((x0 + 36, y), ln, font=f(FONT, 34), fill=color)
            y += 48
        y += 22
    if big:
        d.text((x0, y + 10), big, font=f(FONT_L, 40), fill=DIM)
    if image:
        pic = Image.open(image).convert("RGB")
        bx, by, bw, bh = image_box or (930, 270, 880, 700)
        r = min(bw / pic.width, bh / pic.height)
        pic = pic.resize((int(pic.width * r), int(pic.height * r)), Image.LANCZOS)
        px, py = bx + (bw - pic.width) // 2, by + (bh - pic.height) // 2
        pad = Image.new("RGB", (pic.width + 24, pic.height + 24), (252, 252, 251))
        im.paste(pad, (px - 12, py - 12))
        im.paste(pic, (px, py))
    path = BUILD / f"{name}.png"
    im.save(path)
    return path


def title_slide(metrics, stats):
    im = background()
    d = ImageDraw.Draw(im)
    d.text((120, 300), "ENGLISH  \u2192  KHOWAR", font=f(FONT_B, 34), fill=(150, 190, 240))
    d.text((120, 350), "Neural Machine Translation", font=f(FONT_B, 92), fill=WHITE)
    d.text((120, 470), "for a low-resource language of Chitral, Pakistan", font=f(FONT_L, 48), fill=DIM)
    kh = rtl("کھوار")
    d.text((W - 120 - d.textlength(kh, font=f(FONT_B, 120)), 330), kh, font=f(FONT_B, 120), fill=WHITE)
    chips = [f"{stats['lexicon_entries']:,} lexicon entries", f"{stats['parallel_pairs_by_type']['sentence']:,} sentence pairs",
             "3 attention mechanisms", "React + FastAPI + PyTorch"]
    x = 120
    for c in chips:
        tw = d.textlength(c, font=f(FONT, 30))
        d.rounded_rectangle([x, 620, x + tw + 48, 680], radius=30, outline=(150, 190, 240), width=2)
        d.text((x + 24, 627), c, font=f(FONT, 30), fill=WHITE)
        x += tw + 72
    path = BUILD / "s00_title.png"
    im.save(path)
    return path


def cleaning_slide():
    import pandas as pd
    sen = pd.read_csv(ROOT / "data/processed/sentences.csv")
    row = sen[sen["khowar_raw"].str.count("\u064e") >= 4].iloc[2]
    im = background()
    d = ImageDraw.Draw(im)
    d.text((120, 90), "DATA ENHANCEMENT", font=f(FONT_B, 26), fill=(150, 190, 240))
    d.text((120, 130), "Cleaning the Khowar script", font=f(FONT_B, 62), fill=WHITE)
    d.line([(120, 230), (280, 230)], fill=(150, 190, 240), width=5)
    for i, (label, kh, col) in enumerate([("BEFORE  (v1, raw PDF text)", row["khowar_raw"], (255, 180, 168)),
                                          ("AFTER  (v2, normalised)", row["khowar"], (160, 230, 190))]):
        y = 300 + i * 260
        d.text((120, y), label, font=f(FONT_B, 30), fill=col)
        t = rtl(kh)
        d.rounded_rectangle([120, y + 50, W - 120, y + 200], radius=18, fill=(20, 26, 38))
        d.text((W - 160 - d.textlength(t, font=f(FONT, 64)), y + 75), t, font=f(FONT, 64), fill=WHITE)
    d.text((120, 850), "\u201c" + row["english"] + "\u201d", font=f(FONT_L, 40), fill=DIM)
    d.text((120, 930), "Removed: stray diacritics \u00b7 sense numbering )\u06f1( \u00b7 duplicated fragments \u00b7 mixed Arabic/Persian code points",
           font=f(FONT, 30), fill=DIM)
    path = BUILD / "s02_cleaning.png"
    im.save(path)
    return path


# ------------------------------------------------------------------ narration
def tts(text, path):
    eng = pyttsx3.init()
    voices = eng.getProperty("voices")
    eng.setProperty("voice", next((v.id for v in voices if "Zira" in v.name), voices[0].id))
    eng.setProperty("rate", 168)
    eng.save_to_file(text, str(path))
    eng.runAndWait()
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def ff(*args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


def still_clip(img, wav, dur, out):
    ff("-loop", "1", "-i", str(img), "-i", str(wav), "-t", f"{dur:.2f}",
       "-vf", f"scale={W}:{H},format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st={dur - 0.4:.2f}:d=0.4",
       "-af", f"apad,atrim=0:{dur:.2f}", "-c:v", "libx264", "-r", "30", "-c:a", "aac", "-ar", "44100", str(out))


# ------------------------------------------------------------- screen capture
DEMO_STEPS = [
    ("The boy is afraid of wolves.",
     "Here is the React frontend. I type an English sentence and press Translate. The FastAPI backend runs all three "
     "attention models with beam search, and returns their Khowar translations, dictionary matches for the words in "
     "the sentence, with romanization and part of speech, and the closest example sentence from the corpus."),
    ("Bring water from the river.",
     "A second sentence. The three models produce different outputs, which makes it easy to compare the attention "
     "mechanisms side by side."),
    ("My mother is cooking bread.",
     "Everything runs locally, on a laptop GPU or on a CPU, and the dictionary lookups make the tool useful even "
     "where the neural model is uncertain."),
]


CAPTIONS = [
    "All three attention models translate the same sentence — plus dictionary matches and the closest corpus example",
    "Compare the attention mechanisms side by side",
    "Runs locally on GPU or CPU",
]


def record_app(narrations):
    from playwright.sync_api import sync_playwright
    vid_dir = BUILD / "rec"
    vid_dir.mkdir(exist_ok=True)
    for old in vid_dir.glob("*.webm"):
        old.unlink()
    caption_js = """(t) => { let c = document.getElementById('__cap');
        if (!c) { c = document.createElement('div'); c.id='__cap';
          c.style.cssText='position:fixed;left:50%;bottom:28px;transform:translateX(-50%);max-width:1500px;'+
          'background:rgba(0,0,0,.72);color:#fff;font:28px Segoe UI,sans-serif;padding:14px 26px;border-radius:12px;'+
          'z-index:9999;text-align:center;line-height:1.35'; document.body.appendChild(c);} c.textContent=t; }"""
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vid_dir),
                                  record_video_size={"width": W, "height": H}, device_scale_factor=1)
        page = ctx.new_page()
        t_start = time.time()
        page.goto("http://localhost:3000", wait_until="networkidle")
        page.wait_for_timeout(1500)
        offsets = []
        for (sentence, _), dur in zip(DEMO_STEPS, narrations):
            seg_start = time.time()
            offsets.append(seg_start - t_start)
            page.evaluate("() => window.scrollTo({top: 0, behavior: 'smooth'})")
            page.evaluate(caption_js, CAPTIONS[len(offsets) - 1])
            box = page.locator("#outlined-basic")
            box.fill("")
            box.click()
            page.keyboard.type(sentence, delay=70)
            page.wait_for_timeout(400)
            page.get_by_role("button", name="Translate").click()
            page.wait_for_selector("text=Translation Results")
            page.wait_for_timeout(1200)
            page.mouse.wheel(0, 380)
            remaining = dur - (time.time() - seg_start) + 0.8
            page.wait_for_timeout(max(1500, int(remaining * 1000)))
        page.evaluate(caption_js, "Interactive API docs at /docs")
        page.goto("http://127.0.0.1:8000/docs", wait_until="networkidle")
        page.wait_for_timeout(3500)
        total = time.time() - t_start
        ctx.close()
        browser.close()
    webm = next(vid_dir.glob("*.webm"))
    return webm, offsets, total


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "reports/metrics.json").read_text())
    stats = json.loads((ROOT / "data/processed/stats.json").read_text(encoding="utf8"))
    M = metrics["models"]
    best = max(M, key=lambda a: M[a]["beam"]["chrf++"])
    rb = metrics["baselines"]["retrieval"]
    v1 = stats["v1"]

    segments = [
        (title_slide(metrics, stats),
         "English to Khowar neural machine translation. Khowar is the main language of Chitral, in northern Pakistan, "
         "and it has almost no digital resources. This project builds a cleaned parallel dataset, trains three "
         "Transformer models with different attention mechanisms, and serves them through a web application."),
        (slide("s01_data", "From a dictionary to a dataset", [
            f"Source: a digital Khowar\u2013English dictionary with example sentences.",
            f"v1 read the PDF line by line: {v1['english_truncated_sentences']} of {v1['rows']} English sentences were cut off, no romanization, no part of speech.",
            f"v2 parses the document structure: {stats['lexicon_entries']:,} entries with romanization and POS, {stats['parallel_pairs_by_type']['sentence']:,} complete sentence pairs.",
            "Leakage-free 80 / 10 / 10 split by sentence."],
            image=FIG / "dataset_overview.png", kicker="Data enhancement", image_box=(900, 290, 920, 420)),
         f"The data comes from a Khowar English dictionary. The first version read the PDF line by line, so "
         f"{v1['english_truncated_sentences']} English sentences were truncated, and the structure was lost. "
         f"Version two parses the dictionary's structure instead. It recovers {stats['lexicon_entries']} lexicon entries "
         f"with romanization and part of speech, and {stats['parallel_pairs_by_type']['sentence']} complete sentence pairs, "
         f"split so that no test sentence is ever seen in training."),
        (cleaning_slide(),
         "The Khowar text also needed cleaning. Stray diacritics, sense numbers, duplicated fragments and mixed Arabic and "
         f"Persian characters were removed. Diacritic noise dropped from {v1['khowar_diacritic_noise_ratio'] * 100:.0f} "
         "percent of characters to zero. The same normaliser runs on user input in the API."),
        (slide("s03_model", "One Transformer, three attention functions", [
            ("General:  e = s\u1d40h / \u221ad", (190, 215, 250)),
            ("Multiplicative:  e = s\u1d40W h / \u221ad", (250, 200, 180)),
            ("Additive:  e = v\u1d40 tanh(W\u2081h + W\u2082s)", (180, 240, 210)),
            f"3 encoder + 3 decoder layers, 8 heads, ~{M['general']['params_m']}M parameters.",
            "SentencePiece subwords, label smoothing, early stopping, beam search."], kicker="Model"),
         "The model is an encoder decoder Transformer. Each variant swaps the attention scoring function in every "
         "attention layer: general scaled dot product, multiplicative with a learned matrix, or additive, Bahdanau style. "
         "Subword tokenization helps with the small vocabulary and the inconsistent word spacing of the source."),
        (slide("s04_curves", "Training", [
            f"Best validation perplexity: " + ", ".join(f"{a} {M[a]['valid_ppl']:.1f}" for a in M),
            "Early stopping on validation loss, best checkpoint kept."],
            image=FIG / "loss_curves.png", kicker="Training", image_box=(120, 470, 1680, 520)),
         "All three models were trained with the same data, seed and hyperparameters, with early stopping on validation "
         "loss. The curves show where each model's best checkpoint was taken."),
        (slide("s05_results", "Results on the held-out test set", [
            f"Best model: {best} attention \u2014 chrF++ {M[best]['beam']['chrf++']:.1f}, BLEU {M[best]['beam']['bleu']:.1f}.",
            f"Retrieval baseline: chrF++ {rb['chrf++']:.1f}.",
            "chrF++ is the primary metric for a small, morphologically rich target."],
            image=FIG / "test_metrics.png", kicker="Evaluation", image_box=(120, 560, 1680, 430)),
         f"On the held-out test set, {best} attention scored best, with a chr F plus plus of "
         f"{M[best]['beam']['chrf++']:.1f}. With about one thousand training sentences, scores are modest, and the report "
         "compares them honestly against retrieval and dictionary baselines."),
        (slide("s06_attention", "What the models attend to", [], image=FIG / f"attention_{best}.png",
               kicker="Attention", image_box=(120, 260, 1680, 760)),
         "Attention maps show which English subwords each generated Khowar subword looks at, a useful check of whether "
         "the alignments make sense."),
        (slide("s07_arch", "Web application", [
            "React + Material UI frontend: type English, compare all three models.",
            "FastAPI backend: /translate, /lookup, /health, auto-generated /docs.",
            "Dictionary matches with romanization + POS, and the closest corpus example.",
            "Same text normaliser and tokenisers as training \u2014 no train/serve skew."], kicker="Deployment"),
         "The web app has a React and Material UI frontend and a FastAPI backend. Let's see it running."),
    ]
    closing = (slide("s09_end", "Thank you", [
        "Dataset v2  \u00b7  training + evaluation pipeline  \u00b7  web app  \u00b7  full report",
        "Python \u00b7 PyTorch \u00b7 SentencePiece \u00b7 sacreBLEU \u00b7 FastAPI \u00b7 React \u00b7 Material UI",
        "Source code and report: see the GitHub repository."], kicker="English \u2192 Khowar NMT"),
        "Thanks for watching. The code, the dataset pipeline and the full report are in the GitHub repository.")

    clips = []
    for i, (img, text) in enumerate(segments):
        wav = BUILD / f"n{i:02d}.wav"
        dur = tts(text, wav) + 0.9
        out = BUILD / f"c{i:02d}.mp4"
        still_clip(img, wav, dur, out)
        clips.append(out)
        print("slide", i, f"{dur:.1f}s")

    # live demo
    demo_wavs, demo_durs = [], []
    for j, (_, text) in enumerate(DEMO_STEPS):
        wav = BUILD / f"d{j}.wav"
        demo_durs.append(tts(text, wav))
        demo_wavs.append(wav)
    webm, offsets, total = record_app(demo_durs)
    inputs, filt = [], []
    for j, (wav, off) in enumerate(zip(demo_wavs, offsets)):
        inputs += ["-i", str(wav)]
        filt.append(f"[{j + 1}:a]adelay={int((off + 0.3) * 1000)}|{int((off + 0.3) * 1000)}[a{j}]")
    mix = "".join(f"[a{j}]" for j in range(len(demo_wavs)))
    filt.append(f"{mix}amix=inputs={len(demo_wavs)}:normalize=0,apad,atrim=0:{total:.2f}[aout]")
    demo_clip = BUILD / "c_demo.mp4"
    ff("-i", str(webm), *inputs, "-filter_complex", ";".join(filt),
       "-map", "0:v", "-map", "[aout]", "-vf", f"scale={W}:{H},format=yuv420p", "-r", "30",
       "-c:v", "libx264", "-c:a", "aac", "-ar", "44100", "-t", f"{total:.2f}", str(demo_clip))
    clips.append(demo_clip)

    wav = BUILD / "n_end.wav"
    dur = tts(closing[1], wav) + 1.2
    end = BUILD / "c_end.mp4"
    still_clip(closing[0], wav, dur, end)
    clips.append(end)

    lst = BUILD / "list.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips))
    ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "23", "-preset", "medium",
       "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(OUT))
    print("video ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
