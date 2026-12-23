import os
import json
import time
import zipfile
import subprocess
import gradio as gr
from typing import List
from pydantic import BaseModel
from google import genai
from google.genai import types

MODEL = "gemini-3.8-flash"
WORK_DIR = os.path.abspath("agent_workspace")
os.makedirs(WORK_DIR, exist_ok=True)


class ClipItem(BaseModel):
    start: float
    end: float
    title: str
    caption: str


class ClipList(BaseModel):
    clips: List[ClipItem]


class Segment(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    segments: List[Segment]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def get_video_duration(path):
    res = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", path])
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 60.0


def has_audio_stream(path):
    res = run(["ffprobe", "-v", "error", "-select_streams", "a",
               "-show_entries", "stream=index", "-of", "csv=p=0", path])
    return bool(res.stdout.strip())


def download_video(url, cookies_file=None):
    out_path = os.path.join(WORK_DIR, "source_video.mp4")
    cmd = [
        "yt-dlp", "--no-playlist",
        "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720]+ba/b",
        "--merge-output-format", "mp4",
        "-o", out_path,
    ]
    if cookies_file is not None:
        cookie_path = cookies_file if isinstance(cookies_file, str) else getattr(cookies_file, "name", None)
        if cookie_path and os.path.exists(cookie_path):
            cmd.extend(["--cookies", cookie_path])
    cmd.append(url.strip())
    proc = run(cmd)
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"Video download nahi ho paya:\n{proc.stderr[-600:]}")
    return out_path


def transcribe_audio(video_path, api_key):
    """Whisper ki jagah Gemini se transcription."""
    if not api_key or not has_audio_stream(video_path):
        return []
    audio = os.path.join(WORK_DIR, "audio.mp3")
    run(["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000",
         "-b:a", "48k", audio])
    try:
        client = genai.Client(api_key=api_key)
        uploaded = client.files.upload(file=audio)
        for _ in range(60):
            if not uploaded.state or uploaded.state.name != "PROCESSING":
                break
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)
        resp = client.models.generate_content(
            model=MODEL,
            contents=[
                uploaded,
                "Transcribe this audio in its spoken language. Return short subtitle "
                "segments (max 8 words each) with start and end times in seconds.",
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Transcript,
            ),
        )
        data = json.loads(resp.text)
        return [s for s in data.get("segments", []) if s["text"].strip()]
    except Exception as e:
        print(f"Transcription error: {e}")
        return []


def fallback_clips(total_dur):
    clips = []
    t = 0.0 if total_dur <= 40 else min(12.0, total_dur * 0.12)
    step = max(27.0, total_dur / 3.2)
    while t < total_dur - 5 and len(clips) < 3:
        clips.append({
            "start": round(t, 2),
            "end": round(min(total_dur, t + 26.0), 2),
            "title": f"Status_Clip_{len(clips) + 1}",
            "caption": "WhatsApp Status Cut",
        })
        t += step
    return clips


def select_clips_with_ai(transcript, total_dur, api_key):
    if not api_key or len(transcript) < 2:
        return fallback_clips(total_dur)
    try:
        client = genai.Client(api_key=api_key)
        lines = "\n".join(f"[{s['start']}-{s['end']}] {s['text']}" for s in transcript[:1500])
        prompt = f"""
Video total duration: {total_dur:.1f} seconds.
Is transcript me se sabse best 3 clips chuno jo WhatsApp Status ke liye perfect hon.
Rules: har clip 15 se 29 seconds ki ho, adhure sentence par cut mat karna,
title me sirf letters/numbers/underscore.
Transcript:
{lines}
"""
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClipList,
            ),
        )
        valid = []
        for c in json.loads(resp.text).get("clips", [])[:3]:
            s = max(0.0, float(c["start"]))
            e = min(total_dur, float(c["end"]), s + 29.0)
            if e - s >= 6.0:
                valid.append({"start": round(s, 2), "end": round(e, 2),
                              "title": c.get("title", ""), "caption": c.get("caption", "")})
        return valid or fallback_clips(total_dur)
    except Exception as e:
        print(f"AI Fallback active ({e})")
        return fallback_clips(total_dur)


def format_srt_time(seconds):
    millis = int(round(seconds * 1000))
    hrs, millis = divmod(millis, 3600000)
    mins, millis = divmod(millis, 60000)
    secs, millis = divmod(millis, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_srt(transcript, clip_start, clip_end, srt_path):
    idx = 1
    with open(srt_path, "w", encoding="utf-8") as f:
        for seg in transcript:
            if seg["end"] > clip_start and seg["start"] < clip_end:
                s = max(0.0, seg["start"] - clip_start)
                e = min(clip_end - clip_start, seg["end"] - clip_start)
                if e - s > 0.2:
                    f.write(f"{idx}\n{format_srt_time(s)} --> {format_srt_time(e)}\n{seg['text']}\n\n")
                    idx += 1
    return idx > 1


def render_status_clip(source_video, clip, transcript, index, edit_style, add_captions):
    start = clip["start"]
    dur = round(clip["end"] - start, 2)
    safe_title = "".join(ch for ch in clip["title"] if ch.isalnum() or ch == "_") or f"status_{index}"
    out_file = os.path.join(WORK_DIR, f"{index}_{safe_title}.mp4")
    srt_file = os.path.join(WORK_DIR, f"sub_{index}.srt")
    has_subs = bool(add_captions and transcript) and build_srt(transcript, start, clip["end"], srt_file)

    grade = "eq=contrast=1.08:saturation=1.18:brightness=0.02"
    if edit_style == "Blur Background 9:16 (No Cut-Off)":
        base = (
            "[0:v]split[a][b];"
            "[a]scale=180:320:force_original_aspect_ratio=increase,crop=180:320,"
            "boxblur=6:3,scale=720:1280,setsar=1[bg];"
            f"[b]scale=720:1280:force_original_aspect_ratio=decrease,{grade},setsar=1[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
    else:
        base = f"[0:v]scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,{grade},setsar=1"

    if has_subs:
        style = ("Fontsize=15,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,"
                 "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginL=20,MarginR=20,MarginV=48")
        escaped = srt_file.replace("\\", "/").replace(":", "\\:")
        base += f",subtitles='{escaped}':force_style='{style}'"

    proc = run([
        "ffmpeg", "-y", "-ss", str(start), "-t", str(dur), "-i", source_video,
        "-filter_complex", base + "[vout]", "-map", "[vout]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "1",
        "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", out_file,
    ])
    if os.path.exists(srt_file):
        os.remove(srt_file)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg Edit Error:\n{proc.stderr[-600:]}")
    return out_file


def process_link(url, api_key, edit_style, add_captions, cookies_file, progress=gr.Progress()):
    if not url or not url.strip():
        return None, None, None, None, "❌ Pehle koi valid video link paste karein."
    api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    try:
        for f in os.listdir(WORK_DIR):
            os.remove(os.path.join(WORK_DIR, f))

        progress(0.1, desc="1/4 Video download ho raha hai...")
        src = download_video(url, cookies_file)
        total_dur = get_video_duration(src)

        progress(0.35, desc="2/4 Subtitles ban rahe hain...")
        transcript = transcribe_audio(src, api_key)

        progress(0.55, desc="3/4 Best moments chune ja rahe hain...")
        clips = select_clips_with_ai(transcript, total_dur, api_key)

        outputs = []
        summary = ["### ✅ Aapke Status Clips Taiyar Hain:\n"]
        for i, clip in enumerate(clips, start=1):
            progress(0.6 + 0.35 * i / len(clips), desc=f"Clip {i}/{len(clips)} render ho rahi hai...")
            outputs.append(render_status_clip(src, clip, transcript, i, edit_style, add_captions))
            summary.append(f"- **Clip {i}:** `{clip['start']}s - {clip['end']}s` | {clip.get('caption', '')}")

        zip_path = os.path.join(WORK_DIR, "all_status_clips.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for p in outputs:
                zf.write(p, arcname=os.path.basename(p))

        outputs += [None] * (3 - len(outputs))
        return outputs[0], outputs[1], outputs[2], zip_path, "\n".join(summary)
    except Exception as e:
        return None, None, None, None, f"❌ **Error:**\n```\n{e}\n```"


with gr.Blocks(title="AI Link-to-Status Video Agent") as demo:
    gr.Markdown("# 🎬 AI Video Status Editor\nVideo link paste karein, Status clips paayein.")
    with gr.Row():
        with gr.Column(scale=2):
            url_input = gr.Textbox(label="🔗 Video Link", placeholder="https://...")
            api_key_input = gr.Textbox(label="🔑 Gemini API Key (captions ke liye)", type="password")
        with gr.Column(scale=1):
            style_input = gr.Radio(
                choices=["Blur Background 9:16 (No Cut-Off)", "Full Screen Crop 9:16"],
                value="Blur Background 9:16 (No Cut-Off)",
                label="🎨 Framing Style",
            )
            captions_input = gr.Checkbox(value=True, label="💬 Yellow Captions")
            cookies_input = gr.File(label="🍪 Optional: cookies.txt", file_types=[".txt"])

    run_btn = gr.Button("🚀 Clips Nikalein", variant="primary", size="lg")
    status_box = gr.Markdown("Link daal kar button dabayein.")
    with gr.Row():
        clip1 = gr.Video(label="📱 Clip 1")
        clip2 = gr.Video(label="📱 Clip 2")
        clip3 = gr.Video(label="📱 Clip 3")
    zip_out = gr.File(label="📦 ZIP Download")

    run_btn.click(
        fn=process_link,
        inputs=[url_input, api_key_input, style_input, captions_input, cookies_input],
        outputs=[clip1, clip2, clip3, zip_out, status_box],
    )

demo.queue(default_concurrency_limit=1)
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    allowed_paths=[WORK_DIR],
)
