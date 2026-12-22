# ==================== 1. AUTO SETUP (SAB KUCH EK SAATH) ====================
!apt-get update -qq && apt-get install -y -qq ffmpeg fonts-lohit-deva fonts-dejavu-core fontconfig curl unzip
!fc-cache -f
!test -f /root/.deno/bin/deno || (curl -fsSL https://deno.land/install.sh | sh -s -- -y)
!pip install -q -U "yt-dlp[default]" faster-whisper google-genai gradio pydantic

# ==================== 2. IMPORTS & CONFIGURATION ====================
import os
import json
import zipfile
import subprocess
import gradio as gr
from typing import List
from pydantic import BaseModel
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

# Deno ko PATH me add karna taaki YouTube links bina error ke download hon
os.environ["PATH"] = "/root/.deno/bin:" + os.environ.get("PATH", "")

WORK_DIR = os.path.abspath("agent_workspace")
os.makedirs(WORK_DIR, exist_ok=True)

def load_whisper_model(force_cpu=False):
    if not force_cpu:
        try:
            import torch
            if torch.cuda.is_available():
                return WhisperModel("small", device="cuda", compute_type="float16"), "cuda"
        except Exception:
            pass
    return WhisperModel("small", device="cpu", compute_type="int8"), "cpu"

print("⏳ Whisper AI load ho raha hai...")
whisper_model, whisper_device = load_whisper_model()
print(f"✅ AI Engine Ready! (Device: {whisper_device})")

# ==================== 3. AI SCHEMA & HELPERS ====================
class ClipItem(BaseModel):
    start: float
    end: float
    title: str
    caption: str

class ClipList(BaseModel):
    clips: List[ClipItem]

def get_video_duration(video_path):
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        capture_output=True, text=True
    )
    try:
        return float(res.stdout.strip())
    except Exception:
        return 60.0

def has_audio_stream(video_path):
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", video_path],
        capture_output=True, text=True
    )
    return bool(res.stdout.strip())

def download_video(url, cookies_file=None):
    out_path = os.path.join(WORK_DIR, "source_video.mp4")
    if os.path.exists(out_path):
        os.remove(out_path)

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--js-runtimes", "deno",
        "--remote-components", "ejs:npm",
        "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "-o", out_path,
    ]
    if cookies_file is not None:
        cookie_path = cookies_file if isinstance(cookies_file, str) else getattr(cookies_file, "name", None)
        if cookie_path and os.path.exists(cookie_path):
            cmd.extend(["--cookies", cookie_path])

    cmd.append(url.strip())

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"Video download nahi ho paya:\n{proc.stderr[-600:]}")
    return out_path

def transcribe_audio(video_path):
    global whisper_model, whisper_device
    if not has_audio_stream(video_path):
        return []

    try:
        segments, _ = whisper_model.transcribe(video_path, beam_size=5)
        seg_list = list(segments)
    except Exception as e:
        if whisper_device != "cpu":
            print(f"⚠️ GPU Whisper error ({e}), CPU par switch ho raha hai...")
            whisper_model, whisper_device = load_whisper_model(force_cpu=True)
            segments, _ = whisper_model.transcribe(video_path, beam_size=5)
            seg_list = list(segments)
        else:
            raise e

    transcript = []
    for seg in seg_list:
        txt = seg.text.strip()
        if txt:
            transcript.append({
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": txt
            })
    return transcript

def fallback_clips(transcript, total_dur):
    clips = []
    if total_dur <= 30.0:
        return [{
            "start": 0.0,
            "end": round(total_dur, 2),
            "title": "Status_Clip_1",
            "caption": transcript[0]["text"][:60] if transcript else "WhatsApp Status Cut"
        }]

    if len(transcript) >= 3:
        chunk_start = transcript[0]["start"]
        for i, seg in enumerate(transcript):
            if seg["end"] - chunk_start >= 18 or i == len(transcript) - 1:
                end_t = min(total_dur, max(chunk_start + 15, seg["end"]))
                end_t = min(end_t, chunk_start + 29)
                if end_t - chunk_start >= 5:
                    clips.append({
                        "start": round(chunk_start, 2),
                        "end": round(end_t, 2),
                        "title": f"Status_Clip_{len(clips)+1}",
                        "caption": seg["text"][:60]
                    })
                if len(clips) >= 3:
                    break
                if i + 1 < len(transcript):
                    chunk_start = transcript[i + 1]["start"]
    else:
        step = max(25.0, total_dur / 3.2)
        t = 0.0 if total_dur <= 40 else min(12.0, total_dur * 0.12)
        while t < total_dur - 5 and len(clips) < 3:
            end_t = min(total_dur, t + 26.0)
            clips.append({
                "start": round(t, 2),
                "end": round(end_t, 2),
                "title": f"Status_Clip_{len(clips)+1}",
                "caption": "WhatsApp Status Cut"
            })
            t += step
    return clips

def select_clips_with_ai(transcript, total_dur, api_key):
    if not api_key or not api_key.strip() or len(transcript) < 2:
        return fallback_clips(transcript, total_dur)
    try:
        client = genai.Client(api_key=api_key.strip())
        lines = "\n".join([f"[{s['start']}-{s['end']}] {s['text']}" for s in transcript[:1500]])
        prompt = f"""
        Video total duration: {total_dur:.1f} seconds.
        Neeche di gayi transcript me se sabse best, viral, emotional ya motivational 3 clips chuno
        jo WhatsApp Status / Instagram Reels ke liye perfect hon.
        Rules:
        - Har clip 15 se 29 seconds ki honi chahiye (0 se {total_dur:.1f} ke beech).
        - Adhure sentence par cut mat karna.
        - Title me sirf letters/numbers/underscore use karna.
        Transcript:
        {lines}
        """
        resp = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClipList
            )
        )
        data = json.loads(resp.text)
        valid = []
        for c in data.get("clips", [])[:3]:
            s = max(0.0, float(c["start"]))
            e = min(total_dur, float(c["end"]))
            if e - s >= 6.0:
                if e - s > 30.0:
                    e = s + 28.0
                valid.append({
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "title": c.get("title", f"Clip_{len(valid)+1}"),
                    "caption": c.get("caption", "")
                })
        return valid if valid else fallback_clips(transcript, total_dur)
    except Exception as e:
        print(f"AI Fallback active ({e})")
        return fallback_clips(transcript, total_dur)

# ==================== 4. SUBTITLES & FFMPEG STATUS EDITING ====================
def format_srt_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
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
    dur = round(clip["end"] - clip["start"], 2)
    safe_title = "".join(ch for ch in clip["title"] if ch.isalnum() or ch == "_") or f"status_{index}"
    out_file = os.path.join(WORK_DIR, f"{index}_{safe_title}.mp4")
    srt_file = os.path.join(WORK_DIR, f"sub_{index}.srt")

    has_subs = False
    if add_captions and transcript:
        has_subs = build_srt(transcript, start, clip["end"], srt_file)

    # Color Grading + Sharpening (Status Quality Pop)
    grade = "eq=contrast=1.08:saturation=1.18:brightness=0.02,unsharp=5:5:0.6:5:5:0.0"

    if edit_style == "Blur Background 9:16 (No Cut-Off)":
        base_filter = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,boxblur=25:10,eq=brightness=-0.12,setsar=1[bg];"
            f"[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,{grade},setsar=1[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
    else:
        base_filter = (
            f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,{grade},setsar=1"
        )

    if has_subs:
        sub_style = (
            "Fontsize=15,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,"
            "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginL=20,MarginR=20,MarginV=48"
        )
        escaped_srt = srt_file.replace("\\", "/").replace(":", "\\:")
        filter_complex = f"{base_filter},subtitles='{escaped_srt}':force_style='{sub_style}'[vout]"
    else:
        filter_complex = f"{base_filter}[vout]"

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-t", str(dur),
        "-i", source_video,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-r", "30",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        out_file
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.exists(srt_file):
        os.remove(srt_file)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg Edit Error:\n{proc.stderr[-600:]}")
    return out_file

# ==================== 5. MAIN AGENT PIPELINE ====================
def process_link(url, api_key, edit_style, add_captions, cookies_file, progress=gr.Progress()):
    if not url or not url.strip():
        return None, None, None, None, "❌ Pehle koi valid video link paste karein."

    try:
        for f in os.listdir(WORK_DIR):
            if f.endswith(".mp4") or f.endswith(".srt") or f.endswith(".zip"):
                os.remove(os.path.join(WORK_DIR, f))

        progress(0.1, desc="1/4 Video download ho raha hai...")
        src_video = download_video(url, cookies_file)
        total_dur = get_video_duration(src_video)

        progress(0.35, desc="2/4 Audio sun kar subtitles ban rahe hain...")
        transcript = transcribe_audio(src_video)

        progress(0.55, desc="3/4 AI sabse best viral Status moments chhant raha hai...")
        clips = select_clips_with_ai(transcript, total_dur, api_key)

        progress(0.7, desc=f"4/4 {len(clips)} clips par Status-Standard editing ho rahi hai...")
        output_files = []
        summary_lines = ["### ✅ Editing Complete! Aapke Status Clips Taiyar Hain:\n"]

        for idx, clip in enumerate(clips, start=1):
            progress(0.7 + (0.25 * idx / max(1, len(clips))), desc=f"Clip {idx}/{len(clips)} render ho rahi hai...")
            out_mp4 = render_status_clip(src_video, clip, transcript, idx, edit_style, add_captions)
            output_files.append(out_mp4)
            summary_lines.append(
                f"- **Clip {idx}:** `{clip['start']}s - {clip['end']}s` | Caption: *{clip.get('caption', '')}*"
            )

        zip_path = os.path.join(WORK_DIR, "all_status_clips.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fpath in output_files:
                zf.write(fpath, arcname=os.path.basename(fpath))

        while len(output_files) < 3:
            output_files.append(None)

        progress(1.0, desc="Done!")
        return output_files[0], output_files[1], output_files[2], zip_path, "\n".join(summary_lines)

    except Exception as e:
        return None, None, None, None, f"❌ **Error:**\n```\n{str(e)}\n```"

# ==================== 6. GRADIO WEB APP LAUNCH ====================
with gr.Blocks(title="AI Link-to-Status Video Agent") as demo:
    gr.Markdown(
        """
        # 🎬 AI Video Status Editor Agent
        Koi bhi **YouTube, Instagram, Facebook, X** link paste karein — yeh AI agent khud best moments nikal kar **1080x1920 Status-Standard Editing** (Color Grade + Blur Frame + Bold Subtitles) kar dega!
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            url_input = gr.Textbox(
                label="🔗 Video Link Paste Karein",
                placeholder="https://www.youtube.com/watch?v=... ya Instagram/FB link"
            )
            api_key_input = gr.Textbox(
                label="🔑 Gemini API Key (Optional - Smart Viral Selection ke liye)",
                placeholder="AIza... (Khali chhodne par bhi auto smart-cut chalega)",
                type="password"
            )
        with gr.Column(scale=1):
            style_input = gr.Radio(
                choices=["Blur Background 9:16 (No Cut-Off)", "Full Screen Crop 9:16"],
                value="Blur Background 9:16 (No Cut-Off)",
                label="🎨 Video Framing Style"
            )
            captions_input = gr.Checkbox(
                value=True,
                label="💬 Bold Yellow Auto-Captions Lagayein"
            )
            cookies_input = gr.File(
                label="🍪 Optional: cookies.txt (Agar YouTube 'bot check' error de toh)",
                file_types=[".txt"]
            )

    run_btn = gr.Button("🚀 Clips Nikalein & Edit Karein", variant="primary", size="lg")
    status_box = gr.Markdown("Taiyar hai. Upar video link daal kar button dabayein.")

    with gr.Row():
        clip1_out = gr.Video(label="📱 Status Clip 1")
        clip2_out = gr.Video(label="📱 Status Clip 2")
        clip3_out = gr.Video(label="📱 Status Clip 3")

    zip_out = gr.File(label="📦 Sabhi Clips Ek Saath Download Karein (ZIP)")

    run_btn.click(
        fn=process_link,
        inputs=[url_input, api_key_input, style_input, captions_input, cookies_input],
        outputs=[clip1_out, clip2_out, clip3_out, zip_out, status_box]
    )

demo.queue()
demo.launch(share=True, allowed_paths=[WORK_DIR])
