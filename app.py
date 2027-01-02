from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import edge_tts
import requests
import uuid
import random
import base64
import os
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import ImageClip, AudioFileClip, CompositeVideoClip, concatenate_videoclips

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs = {}

class VideoRequest(BaseModel):
    scenes: list[str]
    voice: str = "te-IN-ShrutiNeural"
    scene_voices: Optional[list[Optional[str]]] = None
    target_seconds: int = 100
    subtitles: bool = True
    custom_audios: Optional[list[Optional[str]]] = None

def translate_to_english(text: str) -> str:
    try:
        host = "https://googleapis.com"
        url = f"https://{host}/translate_a/single"
        params = {"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text[:200]}
        res = requests.get(url, params=params, timeout=8).json()
        return "".join([item[0] for item in res[0]])
    except Exception:
        return "cute Indian village cartoon story scene"

def fetch_2d_cartoon_image(eng_scene: str, img_path: str, idx: int):
    seed = random.randint(10000, 999999) + idx * 888
    cartoon_prompt = (
        f"cute 2D Indian village cartoon illustration, flat vector art style, "
        f"thick clean outlines, bright warm colors, expressive cartoon characters, {eng_scene}"
    )
    encoded_prompt = requests.utils.quote(cartoon_prompt)
    img_host = "image.pollinations.ai"

    for model in ["flux", "turbo"]:
        try:
            img_url = f"https://{img_host}/prompt/{encoded_prompt}?width=854&height=480&seed={seed}&model={model}&nologo=true"
            res = requests.get(img_url, timeout=30)
            if res.status_code == 200 and len(res.content) > 8000 and len(res.content) != 62781:
                with open(img_path, "wb") as f:
                    f.write(res.content)
                return
        except Exception:
            pass

    try:
        simple_prompt = requests.utils.quote(f"2D cartoon vector illustration, {eng_scene}")
        res = requests.get(f"https://{img_host}/prompt/{simple_prompt}?width=854&height=480&seed={seed+1}&nologo=true", timeout=25)
        if res.status_code == 200 and len(res.content) > 5000:
            with open(img_path, "wb") as f:
                f.write(res.content)
            return
    except Exception:
        pass

    fb_host = "picsum.photos"
    fb_res = requests.get(f"https://{fb_host}/seed/{seed}/854/480", timeout=15)
    with open(img_path, "wb") as f:
        f.write(fb_res.content)

def create_bottom_corner_subtitle_clip(caption_text: str, duration: float):
    overlay = Image.new("RGBA", (854, 480), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    wrapped = "\n".join(textwrap.wrap(caption_text, width=42)[:2])
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    x, y = 24, 480 - th - 26
    draw.rounded_rectangle([x - 10, y - 6, x + tw + 10, y + th + 6], radius=8, fill=(0, 0, 0, 175))
    draw.multiline_text((x, y), wrapped, font=font, fill=(255, 230, 80, 255))

    return ImageClip(np.array(overlay)).with_duration(duration)

async def process_video_job(
    job_id: str,
    scenes: list[str],
    default_voice: str,
    scene_voices: Optional[list[Optional[str]]],
    subtitles: bool,
    custom_audios: Optional[list[Optional[str]]],
):
    clips = []
    temp_files = []
    try:
        for idx, text in enumerate(scenes):
            jobs[job_id]["status"] = f"Making scene {idx + 1} of {len(scenes)}"
            audio_path = f"audio_{job_id}_{idx}.mp3"
            img_path = f"img_{job_id}_{idx}.jpg"
            temp_files.extend([audio_path, img_path])

            # 1. Check if this specific scene has Own Voice uploaded
            has_custom = custom_audios and idx < len(custom_audios) and custom_audios[idx]
            if has_custom:
                raw_b64 = custom_audios[idx].split(",")[-1]
                with open(audio_path, "wb") as f:
                    f.write(base64.b64decode(raw_b64))
            else:
                # 2. Otherwise use per-scene AI voice if chosen, or fallback to default voice
                chosen_voice = (
                    scene_voices[idx]
                    if scene_voices and idx < len(scene_voices) and scene_voices[idx]
                    else default_voice
                )
                communicate = edge_tts.Communicate(text, chosen_voice)
                await communicate.save(audio_path)

            eng_scene = translate_to_english(text)
            fetch_2d_cartoon_image(eng_scene, img_path, idx)

            audio_clip = AudioFileClip(audio_path)
            base_clip = ImageClip(img_path).with_duration(audio_clip.duration)
            base_clip = base_clip.resized(lambda t: 1 + 0.04 * t)

            if subtitles:
                sub_clip = create_bottom_corner_subtitle_clip(eng_scene, audio_clip.duration)
                video_clip = CompositeVideoClip([base_clip, sub_clip]).with_audio(audio_clip)
            else:
                video_clip = base_clip.with_audio(audio_clip)

            clips.append(video_clip)

        jobs[job_id]["status"] = "Merging final multi-voice video..."
        final_video = concatenate_videoclips(clips, method="compose")
        output_path = f"video_{job_id}.mp4"
        final_video.write_videofile(output_path, fps=24, codec="libx264", audio_codec="aac", preset="ultrafast")

        for clip in clips:
            clip.close()
        final_video.close()
        for f_path in temp_files:
            if os.path.exists(f_path):
                os.remove(f_path)

        jobs[job_id] = {"status": "completed", "video_file": output_path}
    except Exception as e:
        jobs[job_id] = {"status": "failed", "error": str(e)}

@app.get("/")
def home():
    return {"status": "Yagnam AI Multi-Voice + Own Voice 2D Cartoon Engine Running"}

@app.post("/generate")
async def generate_video(req: VideoRequest, background_tasks: BackgroundTasks):
    if not req.scenes:
        raise HTTPException(status_code=400, detail="Scenes cannot be empty")
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "starting", "video_file": None}
    background_tasks.add_task(
        process_video_job, job_id, req.scenes, req.voice, req.scene_voices, req.subtitles, req.custom_audios
    )
    return {"message": "Started", "job_id": job_id}

@app.get("/status/{job_id}")
def check_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]

@app.get("/download/{filename}")
def download_video(filename: str):
    if os.path.exists(filename) and filename.endswith(".mp4"):
        return FileResponse(filename, media_type="video/mp4", filename=filename)
    raise HTTPException(status_code=404, detail="Video not found")
    from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import edge_tts
import requests
import uuid
import random
import base64
import os
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import ImageClip, AudioFileClip, CompositeVideoClip, concatenate_videoclips

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs = {}

class VideoRequest(BaseModel):
    scenes: list[str]
    voice: str = "te-IN-ShrutiNeural"
    scene_voices: Optional[list[Optional[str]]] = None
    target_seconds: int = 100
    subtitles: bool = True
    custom_audios: Optional[list[Optional[str]]] = None

def translate_to_english(text: str) -> str:
    try:
        host = "https://googleapis.com"
        url = f"https://{host}/translate_a/single"
        params = {"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text[:200]}
        res = requests.get(url, params=params, timeout=8).json()
        return "".join([item[0] for item in res[0]])
    except Exception:
        return "cute Indian village cartoon story scene"

def fetch_2d_cartoon_image(eng_scene: str, img_path: str, idx: int):
    seed = random.randint(10000, 999999) + idx * 888
    cartoon_prompt = (
        f"cute 2D Indian village cartoon illustration, flat vector art style, "
        f"thick clean outlines, bright warm colors, expressive cartoon characters, {eng_scene}"
    )
    encoded_prompt = requests.utils.quote(cartoon_prompt)
    img_host = "image.pollinations.ai"

    for model in ["flux", "turbo"]:
        try:
            img_url = f"https://{img_host}/prompt/{encoded_prompt}?width=854&height=480&seed={seed}&model={model}&nologo=true"
            res = requests.get(img_url, timeout=30)
            if res.status_code == 200 and len(res.content) > 8000 and len(res.content) != 62781:
                with open(img_path, "wb") as f:
                    f.write(res.content)
                return
        except Exception:
            pass

    try:
        simple_prompt = requests.utils.quote(f"2D cartoon vector illustration, {eng_scene}")
        res = requests.get(f"https://{img_host}/prompt/{simple_prompt}?width=854&height=480&seed={seed+1}&nologo=true", timeout=25)
        if res.status_code == 200 and len(res.content) > 5000:
            with open(img_path, "wb") as f:
                f.write(res.content)
            return
    except Exception:
        pass

    fb_host = "picsum.photos"
    fb_res = requests.get(f"https://{fb_host}/seed/{seed}/854/480", timeout=15)
    with open(img_path, "wb") as f:
        f.write(fb_res.content)

def create_bottom_corner_subtitle_clip(caption_text: str, duration: float):
    overlay = Image.new("RGBA", (854, 480), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    wrapped = "\n".join(textwrap.wrap(caption_text, width=42)[:2])
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    x, y = 24, 480 - th - 26
    draw.rounded_rectangle([x - 10, y - 6, x + tw + 10, y + th + 6], radius=8, fill=(0, 0, 0, 175))
    draw.multiline_text((x, y), wrapped, font=font, fill=(255, 230, 80, 255))

    return ImageClip(np.array(overlay)).with_duration(duration)

async def process_video_job(
    job_id: str,
    scenes: list[str],
    default_voice: str,
    scene_voices: Optional[list[Optional[str]]],
    subtitles: bool,
    custom_audios: Optional[list[Optional[str]]],
):
    clips = []
    temp_files = []
    try:
        for idx, text in enumerate(scenes):
            jobs[job_id]["status"] = f"Making scene {idx + 1} of {len(scenes)}"
            audio_path = f"audio_{job_id}_{idx}.mp3"
            img_path = f"img_{job_id}_{idx}.jpg"
            temp_files.extend([audio_path, img_path])

            # 1. Check if this specific scene has Own Voice uploaded
            has_custom = custom_audios and idx < len(custom_audios) and custom_audios[idx]
            if has_custom:
                raw_b64 = custom_audios[idx].split(",")[-1]
                with open(audio_path, "wb") as f:
                    f.write(base64.b64decode(raw_b64))
            else:
                # 2. Otherwise use per-scene AI voice if chosen, or fallback to default voice
                chosen_voice = (
                    scene_voices[idx]
                    if scene_voices and idx < len(scene_voices) and scene_voices[idx]
                    else default_voice
                )
                communicate = edge_tts.Communicate(text, chosen_voice)
                await communicate.save(audio_path)

            eng_scene = translate_to_english(text)
            fetch_2d_cartoon_image(eng_scene, img_path, idx)

            audio_clip = AudioFileClip(audio_path)
            base_clip = ImageClip(img_path).with_duration(audio_clip.duration)
            base_clip = base_clip.resized(lambda t: 1 + 0.04 * t)

            if subtitles:
                sub_clip = create_bottom_corner_subtitle_clip(eng_scene, audio_clip.duration)
                video_clip = CompositeVideoClip([base_clip, sub_clip]).with_audio(audio_clip)
            else:
                video_clip = base_clip.with_audio(audio_clip)

            clips.append(video_clip)

        jobs[job_id]["status"] = "Merging final multi-voice video..."
        final_video = concatenate_videoclips(clips, method="compose")
        output_path = f"video_{job_id}.mp4"
        final_video.write_videofile(output_path, fps=24, codec="libx264", audio_codec="aac", preset="ultrafast")

        for clip in clips:
            clip.close()
        final_video.close()
        for f_path in temp_files:
            if os.path.exists(f_path):
                os.remove(f_path)

        jobs[job_id] = {"status": "completed", "video_file": output_path}
    except Exception as e:
        jobs[job_id] = {"status": "failed", "error": str(e)}

@app.get("/")
def home():
    return {"status": "Yagnam AI Multi-Voice + Own Voice 2D Cartoon Engine Running"}

@app.post("/generate")
async def generate_video(req: VideoRequest, background_tasks: BackgroundTasks):
    if not req.scenes:
        raise HTTPException(status_code=400, detail="Scenes cannot be empty")
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "starting", "video_file": None}
    background_tasks.add_task(
        process_video_job, job_id, req.scenes, req.voice, req.scene_voices, req.subtitles, req.custom_audios
    )
    return {"message": "Started", "job_id": job_id}

@app.get("/status/{job_id}")
def check_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]

@app.get("/download/{filename}")
def download_video(filename: str):
    if os.path.exists(filename) and filename.endswith(".mp4"):
        return FileResponse(filename, media_type="video/mp4", filename=filename)
    raise HTTPException(status_code=404, detail="Video not found")
    
