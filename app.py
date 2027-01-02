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
from moviepy import ImageClip, AudioFileClip, concatenate_videoclips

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
    target_seconds: int = 100
    custom_audios: Optional[list[Optional[str]]] = None

def translate_to_english(text: str) -> str:
    try:
        host = "https://googleapis.com"
        url = f"https://{host}/translate_a/single"
        params = {"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text[:200]}
        res = requests.get(url, params=params, timeout=8).json()
        return "".join([item[0] for item in res[0]])
    except Exception:
        return "dramatic cinematic story scene"

def fetch_unique_scene_image(eng_scene: str, img_path: str, idx: int):
    seed = random.randint(10000, 999999) + idx * 777
    prompt = requests.utils.quote(f"cinematic storybook digital art, {eng_scene}, unique scene {idx+1}")
    
    # 1. Try Pollinations with unique seed & flux model
    try:
        img_host = "image.pollinations.ai"
        img_url = f"https://{img_host}/prompt/{prompt}?width=854&height=480&seed={seed}&model=flux&nologo=true"
        res = requests.get(img_url, timeout=25)
        if res.status_code == 200 and len(res.content) > 5000 and len(res.content) != 62781:
            with open(img_path, "wb") as f:
                f.write(res.content)
            return
    except Exception:
        pass

    # 2. Try Wikimedia Commons keyword search
    try:
        keywords = "+".join([w for w in eng_scene.split() if len(w) > 3][:3]) or "night+house"
        wiki_host = "commons.wikimedia.org"
        wiki_url = f"https://{wiki_host}/w/api.php?action=query&generator=search&gsrsearch={keywords}&gsrnamespace=6&gsrlimit=5&prop=imageinfo&iiprop=url&format=json"
        headers = {"User-Agent": "YagnamAI/1.0"}
        w_res = requests.get(wiki_url, headers=headers, timeout=10).json()
        pages = list(w_res.get("query", {}).get("pages", {}).values())
        if pages:
            chosen = pages[idx % len(pages)]
            pic_url = chosen["imageinfo"][0]["url"]
            if pic_url.lower().endswith((".jpg", ".jpeg", ".png")):
                p_res = requests.get(pic_url, headers=headers, timeout=15)
                if p_res.status_code == 200 and len(p_res.content) > 5000:
                    with open(img_path, "wb") as f:
                        f.write(p_res.content)
                    return
    except Exception:
        pass

    # 3. Guaranteed unique photo per scene
    fb_host = "picsum.photos"
    fb_res = requests.get(f"https://{fb_host}/seed/{seed}/854/480", timeout=15)
    with open(img_path, "wb") as f:
        f.write(fb_res.content)

async def process_video_job(job_id: str, scenes: list[str], voice: str, custom_audios: Optional[list[Optional[str]]]):
    clips = []
    temp_files = []
    try:
        for idx, text in enumerate(scenes):
            jobs[job_id]["status"] = f"Processing scene {idx + 1} of {len(scenes)}"
            audio_path = f"audio_{job_id}_{idx}.mp3"
            img_path = f"img_{job_id}_{idx}.jpg"
            temp_files.extend([audio_path, img_path])
            
            # Use Own Voice if uploaded for this scene, otherwise use AI Voice
            has_custom = custom_audios and idx < len(custom_audios) and custom_audios[idx]
            if has_custom:
                raw_b64 = custom_audios[idx].split(",")[-1]
                with open(audio_path, "wb") as f:
                    f.write(base64.b64decode(raw_b64))
            else:
                communicate = edge_tts.Communicate(text, voice)
                await communicate.save(audio_path)
            
            eng_scene = translate_to_english(text)
            fetch_unique_scene_image(eng_scene, img_path, idx)
                
            audio_clip = AudioFileClip(audio_path)
            img_clip = ImageClip(img_path).with_duration(audio_clip.duration)
            img_clip = img_clip.resized(lambda t: 1 + 0.04 * t)
            video_clip = img_clip.with_audio(audio_clip)
            clips.append(video_clip)
            
        jobs[job_id]["status"] = "Merging final video..."
        final_video = concatenate_videoclips(clips, method="compose")
        output_path = f"video_{job_id}.mp4"
        final_video.write_videofile(output_path, fps=20, codec="libx264", audio_codec="aac", preset="ultrafast")
        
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
    return {"status": "Yagnam AI Video Engine Running (Own Voice + Unique Images Ready)"}

@app.post("/generate")
async def generate_video(req: VideoRequest, background_tasks: BackgroundTasks):
    if not req.scenes:
        raise HTTPException(status_code=400, detail="Scenes cannot be empty")
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "starting", "video_file": None}
    background_tasks.add_task(process_video_job, job_id, req.scenes, req.voice, req.custom_audios)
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
    
