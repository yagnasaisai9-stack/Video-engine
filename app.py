from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import edge_tts
import requests
import uuid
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

def translate_to_english(text: str) -> str:
    try:
        host = "https://googleapis.com"
        url = f"https://{host}/translate_a/single"
        params = {"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text[:200]}
        res = requests.get(url, params=params, timeout=8).json()
        return "".join([item[0] for item in res[0]])
    except Exception:
        return "dramatic cinematic story scene"

async def process_video_job(job_id: str, scenes: list[str], voice: str):
    clips = []
    temp_files = []
    try:
        for idx, text in enumerate(scenes):
            jobs[job_id]["status"] = f"Processing scene {idx + 1} of {len(scenes)}"
            audio_path = f"audio_{job_id}_{idx}.mp3"
            img_path = f"img_{job_id}_{idx}.jpg"
            temp_files.extend([audio_path, img_path])
            
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(audio_path)
            
            eng_scene = translate_to_english(text)
            prompt = requests.utils.quote(f"cinematic storybook illustration, {eng_scene}")
            img_host = "image.pollinations.ai"
            img_url = f"https://{img_host}/prompt/{prompt}?width=854&height=480&nologo=true"
            
            img_saved = False
            try:
                img_res = requests.get(img_url, timeout=25)
                if img_res.status_code == 200 and len(img_res.content) > 2000:
                    with open(img_path, "wb") as f:
                        f.write(img_res.content)
                    img_saved = True
            except Exception:
                pass
                
            if not img_saved:
                fb_host = "picsum.photos"
                fallback_url = f"https://{fb_host}/seed/{job_id}{idx}/854/480"
                fb_res = requests.get(fallback_url, timeout=15)
                with open(img_path, "wb") as f:
                    f.write(fb_res.content)
                
            audio_clip = AudioFileClip(audio_path)
            img_clip = ImageClip(img_path).with_duration(audio_clip.duration)
            img_clip = img_clip.resized(lambda t: 1 + 0.03 * t)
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
    return {"status": "Yagnam AI Video Engine Running (Up to 30 mins supported)"}

@app.post("/generate")
async def generate_video(req: VideoRequest, background_tasks: BackgroundTasks):
    if not req.scenes:
        raise HTTPException(status_code=400, detail="Scenes cannot be empty")
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "starting", "video_file": None}
    background_tasks.add_task(process_video_job, job_id, req.scenes, req.voice)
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

    
