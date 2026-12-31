from fastapi import FastAPI, HTTPException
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

class VideoRequest(BaseModel):
    scenes: list[str]
    voice: str = "te-IN-ShrutiNeural"

def translate_to_english(text: str) -> str:
    try:
        base = "https://" + "https://googleapis.com"
        params = {"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text[:250]}
        res = requests.get(base, params=params, timeout=10).json()
        return "".join([item[0] for item in res[0]])
    except Exception:
        return "cinematic mysterious night house scene"

@app.get("/")
def home():
    return {"status": "Video Engine Running"}

@app.post("/generate")
async def generate_video(req: VideoRequest):
    if not req.scenes:
        raise HTTPException(status_code=400, detail="Scenes cannot be empty")
        
    job_id = str(uuid.uuid4())[:8]
    clips = []
    temp_files = []
    
    try:
        for idx, text in enumerate(req.scenes):
            audio_path = f"audio_{job_id}_{idx}.mp3"
            img_path = f"img_{job_id}_{idx}.jpg"
            temp_files.extend([audio_path, img_path])
            
            communicate = edge_tts.Communicate(text, req.voice)
            await communicate.save(audio_path)
            
            eng_scene = translate_to_english(text)
            prompt = requests.utils.quote(f"cinematic storybook illustration, dramatic lighting, {eng_scene}")
            img_base = "https://" + "image.pollinations.ai/prompt/"
            img_url = f"{img_base}{prompt}?width=854&height=480&nologo=true"
            img_res = requests.get(img_url, timeout=45)
            
            if img_res.status_code != 200 or len(img_res.content) < 1000:
                raise Exception("Image generation failed")
                
            with open(img_path, "wb") as f:
                f.write(img_res.content)
                
            audio_clip = AudioFileClip(audio_path)
            img_clip = ImageClip(img_path).with_duration(audio_clip.duration)
            img_clip = img_clip.resized(lambda t: 1 + 0.03 * t)
            video_clip = img_clip.with_audio(audio_clip)
            clips.append(video_clip)
            
        final_video = concatenate_videoclips(clips, method="compose")
        output_path = f"video_{job_id}.mp4"
        final_video.write_videofile(output_path, fps=20, codec="libx264", audio_codec="aac", preset="ultrafast")
        
        for clip in clips:
            clip.close()
        final_video.close()
        for f_path in temp_files:
            if os.path.exists(f_path):
                os.remove(f_path)
                
        return {"message": "Success", "video_file": output_path}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{filename}")
def download_video(filename: str):
    if os.path.exists(filename) and filename.endswith(".mp4"):
        return FileResponse(filename, media_type="video/mp4", filename=filename)
    raise HTTPException(status_code=404, detail="Video not found")
    
