import asyncio
import json
import math
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional

import edge_tts
import httpx
from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path("/tmp/mr_jobs")
BASE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Myanmar Recap Studio Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(BASE_DIR)), name="files")

VOICE_MAP = {
    "thiha_drama": ("my-MM-ThihaNeural", -2, 5),
    "nilar_story": ("my-MM-NilarNeural", 2, -2),
    "nilar_news": ("my-MM-NilarNeural", 0, 15),
    "thiha_suspense": ("my-MM-ThihaNeural", -5, -10),
    "ko_aung": ("my-MM-ThihaNeural", -1, 5),
    "may_casual": ("my-MM-NilarNeural", 1, 8),
}

LANG_CODE = {
    "မြန်မာ": "my",
    "English": "en",
    "ไทย": "th",
}


class DownloadRequest(BaseModel):
    url: str


class PreviewVoiceRequest(BaseModel):
    voice_key: str = "thiha_drama"
    speed_pct: int = 0
    pitch_hz: int = 0
    text: str = "မင်္ဂလာပါ၊ မြန်မာ Recap နမူနာ အသံပါ။"


def run_cmd(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-600:] or f"Command failed: {cmd[0]}")
    return proc


def probe_media(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = run_cmd(cmd, timeout=30)
    data = json.loads(proc.stdout)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    width, height = 720, 1280
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            width = int(s.get("width") or 720)
            height = int(s.get("height") or 1280)
            break
    return {"duration": duration, "width": width, "height": height}


def fmt_edge_rate(speed_pct: int) -> str:
    clamped = max(-50, min(80, int(speed_pct)))
    return f"{clamped:+d}%"


def fmt_edge_pitch(pitch_hz: int) -> str:
    clamped = max(-20, min(20, int(pitch_hz)))
    return f"{clamped:+d}Hz"


def srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int(round((seconds - math.floor(seconds)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_srt(text: str, total_duration: float) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    step = max(1.0, total_duration / len(lines))
    blocks = []
    for idx, line in enumerate(lines, start=1):
        start = (idx - 1) * step
        end = min(total_duration, idx * step) if idx < len(lines) else max(start + 1.0, total_duration)
        blocks.append(f"{idx}\n{srt_timestamp(start)} --> {srt_timestamp(end)}\n{line}\n")
    return "\n".join(blocks)


def hex_to_ass_color(hex_color: str, alpha: str = "00") -> str:
    h = (hex_color or "#fde047").strip().lstrip("#")
    if len(h) != 6:
        h = "fde047"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha}{b}{g}{r}"


async def transcribe_with_assemblyai(audio_path: Path, api_key: str) -> str:
    headers = {"authorization": api_key}
    async with httpx.AsyncClient(timeout=180.0) as client:
        with open(audio_path, "rb") as f:
            upload_res = await client.post(
                "https://api.assemblyai.com/v2/upload",
                headers=headers,
                content=f.read(),
            )
        if upload_res.status_code != 200:
            raise HTTPException(status_code=400, detail=f"AssemblyAI upload error: {upload_res.text[:200]}")
        upload_url = upload_res.json().get("upload_url")

        tx_res = await client.post(
            "https://api.assemblyai.com/v2/transcript",
            headers={**headers, "content-type": "application/json"},
            json={"audio_url": upload_url, "language_detection": True},
        )
        if tx_res.status_code != 200:
            raise HTTPException(status_code=400, detail=f"AssemblyAI transcript error: {tx_res.text[:200]}")
        tx_id = tx_res.json()["id"]

        for _ in range(90):
            await asyncio.sleep(2.5)
            poll = await client.get(f"https://api.assemblyai.com/v2/transcript/{tx_id}", headers=headers)
            data = poll.json()
            status = data.get("status")
            if status == "completed":
                return (data.get("text") or "").strip()
            if status == "error":
                raise HTTPException(status_code=400, detail=f"AssemblyAI error: {data.get('error')}")
    raise HTTPException(status_code=504, detail="AssemblyAI transcription timed out")


async def translate_text(text: str, target_lang_label: str, gemini_key: str = "") -> str:
    target_code = LANG_CODE.get(target_lang_label, "my")
    if not text.strip():
        return ""

    if gemini_key.strip():
        prompt = (
            f"Translate the following video script into natural spoken {target_lang_label} "
            f"suitable for a short TikTok recap voice-over. Break into short readable lines "
            f"(1 sentence per line). Return ONLY the translated lines.\n\n{text}"
        )
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key.strip()}"
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                if r.status_code == 200:
                    data = r.json()
                    out = (
                        data.get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                        .strip()
                    )
                    if out:
                        return out
        except Exception:
            pass

    # Free fallback via Google Translate
    try:
        translated = GoogleTranslator(source="auto", target=target_code).translate(text)
        if translated:
            return translated.strip()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}")
    return text


async def synthesize_edge_tts(text: str, voice_key: str, speed_pct: int, pitch_hz: int, out_path: Path) -> None:
    voice_name, preset_pitch, preset_rate = VOICE_MAP.get(voice_key, ("my-MM-ThihaNeural", 0, 0))
    rate = fmt_edge_rate(speed_pct + preset_rate)
    pitch = fmt_edge_pitch(pitch_hz + preset_pitch)
    communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=rate, pitch=pitch)
    await communicate.save(str(out_path))


def escape_sub_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:")


def parse_bool(val: str) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes", "on"}


@app.get("/")
def root():
    return {"ok": True, "service": "Myanmar Recap Studio API"}


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/download")
def api_download(payload: DownloadRequest):
    url = payload.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    job_id = uuid.uuid4().hex[:12]
    job_dir = BASE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(job_dir / "input.%(ext)s")

    try:
        run_cmd(
            [
                "yt-dlp",
                "--no-playlist",
                "-f",
                "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[ext=mp4]/b",
                "--merge-output-format",
                "mp4",
                "-o",
                out_tmpl,
                url,
            ],
            timeout=180,
        )
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"yt-dlp download failed: {str(exc)[:250]}")

    input_mp4 = job_dir / "input.mp4"
    if not input_mp4.exists():
        matches = list(job_dir.glob("input.*"))
        if not matches:
            raise HTTPException(status_code=400, detail="Downloaded video not found")
        input_mp4 = matches[0]

    meta = probe_media(input_mp4)
    return {
        "job_id": job_id,
        "filename": input_mp4.name,
        "duration": meta["duration"],
        "width": meta["width"],
        "height": meta["height"],
        "video_url": f"/files/{job_id}/{input_mp4.name}",
    }


@app.post("/api/preview_voice")
async def api_preview_voice(payload: PreviewVoiceRequest):
    text = (payload.text or "မင်္ဂလာပါ၊ မြန်မာ Recap နမူနာ အသံပါ။").strip()[:200]
    tmp_id = uuid.uuid4().hex[:10]
    out_mp3 = BASE_DIR / f"preview_{tmp_id}.mp3"
    try:
        await synthesize_edge_tts(text, payload.voice_key, payload.speed_pct, payload.pitch_hz, out_mp3)
        return FileResponse(str(out_mp3), media_type="audio/mpeg", filename="preview.mp3")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice preview failed: {exc}")


@app.post("/api/dub")
async def api_dub(
    job_id: Optional[str] = Form(default=None),
    video: Optional[UploadFile] = File(default=None),
    voiceover: Optional[UploadFile] = File(default=None),
    voice_key: str = Form(default="thiha_drama"),
    speed_pct: int = Form(default=20),
    pitch_hz: int = Form(default=0),
    lang: str = Form(default="မြန်မာ"),
    mode: str = Form(default="ai_recap"),
    ratio: str = Form(default="original"),
    script: str = Form(default=""),
    assembly_key: str = Form(default=""),
    gemini_key: str = Form(default=""),
    show_captions: str = Form(default="true"),
    full_band: str = Form(default="false"),
    text_size: int = Form(default=24),
    text_color: str = Form(default="#fde047"),
    outline_color: str = Form(default="#000000"),
    outline_width: int = Form(default=3),
    cap_box: str = Form(default="false"),
    position: str = Form(default="bottom"),
    mirror: str = Form(default="false"),
    hide_logo: str = Form(default="false"),
):
    if job_id and (BASE_DIR / job_id).exists():
        job_dir = BASE_DIR / job_id
        matches = list(job_dir.glob("input.*"))
        if not matches:
            raise HTTPException(status_code=404, detail="Job video not found")
        input_path = matches[0]
    elif video is not None:
        job_id = uuid.uuid4().hex[:12]
        job_dir = BASE_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(video.filename or "input.mp4").suffix or ".mp4"
        input_path = job_dir / f"input{suffix}"
        with open(input_path, "wb") as f:
            f.write(await video.read())
    else:
        raise HTTPException(status_code=400, detail="Video file or job_id is required")

    meta = probe_media(input_path)
    video_dur = max(1.0, meta["duration"])

    # 1. Determine script (manual or STT -> Translate)
    final_script = (script or "").strip()
    if not final_script:
        if not assembly_key.strip():
            raise HTTPException(
                status_code=400,
                detail="Auto-transcribe အတွက် Settings ထဲမှာ AssemblyAI key ထည့်ပါ (သို့မဟုတ် Extras tab မှာ Script ကိုယ်တိုင်ရေးပါ)",
            )
        audio_ext_path = job_dir / "source_audio.mp3"
        run_cmd(["ffmpeg", "-y", "-i", str(input_path), "-vn", "-ac", "1", "-ar", "16000", str(audio_ext_path)])
        raw_text = await transcribe_with_assemblyai(audio_ext_path, assembly_key.strip())
        if not raw_text:
            raise HTTPException(status_code=400, detail="Video ထဲမှာ စကားသံ မတွေ့ပါ")
        final_script = await translate_text(raw_text, lang, gemini_key)

    # 2. Voice-over audio
    vo_path = job_dir / "voiceover.mp3"
    if voiceover is not None:
        vo_suffix = Path(voiceover.filename or "voiceover.webm").suffix or ".webm"
        vo_path = job_dir / f"voiceover_upload{vo_suffix}"
        with open(vo_path, "wb") as f:
            f.write(await voiceover.read())
    else:
        await synthesize_edge_tts(final_script, voice_key, speed_pct, pitch_hz, vo_path)

    vo_meta = probe_media(vo_path)
    cap_dur = vo_meta["duration"] if vo_meta["duration"] > 0.5 else video_dur

    # 3. SRT subtitle file
    srt_path = job_dir / "subtitles.srt"
    srt_content = build_srt(final_script, cap_dur)
    srt_path.write_text(srt_content, encoding="utf-8")

    # 4. Build FFmpeg video filter chain
    vf_parts = []
    if parse_bool(mirror):
        vf_parts.append("hflip")

    ratio_dims = {
        "9:16": (720, 1280),
        "1:1": (720, 720),
        "4:5": (720, 900),
        "16:9": (1280, 720),
    }
    if ratio in ratio_dims:
        tw, th = ratio_dims[ratio]
        vf_parts.append(f"scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th}")
    else:
        # Ensure even dimensions for libx264
        vf_parts.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")

    filter_complex = None
    v_label = "vout"
    base_chain = ",".join(vf_parts)

    if parse_bool(full_band):
        # Blur bottom subtitle band (~14% height starting 6% from bottom)
        filter_complex = (
            f"[0:v]{base_chain},split=2[main][bandsrc];"
            f"[bandsrc]crop=iw:trunc(ih*0.14):0:trunc(ih*0.80),boxblur=18:2[blurred];"
            f"[main][blurred]overlay=0:trunc(H*0.80)[{v_label}]"
        )
    else:
        filter_complex = f"[0:v]{base_chain}[{v_label}]"

    if parse_bool(show_captions) and srt_content.strip():
        align = 5 if position == "middle" else 2
        margin_v = 0 if position == "middle" else 60
        primary_col = hex_to_ass_color(text_color)
        out_col = hex_to_ass_color(outline_color)
        border_style = 3 if parse_bool(cap_box) else 1
        fs = max(12, min(32, int(text_size * 0.72)))
        ow = max(0, min(5, int(outline_width)))
        style = (
            f"FontName=Noto Sans Myanmar,FontSize={fs},PrimaryColour={primary_col},"
            f"OutlineColour={out_col},BorderStyle={border_style},Outline={ow},"
            f"Alignment={align},MarginV={margin_v}"
        )
        sub_file = escape_sub_path(srt_path)
        filter_complex += f";[{v_label}]subtitles='{sub_file}':force_style='{style}'[vfinal]"
        v_map = "[vfinal]"
    else:
        v_map = f"[{v_label}]"

    output_path = job_dir / "output.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-i",
        str(vo_path),
        "-filter_complex",
        filter_complex,
        "-map",
        v_map,
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    run_cmd(cmd, timeout=300)

    return JSONResponse(
        {
            "job_id": job_id,
            "script": final_script,
            "output_url": f"/files/{job_id}/output.mp4",
            "srt_url": f"/files/{job_id}/subtitles.srt",
        }
    )
