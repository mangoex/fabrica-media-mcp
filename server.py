import os
import subprocess
from pathlib import Path
from fastmcp import FastMCP
import edge_tts
from faster_whisper import WhisperModel
from starlette.staticfiles import StaticFiles
from starlette.routing import Mount
import uvicorn

MEDIA_DIR = Path("/data/media")
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")

def build_media_url(filename: str) -> str:
    relative = f"/media/{filename}"
    return f"{PUBLIC_URL}{relative}" if PUBLIC_URL else relative

mcp = FastMCP("FabricaMediaMCP")

_whisper_model = None
def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


@mcp.tool()
async def edge_tts_generate(
    text: str,
    output_filename: str = "voz.mp3",
    voice: str = "es-MX-DaliaNeural",
) -> dict:
    """Genera voz en off neuronal gratuita con Microsoft Edge TTS y sus subtitulos .vtt."""
    audio_path = MEDIA_DIR / output_filename
    vtt_path = audio_path.with_suffix(".vtt")

    communicate = edge_tts.Communicate(text, voice)
    submaker = edge_tts.SubMaker()

    with open(audio_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                if hasattr(submaker, "feed"):
                    submaker.feed(chunk)
                else:
                    submaker.create_sub((chunk["offset"], chunk["duration"]), chunk["text"])

    subs_text = submaker.get_srt() if hasattr(submaker, "get_srt") else submaker.generate_subs()
    with open(vtt_path, "w", encoding="utf-8") as f:
        f.write(subs_text)

    return {
        "audio_path": str(audio_path),
        "audio_url": build_media_url(audio_path.name),
        "subtitles_vtt_path": str(vtt_path),
        "subtitles_vtt_url": build_media_url(vtt_path.name),
        "voice": voice,
    }


@mcp.tool()
def whisper_transcribe(
    media_filename: str,
    language: str = "es",
) -> dict:
    """Transcribe un audio o video en /data/media usando faster-whisper y devuelve segmentos con timestamps."""
    file_path = MEDIA_DIR / media_filename
    if not file_path.exists():
        return {"error": f"No existe el archivo {file_path}"}

    model = get_whisper()
    segments, info = model.transcribe(str(file_path), language=language)
    results = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments
    ]
    return {"language": info.language, "duration": info.duration, "segments": results}


@mcp.tool()
def ffmpeg_run(args: list[str]) -> dict:
    """Ejecuta comandos FFmpeg sobre archivos en /data/media (cortar, unir, escalar 720p->1080p, mezclar audio)."""
    cmd = ["ffmpeg", "-y"] + args
    proc = subprocess.run(cmd, cwd=MEDIA_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"error": proc.stderr[-1000:]}
    return {"status": "ok", "message": "FFmpeg ejecutado correctamente"}


@mcp.tool()
def ytdlp_download_reference(
    url: str,
    output_name: str = "referencia.mp4",
) -> dict:
    """Descarga un video de referencia (ej. YouTube) en /data/media para analizarlo."""
    output_path = MEDIA_DIR / output_name
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=720]+bestaudio/best[height<=720]",
        "--merge-output-format", "mp4",
        "-o", str(output_path),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"error": proc.stderr[-1000:]}
    return {
        "status": "ok",
        "video_path": str(output_path),
        "video_url": build_media_url(output_path.name),
    }


@mcp.tool()
def list_media_files() -> dict:
    """Lista los archivos disponibles en /data/media junto con sus URLs públicas."""
    files = [f.name for f in sorted(MEDIA_DIR.iterdir()) if f.is_file()]
    return {
        "files": files,
        "urls": [build_media_url(f) for f in files],
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app = mcp.http_app(path="/mcp") if hasattr(mcp, "http_app") else mcp.streamable_http_app()
    app.routes.insert(0, Mount("/media", app=StaticFiles(directory=str(MEDIA_DIR)), name="media"))
    uvicorn.run(app, host="0.0.0.0", port=port)