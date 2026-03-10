import uuid
import json
import shutil
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse
from groq import Groq
from pydub import AudioSegment

from config import GROQ_API_KEY

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent
UPLOAD_DIR     = BASE_DIR / "uploads"
TRANSCRIPT_DIR = BASE_DIR / "transcripts"
CHUNKS_DIR     = BASE_DIR / "chunks"      # temp folder for audio chunks

UPLOAD_DIR.mkdir(exist_ok=True)
TRANSCRIPT_DIR.mkdir(exist_ok=True)
CHUNKS_DIR.mkdir(exist_ok=True)

# ── Groq client ───────────────────────────────────────────────────────────────
client = Groq(api_key=GROQ_API_KEY)

ALLOWED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".webm", ".flac"}

GROQ_MAX_BYTES    = 20 * 1024 * 1024   # 20 MB — stay under Groq's 25 MB limit
CHUNK_MINUTES     = 10                  # split into 10-minute chunks

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Interview Transcription API",
    description="Upload a pre-recorded interview and get a structured JSON transcript via Groq Whisper.",
    version="1.0.0",
)


# ── Helper: Compress audio ────────────────────────────────────────────────────
def compress_audio(input_path: Path) -> Path:
    """
    Convert any audio to mono 16kHz MP3 at 32kbps.
    This is more than enough quality for speech and shrinks files ~70%.
    e.g. 39 MB stereo WAV → ~8 MB MP3
    """
    print(f"  Compressing {input_path.stat().st_size / 1024 / 1024:.1f} MB...")
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1)        # stereo → mono
    audio = audio.set_frame_rate(16000)  # 16kHz is enough for speech

    compressed_path = input_path.with_suffix(".mp3")
    audio.export(compressed_path, format="mp3", bitrate="32k")

    original_mb   = input_path.stat().st_size / 1024 / 1024
    compressed_mb = compressed_path.stat().st_size / 1024 / 1024
    print(f"  Compressed: {original_mb:.1f} MB → {compressed_mb:.1f} MB ✓")
    return compressed_path


# ── Helper: Split audio into chunks ──────────────────────────────────────────
def split_into_chunks(audio_path: Path, interview_id: str) -> list[dict]:
    """
    Split audio into CHUNK_MINUTES-minute pieces.
    Returns a list of { path, start_offset_ms } dicts.
    """
    audio          = AudioSegment.from_file(audio_path)
    chunk_ms       = CHUNK_MINUTES * 60 * 1000
    total_ms       = len(audio)
    chunks         = []
    chunk_dir      = CHUNKS_DIR / interview_id
    chunk_dir.mkdir(exist_ok=True)

    print(f"  Splitting into {CHUNK_MINUTES}-min chunks (total {total_ms/1000/60:.1f} min)...")

    start = 0
    idx   = 0
    while start < total_ms:
        end        = min(start + chunk_ms, total_ms)
        chunk      = audio[start:end]
        chunk_path = chunk_dir / f"chunk_{idx:03d}.mp3"
        chunk.export(chunk_path, format="mp3", bitrate="32k")
        chunks.append({"path": chunk_path, "start_offset_ms": start})
        print(f"  Chunk {idx}: {start/1000:.0f}s → {end/1000:.0f}s  ({chunk_path.stat().st_size/1024/1024:.1f} MB)")
        start += chunk_ms
        idx   += 1

    print(f"  Created {len(chunks)} chunks ✓")
    return chunks


# ── Helper: Transcribe a single file via Groq ─────────────────────────────────
def transcribe_file(audio_path: Path, language: str | None) -> dict:
    """Send one audio file to Groq and return raw response."""
    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            file=(audio_path.name, f),
            model="whisper-large-v3",
            response_format="verbose_json",
            language=language,
            temperature=0.0,
        )
    return response


# ── Helper: Merge chunk transcripts ──────────────────────────────────────────
def merge_chunks(chunk_results: list[dict]) -> tuple[str, list[dict]]:
    """
    Merge transcripts from multiple chunks into one.
    Adjusts timestamps so they're relative to the full interview, not each chunk.
    Returns (full_text, merged_segments).
    """
    all_segments = []
    full_texts   = []
    segment_id   = 1

    for chunk in chunk_results:
        offset_s = chunk["start_offset_ms"] / 1000   # convert ms → seconds
        response = chunk["response"]

        full_texts.append(response.text.strip())

        if hasattr(response, "segments") and response.segments:
            for seg in response.segments:
                # Groq returns segments as dicts
                start = seg["start"] if isinstance(seg, dict) else seg.start
                end   = seg["end"]   if isinstance(seg, dict) else seg.end
                text  = seg["text"]  if isinstance(seg, dict) else seg.text
                all_segments.append({
                    "segment_id": segment_id,
                    "start":      round(start + offset_s, 2),
                    "end":        round(end   + offset_s, 2),
                    "text":       text.strip(),
                })
                segment_id += 1

    return " ".join(full_texts), all_segments


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["General"])
def health():
    return {"status": "ok", "transcription_engine": "groq/whisper-large-v3"}


# ── Recorder PWA ──────────────────────────────────────────────────────────────
@app.get("/recorder", tags=["General"], response_class=HTMLResponse)
def recorder():
    html_path = BASE_DIR / "static" / "recorder.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))



# ── Transcribe ────────────────────────────────────────────────────────────────
@app.post("/transcribe", tags=["Transcription"])
async def transcribe(
    file: UploadFile = File(..., description="Audio file (.mp3 .wav .m4a .ogg .webm .flac)"),
    interview_id: str = Query(None, description="Optional custom ID — auto-generated if omitted"),
    language: str     = Query(None, description="Optional ISO language code e.g. 'en', 'hi', 'es'"),
):
    # ── Validate extension ────────────────────────────────────────────────────
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    # ── Save original audio ───────────────────────────────────────────────────
    interview_id = interview_id or f"interview_{uuid.uuid4().hex[:8]}"
    timestamp    = datetime.utcnow().isoformat()
    audio_path   = UPLOAD_DIR / f"{interview_id}{ext}"
    output_path  = TRANSCRIPT_DIR / f"{interview_id}.json"

    content = await file.read()
    audio_path.write_bytes(content)
    original_mb = len(content) / 1024 / 1024
    print(f"\n[{interview_id}] Received: {file.filename} ({original_mb:.1f} MB)")

    try:
        # ── Step 1: Compress ──────────────────────────────────────────────────
        print(f"[{interview_id}] Step 1: Compressing...")
        compressed_path = compress_audio(audio_path)
        compressed_mb   = compressed_path.stat().st_size / 1024 / 1024

        # ── Step 2: Chunk if still too large ──────────────────────────────────
        if compressed_path.stat().st_size > GROQ_MAX_BYTES:
            print(f"[{interview_id}] Step 2: Still {compressed_mb:.1f} MB > 20 MB — splitting into chunks...")
            chunks = split_into_chunks(compressed_path, interview_id)

            # Transcribe each chunk
            print(f"[{interview_id}] Step 3: Transcribing {len(chunks)} chunks...")
            chunk_results = []
            for i, chunk in enumerate(chunks):
                print(f"  Transcribing chunk {i + 1}/{len(chunks)}...")
                response = transcribe_file(chunk["path"], language)
                chunk_results.append({
                    "start_offset_ms": chunk["start_offset_ms"],
                    "response":        response,
                })

            # Merge all chunks
            print(f"[{interview_id}] Step 4: Merging chunks...")
            full_transcript, segments = merge_chunks(chunk_results)
            detected_language = chunk_results[0]["response"].language if chunk_results else (language or "auto")

        else:
            # File is small enough — send directly
            print(f"[{interview_id}] Step 2: {compressed_mb:.1f} MB ≤ 20 MB — sending directly to Groq...")
            response = transcribe_file(compressed_path, language)

            segments = []
            if hasattr(response, "segments") and response.segments:
                segments = [
                    {
                        "segment_id": idx + 1,
                        "start":      round(seg["start"] if isinstance(seg, dict) else seg.start, 2),
                        "end":        round(seg["end"] if isinstance(seg, dict) else seg.end, 2),
                        "text":       (seg["text"] if isinstance(seg, dict) else seg.text).strip(),
                    }
                    for idx, seg in enumerate(response.segments)
                ]

            full_transcript   = response.text.strip()
            detected_language = response.language if hasattr(response, "language") else (language or "auto")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Transcription failed: {str(e)}")

    finally:
        # Clean up temp chunk files
        chunk_dir = CHUNKS_DIR / interview_id
        if chunk_dir.exists():
            shutil.rmtree(chunk_dir)

    # ── Build final JSON ──────────────────────────────────────────────────────
    duration = round(segments[-1]["end"], 2) if segments else 0

    output = {
        "interview_id":     interview_id,
        "original_file":    file.filename,
        "transcribed_at":   timestamp,
        "language":         detected_language,
        "duration_seconds": duration,
        "total_segments":   len(segments),
        "full_transcript":  full_transcript,
        "segments":         segments,
    }

    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{interview_id}] Done ✓  ({len(segments)} segments, {duration}s)\n")

    return JSONResponse(content=output)


# ── List all transcripts ──────────────────────────────────────────────────────
@app.get("/transcripts", tags=["Transcripts"])
def list_transcripts():
    files = sorted(TRANSCRIPT_DIR.glob("*.json"))
    summaries = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        summaries.append({
            "interview_id":     data["interview_id"],
            "original_file":    data.get("original_file"),
            "transcribed_at":   data["transcribed_at"],
            "language":         data["language"],
            "duration_seconds": data["duration_seconds"],
            "total_segments":   data.get("total_segments", 0),
        })
    return {"total": len(summaries), "transcripts": summaries}


# ── Get one transcript ────────────────────────────────────────────────────────
@app.get("/transcripts/{interview_id}", tags=["Transcripts"])
def get_transcript(interview_id: str):
    path = TRANSCRIPT_DIR / f"{interview_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No transcript found for ID '{interview_id}'")
    return json.loads(path.read_text(encoding="utf-8"))


# ── Delete a transcript ───────────────────────────────────────────────────────
@app.delete("/transcripts/{interview_id}", tags=["Transcripts"])
def delete_transcript(interview_id: str):
    path = TRANSCRIPT_DIR / f"{interview_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No transcript found for ID '{interview_id}'")
    path.unlink()
    return {"deleted": interview_id}


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)