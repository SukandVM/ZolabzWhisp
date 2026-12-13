import os
import sys

# REPLACE with the actual path to your FFmpeg 6.1.1 'bin' folder
ffmpeg_bin_path = r"D:\lifewhork\InternNov2025\ffmpeg-6.1-full_build-shared\ffmpeg-6.1-full_build-shared\bin"

if sys.platform == "win32":
    if os.path.exists(ffmpeg_bin_path):
        # This is the critical fix for Windows DLL loading
        os.add_dll_directory(ffmpeg_bin_path) 
        os.environ["PATH"] = ffmpeg_bin_path + os.pathsep + os.environ["PATH"]
        print(f"✓ FFmpeg libraries loaded from {ffmpeg_bin_path}")
    else:
        print(f"✗ Warning: FFmpeg bin folder not found at {ffmpeg_bin_path}")

import torch
import torchaudio
import asyncio
import io
import itertools
import warnings
from typing import List, Tuple, Dict, Optional
from contextlib import asynccontextmanager
import cv2
import numpy as np
from faster_whisper import WhisperModel
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import soundfile as sf
import torch
import torchaudio
from pyannote.audio import Pipeline
from pydub import AudioSegment
import tempfile

import wave
from datetime import datetime

# Suppress torchcodec warning (we use soundfile instead)
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote.audio")

# Initialize models globally
cascade_classifier = cv2.CascadeClassifier()
whisper_model = None
diarization_pipeline = None

# Store recording sessions
recording_sessions = {}

class Faces(BaseModel):
    """Pydantic model for face detection results"""
    faces: List[Tuple[int, int, int, int]]

class Transcription(BaseModel):
    """Pydantic model for speech transcription results"""
    text: str
    language: str
    speaker: Optional[str] = "Recording..."
    timestamp: Optional[float] = None

class RecordingSession:
    """Manages audio recording for a session"""
    
    def __init__(self, session_id: str, sample_rate=16000):
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.audio_chunks = []
        self.start_time = datetime.now()
        self.is_recording = True
        self.total_duration = 0
        
    def add_audio(self, audio_data):
        """Add audio chunk"""
        self.audio_chunks.append(audio_data)
        duration = len(audio_data) / self.sample_rate
        self.total_duration += duration
        
    def get_full_audio(self):
        """Get complete recorded audio"""
        if not self.audio_chunks:
            return None
        return np.concatenate(self.audio_chunks)
    
    def stop_recording(self):
        """Stop recording"""
        self.is_recording = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern FastAPI lifespan event handler"""
    global whisper_model, diarization_pipeline
    
    print("=" * 60)
    print("Loading models...")
    print("=" * 60)
    
    # Load face detection classifier
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    success = cascade_classifier.load(cascade_path)
    if not success:
        raise RuntimeError(f"Failed to load cascade classifier")
    print("✓ Face detection model loaded")
    
    # Clear expired tokens
    
    # Load Whisper model
    print("\nLoading Faster-Whisper model...")
    MODEL_SIZE = "small"
    try:
        whisper_model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            num_workers=1,
        )
        print(f"✓ Faster-Whisper '{MODEL_SIZE}' model loaded")
    except Exception as e:
        print(f"⚠ Whisper failed: {e}")
        whisper_model = None
    
    # Load Diarization Pipeline
    print("\nLoading Speaker Diarization model...")
    try:
        HF_TOKEN = os.getenv("HF_TOKEN")
        
        if HF_TOKEN:
            diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=HF_TOKEN
            )
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            diarization_pipeline = diarization_pipeline.to(device)
            
            print(f"✓ Speaker diarization loaded on {device}")
        else:
            print("⚠ HF_TOKEN not set. Diarization unavailable.")
            diarization_pipeline = None
    except Exception as e:
        print(f"⚠ Diarization failed: {e}")
        diarization_pipeline = None
    
    print("=" * 60)
    print("Server ready! 🚀")
    print("=" * 60 + "\n")
    
    yield
    
    print("\nShutting down...")

app = FastAPI(lifespan=lifespan)

# Serve static files from current directory
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
async def root():
    return FileResponse("index.html")

@app.get("/script.js")
async def serve_script():
    """Serve the JavaScript file"""
    return FileResponse("script.js", media_type="application/javascript")

@app.get("/favicon.ico")
async def serve_favicon():
    """Return 204 for favicon to avoid 404 errors"""
    from fastapi.responses import Response
    return Response(status_code=204)

# ==================== SESSION-BASED DIARIZATION ====================

async def process_session_diarization(session: RecordingSession):
    """Process recorded audio with diarization and transcription"""
    
    if not whisper_model or not diarization_pipeline:
        return {"error": "Models not available"}
    
    print(f"\n🎙️ Processing session: {session.session_id}")
    print(f"   Duration: {session.total_duration:.2f} seconds")
    print(f"   Audio chunks: {len(session.audio_chunks)}")
    
    # Get full audio
    full_audio = session.get_full_audio()
    
    if full_audio is None:
        return {"error": "No audio recorded"}
    
    print(f"   Total samples: {len(full_audio)}")
    print(f"   Audio stats: min={full_audio.min():.4f}, max={full_audio.max():.4f}, mean={full_audio.mean():.4f}, std={full_audio.std():.4f}")
    
    # Check if audio is silent or corrupted
    max_amplitude = np.abs(full_audio).max()
    if max_amplitude < 0.001:
        return {"error": "Audio appears to be silent or corrupted. Please check your microphone."}
    
    # Normalize if clipping detected
    if max_amplitude > 1.0:
        print(f"   ⚠ Audio clipping detected ({max_amplitude:.2f}), normalizing...")
        full_audio = full_audio / max_amplitude
    
    # Minimum 2 seconds of audio required
    min_samples = session.sample_rate * 2
    if len(full_audio) < min_samples:
        return {
            "error": f"Insufficient audio. Recorded: {len(full_audio)/session.sample_rate:.1f}s, Required: 2.0s minimum. Please record longer."
        }
    
    # Save to temporary file using soundfile for better compatibility
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_path = tmp_file.name
    
    try:
        # Use soundfile for better quality
        sf.write(tmp_path, full_audio, session.sample_rate, subtype='PCM_16')
        print(f"   ✓ Saved to: {tmp_path}")
        
        # Verify the saved file
        test_audio, test_sr = sf.read(tmp_path)
        print(f"   ✓ Verified: {len(test_audio)} samples at {test_sr}Hz")
        
    except Exception as e:
        print(f"   ✗ Error saving audio: {e}")
        return {"error": f"Failed to save audio: {e}"}
    
    try:
        # Step 1: Transcribe with timestamps
        print("📝 Transcribing...")
        segments_list = []
        segments, info = whisper_model.transcribe(
            tmp_path,
            beam_size=5,
            language=None,  # Auto-detect
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            word_timestamps=True,
            condition_on_previous_text=False,
            temperature=0.0,
            compression_ratio_threshold=2.4,  # Detect garbled output
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        
        for segment in segments:
            text = segment.text.strip()
            # Filter out garbled text (Georgian characters, etc.)
            if len(text) > 2 and not all(ord(c) > 4000 for c in text):
                segments_list.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": text
                })
        
        print(f"   Found {len(segments_list)} segments")
        print(f"   Detected language: {info.language if info else 'unknown'}")
        
        # Check if transcription is empty
        if len(segments_list) == 0:
            return {
                "error": "No speech detected. Please ensure your microphone is working and speak clearly."
            }
        
        # Step 2: Run diarization
        print("🎙️ Running speaker diarization...")
        diarization = diarization_pipeline(tmp_path)
        
        # Extract speaker segments - FIXED: Use speaker_diarization attribute
        diarization_segments = []
        annotation = diarization.speaker_diarization
        
        for segment, track, speaker in annotation.itertracks(yield_label=True):
            diarization_segments.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "speaker": speaker
            })
        
        num_speakers = len(set(seg["speaker"] for seg in diarization_segments))
        print(f"   Identified {num_speakers} speakers")
        print(f"   Diarization segments: {len(diarization_segments)}")
        
        # Step 3: Match transcription to speakers
        print("🔗 Matching transcription to speakers...")
        matched_segments = []
        
        for trans_seg in segments_list:
            trans_mid = (trans_seg["start"] + trans_seg["end"]) / 2
            
            # Find speaker at this time
            speaker = "Unknown"
            for dia_seg in diarization_segments:
                if dia_seg["start"] <= trans_mid <= dia_seg["end"]:
                    speaker = dia_seg["speaker"]
                    break
            
            matched_segments.append({
                "text": trans_seg["text"],
                "start": trans_seg["start"],
                "end": trans_seg["end"],
                "speaker": speaker
            })
        
        # Step 4: Build formatted output
        full_text_lines = []
        current_speaker = None
        current_line = []
        
        for seg in matched_segments:
            if seg["speaker"] != current_speaker:
                if current_line:
                    full_text_lines.append(" ".join(current_line))
                full_text_lines.append(f"\n[{seg['speaker']}]:")
                current_speaker = seg["speaker"]
                current_line = [seg["text"]]
            else:
                current_line.append(seg["text"])
        
        if current_line:
            full_text_lines.append(" ".join(current_line))
        
        full_text = " ".join(full_text_lines)
        
        # Clean up
        os.unlink(tmp_path)
        
        print("✓ Processing complete!")
        
        return {
            "success": True,
            "segments": matched_segments,
            "full_text": full_text.strip(),
            "num_speakers": num_speakers,
            "language": info.language if info else "unknown",
            "duration": session.total_duration
        }
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        try:
            os.unlink(tmp_path)
        except:
            pass
        return {"error": str(e)}

# ==================== FACE DETECTION ====================

async def receive_video(websocket: WebSocket, queue: asyncio.Queue):
    bytes_data = await websocket.receive_bytes()
    try:
        queue.put_nowait(bytes_data)
    except asyncio.QueueFull:
        try:
            queue.get_nowait()
            queue.put_nowait(bytes_data)
        except:
            pass

async def detect_faces(websocket: WebSocket, queue: asyncio.Queue):
    while True:
        try:
            bytes_data = await queue.get()
            data = np.frombuffer(bytes_data, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            
            if img is None:
                continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = cascade_classifier.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            faces_output = Faces(faces=faces.tolist() if len(faces) > 0 else [])
            await websocket.send_json(faces_output.model_dump())
            
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Error in detect_faces: {e}")
            break

@app.websocket("/face-detection")
async def face_detection(websocket: WebSocket):
    await websocket.accept()
    print("✓ Face detection connected")
    
    queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    detect_task = asyncio.create_task(detect_faces(websocket, queue))
    
    try:
        while True:
            await receive_video(websocket, queue)
    except WebSocketDisconnect:
        print("✗ Face detection disconnected")
        detect_task.cancel()
    finally:
        try:
            await websocket.close()
        except:
            pass

# ==================== SPEECH RECORDING WITH SESSION ====================

@app.websocket("/speech-recording")
async def speech_recording(websocket: WebSocket):
    """Record audio, then process with diarization when stopped"""
    await websocket.accept()
    connection_id = str(id(websocket))
    
    # Create recording session
    session = RecordingSession(connection_id, sample_rate=16000)
    recording_sessions[connection_id] = session
    
    print(f"✓ Recording session started (ID: {connection_id})")
    
    if not whisper_model:
        await websocket.send_json({"error": "Whisper model not available"})
        await websocket.close()
        return
    
    try:
        while True:
            message = await websocket.receive()
            
            # Check if it's a text command
            if "text" in message:
                command = message["text"]
                
                if command == "STOP_RECORDING":
                    print(f"⏹️ Stopping recording session: {connection_id}")
                    session.stop_recording()
                    
                    # Send processing status
                    await websocket.send_json({
                        "type": "processing",
                        "message": "Processing audio with diarization..."
                    })
                    
                    # Process the recorded audio
                    result = await process_session_diarization(session)
                    
                    # Send results
                    await websocket.send_json({
                        "type": "result",
                        **result
                    })
                    
                    # Clean up
                    del recording_sessions[connection_id]
                    break
                    
            # Handle audio bytes
            elif "bytes" in message:
                audio_bytes = message["bytes"]
                
                print(f"📥 Received audio chunk: {len(audio_bytes)} bytes")
                
                try:
                    # Decode WebM audio using pydub
                    audio_segment = AudioSegment.from_file(
                        io.BytesIO(audio_bytes), 
                        format="webm"
                    )
                    
                    print(f"   Decoded WebM: {len(audio_segment)}ms, {audio_segment.frame_rate}Hz, {audio_segment.channels} channels, {audio_segment.sample_width} bytes/sample")
                    
                    # Convert to mono if stereo
                    if audio_segment.channels > 1:
                        audio_segment = audio_segment.set_channels(1)
                        print(f"   Converted to mono")
                    
                    # Resample to 16kHz if needed
                    if audio_segment.frame_rate != 16000:
                        audio_segment = audio_segment.set_frame_rate(16000)
                        print(f"   Resampled to 16kHz")
                    
                    # Convert to numpy array with proper normalization
                    samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
                    
                    # FIXED: Proper normalization based on bit depth
                    if audio_segment.sample_width == 2:  # 16-bit
                        samples = samples / 32768.0
                    elif audio_segment.sample_width == 1:  # 8-bit
                        samples = samples / 128.0
                    elif audio_segment.sample_width == 4:  # 32-bit
                        samples = samples / 2147483648.0
                    else:
                        samples = samples / (2 ** (audio_segment.sample_width * 8 - 1))
                    
                    # Ensure valid range
                    samples = np.clip(samples, -1.0, 1.0)
                    
                    print(f"   Converted to numpy: {len(samples)} samples = {len(samples)/16000:.2f}s")
                    print(f"   Audio range: [{samples.min():.4f}, {samples.max():.4f}], RMS: {np.sqrt(np.mean(samples**2)):.4f}")
                    
                    # Check if audio is silent
                    if np.abs(samples).max() < 0.001:
                        print(f"   ⚠ Warning: Audio appears silent!")
                    
                    # Add to session
                    session.add_audio(samples)
                    
                    print(f"   ✓ Added to session. Total duration: {session.total_duration:.2f}s")
                    
                    # Send status update
                    await websocket.send_json({
                        "type": "recording",
                        "duration": session.total_duration,
                        "message": f"Recording... {session.total_duration:.1f}s"
                    })
                    
                except Exception as e:
                    print(f"✗ Audio processing error: {e}")
                    import traceback
                    traceback.print_exc()
    
    except WebSocketDisconnect:
        print(f"✗ Recording session disconnected: {connection_id}")
        if connection_id in recording_sessions:
            del recording_sessions[connection_id]
    finally:
        try:
            await websocket.close()
        except:
            pass

@app.get("/status")
async def status():
    """Get server status"""
    return {
        "whisper_available": whisper_model is not None,
        "diarization_available": diarization_pipeline is not None,
        "active_sessions": len(recording_sessions)
    }

if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("AI Interview Assistant - Session Recording Mode")
    print("Record First → Then Process with Diarization")
    print("=" * 60)
    print("Server at: http://localhost:8000")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)