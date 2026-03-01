"""
Best Impression Audio Scoring Server
Real audio comparison using MFCC extraction and Dynamic Time Warping
"""
import base64
import io
import tempfile
import os
from typing import Optional

import numpy as np
import librosa
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Best Impression Audio Scorer", version="1.0.0")

# Enable CORS for mobile app access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AudioCompareRequest(BaseModel):
    reference_audio: str  # base64 encoded
    user_audio: str  # base64 encoded
    reference_format: Optional[str] = "wav"
    user_format: Optional[str] = "wav"


class ScoreBreakdown(BaseModel):
    score: float


class Analysis(BaseModel):
    overallScore: float
    confidence: float
    breakdown: dict


class AudioCompareResponse(BaseModel):
    success: bool
    analysis: Optional[Analysis] = None
    error: Optional[str] = None


def decode_audio(audio_b64: str, format: str = "wav") -> tuple[np.ndarray, int]:
    """Decode base64 audio and load with librosa"""
    audio_bytes = base64.b64decode(audio_b64)
    
    with tempfile.NamedTemporaryFile(suffix=f".{format}", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    
    try:
        y, sr = librosa.load(tmp_path, sr=22050, mono=True)
        return y, sr
    finally:
        os.unlink(tmp_path)


def extract_features(y: np.ndarray, sr: int) -> dict:
    """Extract audio features for comparison"""
    # MFCC - captures timbre/tone characteristics
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Chroma - captures pitch/harmony
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    
    # Onset envelope - captures rhythm/timing
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    
    # Spectral centroid - brightness/tone quality
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    
    # Tempo and beats for rhythm analysis
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    
    return {
        "mfccs": mfccs,
        "chroma": chroma,
        "onset_env": onset_env,
        "spectral_centroid": spectral_centroid,
        "tempo": float(tempo) if isinstance(tempo, np.ndarray) else tempo,
        "beats": beats
    }


def compare_with_dtw(seq1: np.ndarray, seq2: np.ndarray) -> float:
    """Compare two sequences using DTW, return similarity score 0-100"""
    # Transpose to have time as first dimension
    if seq1.ndim > 1:
        seq1 = seq1.T
    if seq2.ndim > 1:
        seq2 = seq2.T
    
    # Handle 1D arrays
    if seq1.ndim == 1:
        seq1 = seq1.reshape(-1, 1)
    if seq2.ndim == 1:
        seq2 = seq2.reshape(-1, 1)
    
    # Compute DTW distance
    distance, _ = fastdtw(seq1, seq2, dist=euclidean)
    
    # Normalize by path length and convert to similarity
    max_len = max(len(seq1), len(seq2))
    normalized_distance = distance / max_len
    
    # Convert to 0-100 score (lower distance = higher score)
    # Using exponential decay for more meaningful scores
    similarity = 100 * np.exp(-normalized_distance / 50)
    
    return min(100, max(0, similarity))


def calculate_pitch_score(ref_features: dict, user_features: dict) -> float:
    """Compare pitch using chroma features"""
    return compare_with_dtw(ref_features["chroma"], user_features["chroma"])


def calculate_timing_score(ref_features: dict, user_features: dict) -> float:
    """Compare rhythm using onset envelope and tempo"""
    # Onset envelope comparison
    onset_score = compare_with_dtw(
        ref_features["onset_env"], 
        user_features["onset_env"]
    )
    
    # Tempo similarity (penalize large differences)
    ref_tempo = ref_features["tempo"]
    user_tempo = user_features["tempo"]
    tempo_diff = abs(ref_tempo - user_tempo)
    tempo_score = 100 * np.exp(-tempo_diff / 30)
    
    # Weight onset more heavily than raw tempo
    return 0.7 * onset_score + 0.3 * tempo_score


def calculate_timbre_score(ref_features: dict, user_features: dict) -> float:
    """Compare timbre/tone using MFCCs"""
    return compare_with_dtw(ref_features["mfccs"], user_features["mfccs"])


def calculate_confidence(ref_y: np.ndarray, user_y: np.ndarray) -> float:
    """Calculate confidence based on audio quality indicators"""
    # Check signal energy (very quiet = low confidence)
    ref_energy = np.sqrt(np.mean(ref_y**2))
    user_energy = np.sqrt(np.mean(user_y**2))
    
    # Check duration similarity
    duration_ratio = min(len(ref_y), len(user_y)) / max(len(ref_y), len(user_y))
    
    # Energy-based confidence (too quiet = unreliable)
    energy_confidence = min(1.0, (ref_energy + user_energy) / 0.02)
    
    # Combined confidence
    confidence = 0.6 * duration_ratio + 0.4 * energy_confidence
    
    return round(min(1.0, max(0.1, confidence)), 2)


@app.get("/")
async def root():
    return {
        "service": "Best Impression Audio Scorer",
        "version": "1.0.0",
        "endpoints": {
            "compare": "POST /api/compare-audio"
        }
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/compare-audio", response_model=AudioCompareResponse)
async def compare_audio(request: AudioCompareRequest):
    """
    Compare two audio files and return similarity scores.
    
    Accepts base64-encoded audio files for reference and user recording.
    Returns pitch, timing, and timbre scores along with overall score.
    """
    try:
        # Decode audio files
        ref_y, ref_sr = decode_audio(request.reference_audio, request.reference_format)
        user_y, user_sr = decode_audio(request.user_audio, request.user_format)
        
        # Extract features
        ref_features = extract_features(ref_y, ref_sr)
        user_features = extract_features(user_y, user_sr)
        
        # Calculate individual scores
        pitch_score = calculate_pitch_score(ref_features, user_features)
        timing_score = calculate_timing_score(ref_features, user_features)
        timbre_score = calculate_timbre_score(ref_features, user_features)
        
        # Overall score (weighted average)
        overall_score = (
            0.35 * pitch_score + 
            0.35 * timing_score + 
            0.30 * timbre_score
        )
        
        # Calculate confidence
        confidence = calculate_confidence(ref_y, user_y)
        
        return AudioCompareResponse(
            success=True,
            analysis=Analysis(
                overallScore=round(overall_score, 1),
                confidence=confidence,
                breakdown={
                    "pitch": {"score": round(pitch_score, 0)},
                    "timing": {"score": round(timing_score, 0)},
                    "timbre": {"score": round(timbre_score, 0)}
                }
            )
        )
        
    except Exception as e:
        return AudioCompareResponse(
            success=False,
            error=str(e)
        )


@app.post("/api/compare-audio-files", response_model=AudioCompareResponse)
async def compare_audio_files(
    reference: UploadFile = File(...),
    recording: UploadFile = File(...)
):
    """
    Alternative endpoint accepting file uploads instead of base64.
    """
    try:
        # Read uploaded files
        ref_bytes = await reference.read()
        user_bytes = await recording.read()
        
        # Convert to base64 and use main comparison logic
        ref_b64 = base64.b64encode(ref_bytes).decode()
        user_b64 = base64.b64encode(user_bytes).decode()
        
        # Get format from filename
        ref_format = reference.filename.split(".")[-1] if reference.filename else "wav"
        user_format = recording.filename.split(".")[-1] if recording.filename else "wav"
        
        request = AudioCompareRequest(
            reference_audio=ref_b64,
            user_audio=user_b64,
            reference_format=ref_format,
            user_format=user_format
        )
        
        return await compare_audio(request)
        
    except Exception as e:
        return AudioCompareResponse(
            success=False,
            error=str(e)
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
