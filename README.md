# Best Impression Audio Scoring Server

Real audio comparison API using MFCC extraction and Dynamic Time Warping for the Best Impression mobile game.

[![Deploy on Railway](https://railway.app/button.svg)](https://railway.app/template/new?template=https://github.com/hartmanncollabs/best-impression-audio-server)

## Endpoints

### `POST /api/compare-audio`
Compare two audio files using base64 encoding.

**Request Body:**
```json
{
  "reference_audio": "<base64 encoded audio>",
  "user_audio": "<base64 encoded audio>",
  "reference_format": "wav",
  "user_format": "wav"
}
```

**Response:**
```json
{
  "success": true,
  "analysis": {
    "overallScore": 87.5,
    "confidence": 0.92,
    "breakdown": {
      "pitch": { "score": 91 },
      "timing": { "score": 85 },
      "timbre": { "score": 88 }
    }
  }
}
```

### `POST /api/compare-audio-files`
Alternative endpoint accepting multipart file uploads.

**Form Data:**
- `reference`: Reference audio file
- `recording`: User recording file

### `GET /health`
Health check endpoint.

## How It Works

1. **MFCC Extraction** - Extracts Mel-frequency cepstral coefficients for timbre analysis
2. **Chroma Features** - Captures pitch/harmony characteristics
3. **Onset Detection** - Analyzes rhythm and timing
4. **Dynamic Time Warping** - Compares feature sequences allowing for tempo variations

## Deployment

Configured for Railway.app with nixpacks (includes ffmpeg for audio processing).

```bash
railway up
```

## Local Development

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Tech Stack
- FastAPI
- librosa (audio analysis)
- fastdtw (Dynamic Time Warping)
- numpy, scipy
