# Cricket Bowling Biomechanics Analysis API

A comprehensive FastAPI-based system for analyzing cricket bowling biomechanics from multi-view video footage using computer vision and pose estimation.

## Features

- **Multi-View Pose Estimation**: Extracts 2D keypoints from side, front, back, and top camera views using MediaPipe Pose
- **Automated Phase Detection**: Identifies bowling phases (Run-up, Bound, BFC, FFC, Release, Follow-through)
- **Biomechanical Metrics**: Calculates view-specific metrics for bowling technique analysis
- **Unit Conversion**: Converts pixel-based measurements to real-world units (cm, km/hr)
- **Video Annotation**: Generates synchronized annotated videos with overlays showing phases, metrics, and skeleton tracking
- **REST API**: FastAPI endpoints for video upload, analysis, and result retrieval
- **Interactive Dashboard**: Streamlit web interface for easy video upload and result visualization

## Project Structure

```
cricket-code-api/
├── cricket_/               # Main package
│   ├── main.py            # FastAPI application entry point
│   ├── pose_est.py        # Pose estimation using MediaPipe
│   ├── phase.py           # Phase detection and synchronization
│   ├── side_metrics.py    # Side view metrics calculation
│   ├── front_metrics.py   # Front view metrics calculation
│   ├── back_metrics.py    # Back view metrics calculation
│   ├── top_metrics.py     # Top view metrics calculation
│   ├── unit_conversion.py # Pixel to real-world unit conversion
│   ├── annotate_video.py  # Video annotation with overlays
│   ├── video_encoder.py   # Browser-compatible video encoding
│   └── ...
├── dashboard.py           # Streamlit dashboard
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- FFmpeg (for video encoding)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/cricket-code-api.git
cd cricket-code-api
```

2. Create and activate a virtual environment:
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install FFmpeg:
- **Windows**: Download from [ffmpeg.org](https://ffmpeg.org/download.html)
- **Ubuntu/Debian**: `sudo apt install ffmpeg`
- **Mac**: `brew install ffmpeg`

## Usage

### Running the API Server

```bash
python cricket_/main.py
```

The API will be available at `http://localhost:8000`

API Documentation (Swagger UI): `http://localhost:8000/docs`

### Running the Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

### API Endpoints

#### Upload and Analyze Videos
```bash
POST /analyze
```
Upload videos (side, front, back, top) for analysis with file upload.

#### Analyze Using Local Paths
```bash
POST /analyze-paths
```
Analyze videos using local file paths.

#### Get Results
```bash
GET /results/{session_id}
```
Retrieve analysis results for a session.

#### Download Files
```bash
GET /download/{session_id}/{file_type}/{view}
```
Download specific output files (annotated videos, metrics, phased JSONs).

#### Download All Files as ZIP
```bash
GET /download-all/{session_id}
```
Download all session files as a single ZIP archive.

#### List All Sessions
```bash
GET /sessions
```
List all processed sessions.

#### Health Check
```bash
GET /health
```
Check API health status.

## Configuration

### Pose Estimation Settings

Edit `cricket_/pose_est.py`:

```python
POSE_MODEL_COMPLEXITY = 2  # 0 (fastest) to 2 (most accurate)
POSE_FRAME_STRIDE = 1      # Process every Nth frame (1 = all frames)
```

### Reference Measurements

When using the API, provide:
- `elbow_wrist_distance`: Distance from elbow to wrist in cm (default: 30)
- `hip_width`: Hip width in cm (default: 32)

These are used for unit conversion from pixels to real-world measurements.

## Output Files

For each analysis session, the system generates:

- **Annotated Videos**: Videos with skeleton overlays, phase badges, and metric cards
  - `side_annotated.mp4`
  - `front_annotated.mp4`
  - `back_annotated.mp4`
  - `top_annotated.mp4` (if provided)

- **Metrics JSONs**: Calculated biomechanical metrics for each view
  - `side_metrics.json`
  - `front_metrics.json`
  - `back_metrics.json`
  - `top_metrics.json` (if provided)

- **Phased JSONs**: Frame-by-frame keypoints with phase labels
  - `side_phased.json`
  - `front_phased.json`
  - `back_phased.json`
  - `top_phased.json` (if provided)

- **Keypoints JSONs**: Raw 2D keypoint data
  - `side_keypoints.json`
  - `front_keypoints.json`
  - `back_keypoints.json`
  - `top_keypoints.json` (if provided)

## Technologies Used

- **FastAPI**: Modern web framework for building APIs
- **MediaPipe**: Google's ML solution for pose estimation
- **OpenCV**: Computer vision library for video processing
- **NumPy**: Numerical computing
- **Streamlit**: Web dashboard framework
- **FFmpeg**: Video encoding for browser compatibility


