import os
import sys
import json
import time
import tempfile
import shutil
import logging
import zipfile
from typing import Optional, Dict
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Add the current directory to the path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Import cricket modules
try:
    from .pose_est import extract_pose_keypoints
    from .phase import detect_and_synchronize_phases
    from .side_metrics import calculate_all_side_metrics
    from .front_metrics import calculate_all_front_metrics
    from .back_metrics import calculate_all_back_metrics
    from .top_metrics import calculate_all_top_metrics
    from .unit_conversion import convert_side_view_metrics, convert_front_view_metrics, convert_back_view_metrics, convert_top_view_metrics
    from .annotate_video import calculate_sync_timing_data
    try:
        from .annotate_video import annotate_video_browser_compatible
    except ImportError:
        from .annotate_video import annotate_video as annotate_video_browser_compatible
except ImportError:
    from pose_est import extract_pose_keypoints
    from phase import detect_and_synchronize_phases
    from side_metrics import calculate_all_side_metrics
    from front_metrics import calculate_all_front_metrics
    from back_metrics import calculate_all_back_metrics
    from top_metrics import calculate_all_top_metrics
    from unit_conversion import convert_side_view_metrics, convert_front_view_metrics, convert_back_view_metrics, convert_top_view_metrics
    from annotate_video import calculate_sync_timing_data
    try:
        from annotate_video import annotate_video_browser_compatible
    except ImportError:
        from annotate_video import annotate_video as annotate_video_browser_compatible

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Cricket Analysis API",
    description="API for cricket bowling biomechanics analysis",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Store pipeline results in memory (session_id -> results)
pipeline_results = {}

# Store pipeline progress in memory (session_id -> progress)
pipeline_progress = {}


def run_cricket_pipeline(video_paths: Dict[str, str], session_id: str, session_metadata: Optional[Dict] = None) -> Dict:
    """
    Run the complete cricket analysis pipeline.
    
    Args:
        video_paths: Dictionary with keys 'side', 'front', 'back', 'top' (optional) and video file paths as values
        session_id: Unique identifier for this analysis session
        session_metadata: Optional metadata (bowler info, measurements, etc.)
    
    Returns:
        Dictionary with paths to all output files
    """
    logger.info(f"Starting cricket analysis pipeline for session: {session_id}")
    logger.info(f"Input videos: {list(video_paths.keys())}")
    
    # Initialize progress tracking
    pipeline_progress[session_id] = {
        "status": "initializing",
        "progress": 0,
        "stage": "Starting analysis...",
        "details": "",
        "views_completed": [],
        "current_view": None
    }
    
    try:
        # Create output directory for this session
        output_dir = os.path.join("outputs", session_id)
        os.makedirs(output_dir, exist_ok=True)
        
        # Update progress
        pipeline_progress[session_id].update({
            "status": "running",
            "progress": 5,
            "stage": "Validating videos",
            "details": "Checking video files..."
        })
        
        # Filter to only present, existing files
        present_views = {}
        for view, path in video_paths.items():
            if path and os.path.exists(path):
                present_views[view] = path
        
        if not present_views:
            raise Exception("No valid video files found")
        
        logger.info(f"Processing views: {list(present_views.keys())}")
        
        # Update progress
        pipeline_progress[session_id].update({
            "progress": 10,
            "stage": "Step 1: Pose Estimation",
            "details": f"Processing {len(present_views)} views: {', '.join(present_views.keys())}"
        })
        
        keypoints_json_paths = {}
        phased_json_paths = {}
        metrics_paths = {}
        annotated_video_paths = {}
        
        # Step 1: Pose Estimation
        logger.info("Step 1: Performing Pose Estimation...")
        total_views = len(present_views)
        for idx, (view, path) in enumerate(present_views.items()):
            # Update progress for current view
            view_progress = 10 + int((idx / total_views) * 30)
            pipeline_progress[session_id].update({
                "progress": view_progress,
                "stage": f"Step 1: Pose Estimation ({idx+1}/{total_views})",
                "details": f"Extracting keypoints from {view} view...",
                "current_view": view
            })
            
            logger.info(f"  Processing {view} view...")
            keypoints_json = extract_pose_keypoints(path, view)
            # Move to output directory
            new_keypoints_path = os.path.join(output_dir, f"{view}_keypoints.json")
            shutil.move(keypoints_json, new_keypoints_path)
            keypoints_json_paths[view] = new_keypoints_path
            logger.info(f"  ✓ {view} keypoints: {new_keypoints_path}")
            
            # Mark view as completed
            pipeline_progress[session_id]["views_completed"].append(view)
        
        # Step 2: Phase Detection and Synchronization
        pipeline_progress[session_id].update({
            "progress": 45,
            "stage": "Step 2: Phase Detection",
            "details": "Detecting bowling phases (bound, BFC, FFC, release)...",
            "current_view": None
        })
        
        logger.info("Step 2: Detecting Phases and Synchronizing...")
        master_view = 'side' if 'side' in present_views else list(present_views.keys())[0]
        master_keypoints_path = keypoints_json_paths[master_view]
        all_keypoint_paths = list(keypoints_json_paths.values())
        
        phased_json_paths_list = detect_and_synchronize_phases(
            master_keypoints_path, 
            all_keypoint_paths,
            output_dir=output_dir
        )
        
        # Map phased files to views
        for path in phased_json_paths_list:
            basename = os.path.basename(path)
            for view in present_views.keys():
                if view in basename:
                    phased_json_paths[view] = path
                    logger.info(f"  ✓ {view} phased: {path}")
                    break
        
        # Step 3: Calculate Metrics for each view
        pipeline_progress[session_id].update({
            "progress": 55,
            "stage": "Step 3: Calculating Metrics",
            "details": "Computing biomechanical metrics for all views..."
        })
        
        logger.info("Step 3: Calculating Metrics...")
        
        if 'side' in phased_json_paths:
            logger.info("  Calculating side view metrics...")
            side_metrics = calculate_all_side_metrics(phased_json_paths['side'])
            if session_metadata:
                # Load phased data for unit conversion
                with open(phased_json_paths['side'], 'r') as f:
                    side_data = json.load(f)
                elbow_wrist = session_metadata.get('elbowWristDistance', '30')
                side_metrics = convert_side_view_metrics(
                    side_metrics,
                    side_data,
                    reference_length=float(elbow_wrist)
                )
            metrics_path = os.path.join(output_dir, "side_metrics.json")
            with open(metrics_path, 'w') as f:
                json.dump(side_metrics, f, indent=2)
            metrics_paths['side'] = metrics_path
            logger.info(f"  ✓ Side metrics: {metrics_path}")
        
        if 'front' in phased_json_paths:
            logger.info("  Calculating front view metrics...")
            front_metrics = calculate_all_front_metrics(phased_json_paths['front'])
            if session_metadata:
                # Load phased data for unit conversion
                with open(phased_json_paths['front'], 'r') as f:
                    front_data = json.load(f)
                hip_width = session_metadata.get('hipWidth', '32')
                front_metrics = convert_front_view_metrics(
                    front_metrics,
                    front_data,
                    reference_length=float(hip_width)
                )
            metrics_path = os.path.join(output_dir, "front_metrics.json")
            with open(metrics_path, 'w') as f:
                json.dump(front_metrics, f, indent=2)
            metrics_paths['front'] = metrics_path
            logger.info(f"  ✓ Front metrics: {metrics_path}")
        
        if 'back' in phased_json_paths:
            logger.info("  Calculating back view metrics...")
            back_metrics = calculate_all_back_metrics(phased_json_paths['back'])
            if session_metadata:
                # Load phased data for unit conversion
                with open(phased_json_paths['back'], 'r') as f:
                    back_data = json.load(f)
                hip_width = session_metadata.get('hipWidth', '32')
                back_metrics = convert_back_view_metrics(
                    back_metrics,
                    back_data,
                    reference_length=float(hip_width)
                )
            metrics_path = os.path.join(output_dir, "back_metrics.json")
            with open(metrics_path, 'w') as f:
                json.dump(back_metrics, f, indent=2)
            metrics_paths['back'] = metrics_path
            logger.info(f"  ✓ Back metrics: {metrics_path}")
        
        if 'top' in phased_json_paths:
            logger.info("  Calculating top view metrics...")
            top_metrics = calculate_all_top_metrics(phased_json_paths['top'])
            if session_metadata:
                # Load phased data for unit conversion (top view uses different params)
                with open(phased_json_paths['top'], 'r') as f:
                    top_data = json.load(f)
                top_metrics = convert_top_view_metrics(
                    top_metrics,
                    top_data
                )
            metrics_path = os.path.join(output_dir, "top_metrics.json")
            with open(metrics_path, 'w') as f:
                json.dump(top_metrics, f, indent=2)
            metrics_paths['top'] = metrics_path
            logger.info(f"  ✓ Top metrics: {metrics_path}")
        
        # Step 4: Annotate Videos with Synchronization
        pipeline_progress[session_id].update({
            "progress": 70,
            "stage": "Step 4: Annotating Videos",
            "details": "Calculating synchronized timing for multi-view alignment..."
        })
        
        logger.info("Step 4: Annotating Videos...")
        
        # Calculate synchronized timing data for multi-view videos
        # Prepare data for sync timing calculation
        sync_video_paths = [present_views[v] for v in present_views.keys()]
        sync_keypoints_paths = [phased_json_paths.get(v) or keypoints_json_paths.get(v) for v in present_views.keys()]
        sync_metrics_paths = [metrics_paths.get(v) for v in present_views.keys()]
        sync_views = list(present_views.keys())
        
        # Calculate sync timing if multiple views
        sync_timing_data = None
        if len(sync_video_paths) > 1:
            sync_timing_data = calculate_sync_timing_data(
                sync_video_paths, sync_keypoints_paths, sync_metrics_paths, sync_views
            )
            logger.info(f"Synchronized timing data calculated: {sync_timing_data}")
        
        annotation_idx = 0
        total_annotations = len([v for v in present_views.keys() if v in phased_json_paths and v in metrics_paths])
        
        for view in present_views.keys():
            if view in phased_json_paths and view in metrics_paths:
                annotation_progress = 70 + int((annotation_idx / total_annotations) * 25)
                pipeline_progress[session_id].update({
                    "progress": annotation_progress,
                    "stage": f"Step 4: Annotating Videos ({annotation_idx+1}/{total_annotations})",
                    "details": f"Annotating {view} view video with synchronization...",
                    "current_view": view
                })
                
                logger.info(f"  Annotating {view} view...")
                
                # Use phased JSON for annotation
                key_json = phased_json_paths.get(view) or keypoints_json_paths.get(view)
                
                annotated_path = annotate_video_browser_compatible(
                    video_path=present_views[view],
                    keypoints_json_path=key_json,
                    metrics_json_path=metrics_paths[view],
                    view=view,
                    all_video_paths=sync_video_paths,
                    all_keypoints_paths=sync_keypoints_paths,
                    all_metrics_paths=sync_metrics_paths,
                    all_views=sync_views,
                    sync_timing_data=sync_timing_data
                )
                # Move to output directory
                new_annotated_path = os.path.join(output_dir, f"{view}_annotated.mp4")
                shutil.move(annotated_path, new_annotated_path)
                annotated_video_paths[view] = new_annotated_path
                logger.info(f"  ✓ {view} annotated: {new_annotated_path}")
                annotation_idx += 1
        
        # Prepare result
        result = {
            "session_id": session_id,
            "status": "completed",
            "output_dir": output_dir,
            "keypoints": keypoints_json_paths,
            "phased": phased_json_paths,
            "metrics": metrics_paths,
            "annotated_videos": annotated_video_paths,
            "views_processed": list(present_views.keys())
        }
        
        # Update progress to complete
        pipeline_progress[session_id].update({
            "status": "completed",
            "progress": 100,
            "stage": "Complete",
            "details": f"Analysis completed successfully for {len(present_views)} views!",
            "current_view": None
        })
        
        logger.info(f"✓ Pipeline completed successfully for session: {session_id}")
        return result
        
    except Exception as e:
        logger.error(f"X Pipeline failed: {e}", exc_info=True)
        
        # Update progress to failed
        pipeline_progress[session_id] = {
            "status": "failed",
            "progress": 0,
            "stage": "Failed",
            "details": str(e),
            "error": str(e)
        }
        
        raise


@app.post("/analyze", 
          summary="Upload videos for analysis",
          description="Upload cricket bowling videos and get biomechanical analysis")
async def analyze_videos(
    side_video: UploadFile = File(None, description="Side view video file"),
    front_video: UploadFile = File(None, description="Front view video file"),
    back_video: UploadFile = File(None, description="Back view video file"),
    top_video: UploadFile = File(None, description="Top view video file"),
    session_id: str = Form(None, description="Session identifier"),
    bowler_name: str = Form(None, description="Bowler name"),
    elbow_wrist_distance: str = Form("30", description="Elbow to wrist distance (cm)"),
    hip_width: str = Form("32", description="Hip width (cm)")
):
    """
    Upload videos and run cricket analysis pipeline.
    
    Args:
        side_video: Side view video file (optional)
        front_video: Front view video file (optional)
        back_video: Back view video file (optional)
        top_video: Top view video file (optional)
        session_id: Optional session identifier (will be auto-generated if not provided)
        bowler_name: Optional bowler name for metadata
        elbow_wrist_distance: Elbow to wrist distance in cm (default: 30)
        hip_width: Hip width in cm (default: 32)
    
    Returns:
        JSON with session_id and status
    """
    try:
        # Generate session ID if not provided
        if not session_id:
            session_id = f"session_{int(time.time())}"
        
        logger.info(f"Received analysis request for session: {session_id}")
        
        # Create temp directory for uploaded videos
        temp_dir = os.path.join("temp", session_id)
        os.makedirs(temp_dir, exist_ok=True)
        
        # Save uploaded videos
        video_paths = {}
        uploaded_files = {
            'side': side_video,
            'front': front_video,
            'back': back_video,
            'top': top_video
        }
        
        for view, file in uploaded_files.items():
            if file:
                file_path = os.path.join(temp_dir, f"{view}.mp4")
                with open(file_path, "wb") as f:
                    content = await file.read()
                    f.write(content)
                video_paths[view] = file_path
                logger.info(f"  ✓ Saved {view} video: {file_path}")
        
        if not video_paths:
            raise HTTPException(status_code=400, detail="No video files provided")
        
        # Prepare session metadata
        session_metadata = {
            "bowler_name": bowler_name,
            "elbowWristDistance": elbow_wrist_distance,
            "hipWidth": hip_width
        }
        
        # Run pipeline
        result = run_cricket_pipeline(video_paths, session_id, session_metadata)
        
        # Store result in memory
        pipeline_results[session_id] = result
        
        # Clean up temp directory
        try:
            shutil.rmtree(temp_dir)
        except Exception as e:
            logger.warning(f"Failed to cleanup temp directory: {e}")
        
        return JSONResponse(content={
            "session_id": session_id,
            "status": "completed",
            "message": "Analysis completed successfully",
            "views_processed": result["views_processed"],
            "output_dir": result["output_dir"]
        })
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-paths")
async def analyze_video_paths(
    side_path: Optional[str] = Form(None, description="Full path to side view video file (e.g., C:/videos/side.mp4)"),
    front_path: Optional[str] = Form(None, description="Full path to front view video file (e.g., C:/videos/front.mp4)"),
    back_path: Optional[str] = Form(None, description="Full path to back view video file (e.g., C:/videos/back.mp4)"),
    top_path: Optional[str] = Form(None, description="Full path to top view video file (e.g., C:/videos/top.mp4)"),
    session_id: Optional[str] = Form(None, description="Optional session identifier"),
    bowler_name: Optional[str] = Form(None, description="Bowler name for metadata"),
    elbow_wrist_distance: Optional[str] = Form("30", description="Elbow to wrist distance in cm"),
    hip_width: Optional[str] = Form("32", description="Hip width in cm")
):
    """
    Run cricket analysis pipeline using local video file paths.
    
    Args:
        side_path: Path to side view video (optional)
        front_path: Path to front view video (optional)
        back_path: Path to back view video (optional)
        top_path: Path to top view video (optional)
        session_id: Optional session identifier (will be auto-generated if not provided)
        bowler_name: Optional bowler name for metadata
        elbow_wrist_distance: Elbow to wrist distance in cm (default: 30)
        hip_width: Hip width in cm (default: 32)
    
    Returns:
        JSON with session_id and status
    """
    try:
        # Generate session ID if not provided
        if not session_id:
            session_id = f"session_{int(time.time())}"
        
        logger.info(f"Received analysis request for session: {session_id}")
        
        # Collect video paths
        video_paths = {}
        path_inputs = {
            'side': side_path,
            'front': front_path,
            'back': back_path,
            'top': top_path
        }
        
        for view, path in path_inputs.items():
            if path and os.path.exists(path):
                video_paths[view] = path
                logger.info(f"  ✓ Found {view} video: {path}")
            elif path:
                logger.warning(f"  ! {view} video path provided but file not found: {path}")
        
        if not video_paths:
            raise HTTPException(status_code=400, detail="No valid video files found")
        
        # Prepare session metadata
        session_metadata = {
            "bowler_name": bowler_name,
            "elbowWristDistance": elbow_wrist_distance,
            "hipWidth": hip_width
        }
        
        # Run pipeline
        result = run_cricket_pipeline(video_paths, session_id, session_metadata)
        
        # Store result in memory
        pipeline_results[session_id] = result
        
        return JSONResponse(content={
            "session_id": session_id,
            "status": "completed",
            "message": "Analysis completed successfully",
            "views_processed": result["views_processed"],
            "output_dir": result["output_dir"]
        })
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/progress/{session_id}")
async def get_progress(session_id: str):
    """
    Get real-time progress for an ongoing analysis session.
    
    Args:
        session_id: Session identifier
    
    Returns:
        JSON with progress information
    """
    if session_id in pipeline_progress:
        return JSONResponse(content=pipeline_progress[session_id])
    elif session_id in pipeline_results:
        # Analysis completed, return final status
        return JSONResponse(content={
            "status": "completed",
            "progress": 100,
            "stage": "Complete",
            "details": "Analysis completed successfully"
        })
    else:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.get("/results/{session_id}")
async def get_results(session_id: str):
    """
    Get analysis results for a session.
    
    Args:
        session_id: Session identifier
    
    Returns:
        JSON with all output file paths
    """
    if session_id not in pipeline_results:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    return JSONResponse(content=pipeline_results[session_id])


@app.get("/download/{session_id}/{file_type}/{view}")
async def download_file(session_id: str, file_type: str, view: str):
    """
    Download a specific output file.
    
    Args:
        session_id: Session identifier
        file_type: Type of file ('annotated_video', 'metrics', 'phased', 'keypoints')
        view: View name ('side', 'front', 'back', 'top')
    
    Returns:
        File download
    """
    if session_id not in pipeline_results:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    result = pipeline_results[session_id]
    
    # Map file type to result key
    file_type_map = {
        'annotated_video': 'annotated_videos',
        'metrics': 'metrics',
        'phased': 'phased',
        'keypoints': 'keypoints'
    }
    
    if file_type not in file_type_map:
        raise HTTPException(status_code=400, detail=f"Invalid file type: {file_type}")
    
    result_key = file_type_map[file_type]
    
    if result_key not in result or view not in result[result_key]:
        raise HTTPException(status_code=404, detail=f"{file_type} for {view} view not found")
    
    file_path = result[result_key][view]
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found on disk")
    
    # Determine media type
    media_type = "application/json"
    if file_type == "annotated_video":
        media_type = "video/mp4"
    
    return FileResponse(
        file_path,
        media_type=media_type,
        filename=os.path.basename(file_path)
    )


@app.get("/download-all/{session_id}")
async def download_all_files(session_id: str):
    """
    Download all output files for a session as a ZIP archive.
    
    Args:
        session_id: Session identifier
    
    Returns:
        ZIP file containing all annotated videos, metrics, and phased JSON files
    """
    if session_id not in pipeline_results:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    result = pipeline_results[session_id]
    output_dir = result.get("output_dir")
    
    if not output_dir or not os.path.exists(output_dir):
        raise HTTPException(status_code=404, detail="Output directory not found")
    
    # Create a temporary ZIP file
    zip_filename = f"{session_id}_results.zip"
    zip_path = os.path.join("temp", zip_filename)
    os.makedirs("temp", exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Add all files from output directory
            for root, dirs, files in os.walk(output_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    # Add file to ZIP with relative path
                    arcname = os.path.relpath(file_path, output_dir)
                    zipf.write(file_path, arcname)
                    logger.info(f"Added to ZIP: {arcname}")
        
        logger.info(f"Created ZIP archive: {zip_path}")
        
        # Return the ZIP file
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=zip_filename,
            background=lambda: os.remove(zip_path) if os.path.exists(zip_path) else None
        )
    
    except Exception as e:
        logger.error(f"Failed to create ZIP: {e}")
        if os.path.exists(zip_path):
            os.remove(zip_path)
        raise HTTPException(status_code=500, detail=f"Failed to create ZIP archive: {str(e)}")


@app.get("/sessions")
async def list_sessions():
    """
    List all processed sessions.
    
    Returns:
        JSON with list of session IDs and their status
    """
    sessions = []
    for session_id, result in pipeline_results.items():
        sessions.append({
            "session_id": session_id,
            "status": result.get("status"),
            "views_processed": result.get("views_processed"),
            "output_dir": result.get("output_dir")
        })
    
    return JSONResponse(content={"sessions": sessions, "count": len(sessions)})


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session and its output files.
    
    Args:
        session_id: Session identifier
    
    Returns:
        Success message
    """
    if session_id not in pipeline_results:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    result = pipeline_results[session_id]
    output_dir = result.get("output_dir")
    
    # Delete output directory
    if output_dir and os.path.exists(output_dir):
        try:
            shutil.rmtree(output_dir)
            logger.info(f"Deleted output directory: {output_dir}")
        except Exception as e:
            logger.error(f"Failed to delete output directory: {e}")
    
    # Remove from memory
    del pipeline_results[session_id]
    
    return JSONResponse(content={"message": f"Session {session_id} deleted successfully"})


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "cricket_analysis_api"}


@app.get("/")
def root():
    """Root endpoint with API information."""
    return {
        "service": "Cricket Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "POST /analyze - Upload videos for analysis",
            "analyze_paths": "POST /analyze-paths - Analyze using local file paths",
            "progress": "GET /progress/{session_id} - Get real-time analysis progress",
            "results": "GET /results/{session_id} - Get analysis results",
            "download": "GET /download/{session_id}/{file_type}/{view} - Download specific output file",
            "download_all": "GET /download-all/{session_id} - Download all files as ZIP",
            "sessions": "GET /sessions - List all sessions",
            "delete": "DELETE /session/{session_id} - Delete a session",
            "health": "GET /health - Health check"
        }
    }


# CLI support
def main():
    """
    CLI entry point for cricket analysis pipeline.
    Usage: python main.py <side_video> <front_video> <back_video> [top_video]
    """
    if len(sys.argv) < 3:
        print("Usage: python main.py <side_video> <front_video> <back_video> [top_video]")
        sys.exit(1)
    
    video_paths = {}
    views = ['side', 'front', 'back', 'top']
    
    for i, view in enumerate(views):
        if i + 1 < len(sys.argv):
            path = sys.argv[i + 1]
            if os.path.exists(path):
                video_paths[view] = path
    
    if len(video_paths) < 2:
        print("Error: At least 2 video files must be provided and exist")
        sys.exit(1)
    
    session_id = f"cli_session_{int(time.time())}"
    
    print(f"\n{'='*60}")
    print("Cricket Analysis Pipeline - CLI Mode")
    print(f"Session ID: {session_id}")
    print(f"{'='*60}\n")
    
    result = run_cricket_pipeline(video_paths, session_id)
    
    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"Output directory: {result['output_dir']}")
    print(f"Views processed: {', '.join(result['views_processed'])}")
    print(f"{'='*60}\n")
    
    print("Output files:")
    for view in result['views_processed']:
        print(f"\n{view.upper()} VIEW:")
        if view in result.get('annotated_videos', {}):
            print(f"  Annotated video: {result['annotated_videos'][view]}")
        if view in result.get('metrics', {}):
            print(f"  Metrics: {result['metrics'][view]}")
        if view in result.get('phased', {}):
            print(f"  Phased JSON: {result['phased'][view]}")


if __name__ == "__main__":
    import uvicorn
    
    # Check if CLI mode (video paths provided)
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        main()
    else:
        # Run API server
        print("Starting Cricket Analysis API server...")
        print("API Documentation: http://localhost:8000/docs")
        uvicorn.run(app, host="0.0.0.0", port=8000)
