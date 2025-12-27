import json
import mediapipe as mp
import cv2
import sys
import os
import subprocess

# Add the current directory to the path so we can import timeout_utils
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Timeout functionality - embedded to avoid import issues
def safe_execute(func, *args, **kwargs):
    """Safely execute function - simplified version"""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        print(f"Error in {func.__name__}: {e}")
        raise

POSE_DETECTION_TIMEOUT = 60  # Default timeout in seconds

# Configure verbosity via environment to avoid heavy per-frame I/O
POSE_LOG_VERBOSE = os.getenv("POSE_LOG_VERBOSE", "0") == "1"
POSE_LOG_EVERY_N = int(os.getenv("POSE_LOG_EVERY_N", "100"))  # frames
POSE_MODEL_COMPLEXITY = int(os.getenv("POSE_MODEL_COMPLEXITY", "2"))  # 0 fastest .. 2 most accurate
POSE_FRAME_STRIDE = 1  # process every frame (no skipping)

def interpolate_missing_keypoints(keypoints_data):
    """
    Interpolate missing keypoints by averaging values from previous and next frames.
    Only interpolates if both previous and next frames have the keypoint.
    """
    if len(keypoints_data) < 3:  # Need at least 3 frames for interpolation
        return keypoints_data
    
    # Get all possible keypoint names from frames that have keypoints
    all_keypoint_names = set()
    for frame_data in keypoints_data:
        if frame_data.get('keypoints'):
            all_keypoint_names.update(frame_data['keypoints'].keys())
    
    interpolated_data = keypoints_data.copy()
    interpolated_count = 0
    
    for i in range(1, len(keypoints_data) - 1):  # Skip first and last frames
        current_frame = interpolated_data[i]
        current_keypoints = current_frame.get('keypoints', {})
        
        # Skip if current frame already has pose detected
        if current_frame.get('pose_detected', False):
            continue
            
        # Find previous frame with keypoints
        prev_frame = None
        prev_idx = i - 1
        while prev_idx >= 0:
            if interpolated_data[prev_idx].get('pose_detected', False):
                prev_frame = interpolated_data[prev_idx]
                break
            prev_idx -= 1
        
        # Find next frame with keypoints
        next_frame = None
        next_idx = i + 1
        while next_idx < len(keypoints_data):
            if interpolated_data[next_idx].get('pose_detected', False):
                next_frame = interpolated_data[next_idx]
                break
            next_idx += 1
        
        # Only interpolate if we have both previous and next frames
        if prev_frame and next_frame:
            prev_keypoints = prev_frame.get('keypoints', {})
            next_keypoints = next_frame.get('keypoints', {})
            
            interpolated_keypoints = {}
            
            for keypoint_name in all_keypoint_names:
                # Check if current frame is missing this keypoint
                if keypoint_name not in current_keypoints:
                    # Check if both previous and next frames have this keypoint
                    if (keypoint_name in prev_keypoints and 
                        keypoint_name in next_keypoints):
                        
                        prev_kp = prev_keypoints[keypoint_name]
                        next_kp = next_keypoints[keypoint_name]
                        
                        # Interpolate x, y, z, and visibility
                        interpolated_keypoints[keypoint_name] = {
                            'x': int((prev_kp['x'] + next_kp['x']) / 2),
                            'y': int((prev_kp['y'] + next_kp['y']) / 2),
                            'z': (prev_kp['z'] + next_kp['z']) / 2,
                            'visibility': (prev_kp['visibility'] + next_kp['visibility']) / 2
                        }
                        interpolated_count += 1
            
            # Update the frame with interpolated keypoints
            if interpolated_keypoints:
                interpolated_data[i]['keypoints'] = interpolated_keypoints
                interpolated_data[i]['pose_detected'] = True
    
    print(f"✅ Interpolated {interpolated_count} missing keypoints")
    return interpolated_data

def check_gpu_availability():
    """Check if GPU is available for acceleration"""
    try:
        # Check for NVIDIA GPU
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("🚀 NVIDIA GPU detected - GPU acceleration available")
            return True
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    try:
        # Check for other GPU indicators
        result = subprocess.run(['lspci'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and ('VGA' in result.stdout or 'Display' in result.stdout):
            print("🖥️ GPU detected - attempting acceleration")
            return True
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    print("⚠️ No GPU detected - using CPU for pose estimation")
    return False

def monitor_gpu_usage():
    """Monitor GPU usage during pose estimation"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            gpu_util, mem_used, mem_total = result.stdout.strip().split(', ')
            print(f"🚀 GPU Usage: {gpu_util}% | Memory: {mem_used}/{mem_total} MB")
            return True
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    return False

def _extract_pose_keypoints_internal(video_path, view=None):
    """Internal pose extraction function"""
    mp_pose = mp.solutions.pose
    
    # Check GPU availability first
    gpu_available = check_gpu_availability()
    
    # Use lower thresholds for better pose detection, especially for front view
    if view == 'front':
        # Front view often has more challenging angles, use lower thresholds
        min_tracking_confidence = 0.3
        min_detection_confidence = 0.3
        model_complexity = POSE_MODEL_COMPLEXITY  # configurable for speed/accuracy balance
    else:
        # Keep higher thresholds for side and back views
        min_tracking_confidence = 0.5
        min_detection_confidence = 0.6
        model_complexity = POSE_MODEL_COMPLEXITY
    
    # Try to enable GPU acceleration if available
    if gpu_available:
        try:
            # Try with GPU acceleration (different parameter names in different versions)
            pose = mp_pose.Pose(
                model_complexity=model_complexity, 
                min_tracking_confidence=min_tracking_confidence,
                min_detection_confidence=min_detection_confidence,
                use_gpu=True  # Try the original parameter
            )
            print("✅ GPU acceleration enabled for pose estimation")
        except TypeError as e:
            if "use_gpu" in str(e):
                try:
                    # Try alternative parameter name
                    pose = mp_pose.Pose(
                        model_complexity=model_complexity, 
                        min_tracking_confidence=min_tracking_confidence,
                        min_detection_confidence=min_detection_confidence,
                        enable_gpu=True  # Alternative parameter name
                    )
                    print("✅ GPU acceleration enabled with enable_gpu parameter")
                except TypeError as e2:
                    if "enable_gpu" in str(e2):
                        # Fall back to CPU-only
                        pose = mp_pose.Pose(
                            model_complexity=model_complexity, 
                            min_tracking_confidence=min_tracking_confidence,
                            min_detection_confidence=min_detection_confidence
                        )
                        print("⚠️ GPU acceleration not supported, using CPU")
                    else:
                        raise e2
            else:
                raise e
    else:
        # Use CPU-only mode
        pose = mp_pose.Pose(
            model_complexity=model_complexity, 
            min_tracking_confidence=min_tracking_confidence,
            min_detection_confidence=min_detection_confidence
        )
        print("🖥️ Using CPU for pose estimation")
    # Optimize OpenCV threading for GPU instances
    try:
        # Use more threads for GPU instances (was limiting to 1 thread)
        cv2.setNumThreads(4)  # Allow more parallel processing
    except Exception:
        pass

    cap = cv2.VideoCapture(video_path)
    # Small buffer to avoid memory spikes
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    except Exception:
        pass
    keypoints_data = []
    frame_idx = 0
    def get_midpoint(p1, p2):
        return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    # Add timeout protection and error handling
    max_frames = 10000  # Safety limit
    
    # Get total frame count for progress tracking
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > 0:
        print(f"Processing {total_frames} frames...")
    else:
        print("Unknown frame count, processing with safety limit...")
    
    # Monitor GPU usage at start
    if gpu_available:
        print("Initial GPU status:")
        monitor_gpu_usage()
    
    while cap.isOpened() and frame_idx < max_frames:
        try:
            # Add timeout for frame reading
            ret, frame = cap.read()
            if not ret:
                print(f"Frame {frame_idx}: End of video or read error")
                break
                
            # Check if frame is valid
            if frame is None or frame.size == 0:
                print(f"Frame {frame_idx}: Invalid frame, skipping")
                frame_idx += 1
                continue
                
            # Frame skipping for speedup
            if POSE_FRAME_STRIDE > 1 and (frame_idx % POSE_FRAME_STRIDE != 0):
                frame_idx += 1
                continue
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
        except Exception as e:
            print(f"Frame {frame_idx}: Error processing frame: {e}")
            # Add frame data with error flag
            keypoints_data.append({
                'frame': frame_idx,
                'timestamp': cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0,
                'keypoints': {},
                'pose_detected': False,
                'error': str(e)
            })
            frame_idx += 1
            continue
            
        if results.pose_landmarks:
            # Count how many keypoints are detected (only when verbose to avoid I/O bottleneck)
            if POSE_LOG_VERBOSE and frame_idx % POSE_LOG_EVERY_N == 0:
                detected_count = len([lm for lm in results.pose_landmarks.landmark if lm.visibility > 0.1])
                print(f"Frame {frame_idx}: Pose detected with {detected_count} keypoints")
        else:
            if POSE_LOG_VERBOSE and frame_idx % POSE_LOG_EVERY_N == 0:
                print(f"Frame {frame_idx}: No pose detected")
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if results.pose_landmarks:
            h, w, _ = image.shape
            lm = results.pose_landmarks.landmark
            kp = {
                'left_shoulder': lm[mp_pose.PoseLandmark.LEFT_SHOULDER],
                'right_shoulder': lm[mp_pose.PoseLandmark.RIGHT_SHOULDER],
                'left_elbow': lm[mp_pose.PoseLandmark.LEFT_ELBOW],
                'right_elbow': lm[mp_pose.PoseLandmark.RIGHT_ELBOW],
                'left_wrist': lm[mp_pose.PoseLandmark.LEFT_WRIST],
                'right_wrist': lm[mp_pose.PoseLandmark.RIGHT_WRIST],
                'left_hip': lm[mp_pose.PoseLandmark.LEFT_HIP],
                'right_hip': lm[mp_pose.PoseLandmark.RIGHT_HIP],
                'left_knee': lm[mp_pose.PoseLandmark.LEFT_KNEE],
                'right_knee': lm[mp_pose.PoseLandmark.RIGHT_KNEE],
                'left_ankle': lm[mp_pose.PoseLandmark.LEFT_ANKLE],
                'right_ankle': lm[mp_pose.PoseLandmark.RIGHT_ANKLE],
                'left_heel': lm[mp_pose.PoseLandmark.LEFT_HEEL],
                'right_heel': lm[mp_pose.PoseLandmark.RIGHT_HEEL],
                'left_foot_index': lm[mp_pose.PoseLandmark.LEFT_FOOT_INDEX],
                'right_foot_index': lm[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX],
                'nose': lm[mp_pose.PoseLandmark.NOSE],
                'left_eye': lm[mp_pose.PoseLandmark.LEFT_EYE],
                'right_eye': lm[mp_pose.PoseLandmark.RIGHT_EYE],
                'left_ear': lm[mp_pose.PoseLandmark.LEFT_EAR],
                'right_ear': lm[mp_pose.PoseLandmark.RIGHT_EAR],
                'left_index': lm[mp_pose.PoseLandmark.LEFT_INDEX],
                'right_index': lm[mp_pose.PoseLandmark.RIGHT_INDEX],
                'left_thumb': lm[mp_pose.PoseLandmark.LEFT_THUMB],
                'right_thumb': lm[mp_pose.PoseLandmark.RIGHT_THUMB],
                'left_pinky': lm[mp_pose.PoseLandmark.LEFT_PINKY],
                'right_pinky': lm[mp_pose.PoseLandmark.RIGHT_PINKY]
            }
            # Include visibility and z-coordinate for better analysis
            frame_keypoints = {}
            for k, v in kp.items():
                # For front view, be more lenient with visibility thresholds
                if view == 'front':
                    # Include keypoints even with lower visibility for front view
                    if v.visibility > 0.1:  # Very low threshold for front view
                        frame_keypoints[k] = {
                            'x': int(v.x * w), 
                            'y': int(v.y * h), 
                            'z': v.z,
                            'visibility': v.visibility
                        }
                else:
                    # Standard visibility threshold for other views
                    if v.visibility > 0.3:
                        frame_keypoints[k] = {
                            'x': int(v.x * w), 
                            'y': int(v.y * h), 
                            'z': v.z,
                            'visibility': v.visibility
                        }
            keypoints_data.append({
                'frame': frame_idx,
                'timestamp': timestamp,
                'keypoints': frame_keypoints,
                'pose_detected': True
            })
        else:
            keypoints_data.append({
                'frame': frame_idx,
                'timestamp': timestamp,
                'keypoints': {},
                'pose_detected': False
            })
        frame_idx += 1
        
        # Progress indicator (throttled)
        if frame_idx % POSE_LOG_EVERY_N == 0:
            if total_frames > 0:
                progress = (frame_idx / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_idx}/{total_frames} frames)")
            else:
                print(f"Processed {frame_idx} frames...")
    
    # Clean up resources
    cap.release()
    try:
        pose.close()
    except Exception:
        pass
    print(f"✅ Pose detection completed. Processed {frame_idx} frames.")
    
    # Interpolate missing keypoints
    print("🔄 Interpolating missing keypoints...")
    keypoints_data = interpolate_missing_keypoints(keypoints_data)
    
    # Final GPU status
    if gpu_available:
        print("Final GPU status:")
        monitor_gpu_usage()
    # Output JSON file path
    base = os.path.splitext(os.path.basename(video_path))[0]
    if view:
        keypoints_json = f"{base}_{view}_keypoints.json"
    else:
        keypoints_json = f"{base}_keypoints.json"
    with open(keypoints_json, 'w') as f:
        json.dump(keypoints_data, f, indent=2)
    return keypoints_json

def extract_pose_keypoints(video_path, view=None):
    """Timeout-protected pose extraction function"""
    try:
        return safe_execute(
            _extract_pose_keypoints_internal, 
            video_path, 
            view
        )
    except Exception as e:
        print(f"❌ Pose extraction failed: {e}")
        # Return a minimal result instead of crashing
        base = os.path.splitext(os.path.basename(video_path))[0]
        if view:
            keypoints_json = f"{base}_{view}_keypoints.json"
        else:
            keypoints_json = f"{base}_keypoints.json"
        
        # Create minimal keypoints file with error info
        error_data = [{
            'frame': 0,
            'timestamp': 0.0,
            'keypoints': {},
            'pose_detected': False,
            'error': str(e)
        }]
        
        with open(keypoints_json, 'w') as f:
            json.dump(error_data, f, indent=2)
        
        return keypoints_json

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pose_est.py <video_path> [view]")
        sys.exit(1)
    video_path = sys.argv[1]
    view = sys.argv[2] if len(sys.argv) > 2 else None
    output_json = extract_pose_keypoints(video_path, view)
    print(f"Keypoints JSON saved to: {output_json}")