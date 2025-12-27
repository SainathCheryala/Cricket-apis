"""
Browser-Compatible Video Encoder for Cricket Analysis

This module ensures all videos are properly encoded for HTML5 browser playback.
It handles the conversion from OpenCV's default encoding to browser-compatible H.264.
"""

import os
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple
from loguru import logger
import cv2

def is_ffmpeg_available() -> bool:
    """Check if FFmpeg is available on the system."""
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=15)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
        return False

def get_video_info(video_path: str) -> Optional[dict]:
    """Get video information using FFprobe."""
    try:
        cmd = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            import json
            return json.loads(result.stdout)
    except Exception as e:
        logger.warning(f"Could not get video info for {video_path}: {e}")
    return None

def is_browser_compatible(video_path: str) -> bool:
    """Check if video is already browser-compatible."""
    info = get_video_info(video_path)
    if not info:
        return False
    
    # Check for H.264 video codec and AAC audio codec
    for stream in info.get('streams', []):
        if stream.get('codec_type') == 'video':
            codec = stream.get('codec_name', '').lower()
            if codec in ['h264', 'avc']:
                logger.info(f"✅ Video {video_path} is already browser-compatible (H.264)")
                return True
    
    logger.info(f"⚠️ Video {video_path} needs browser-compatibility conversion")
    return False

def convert_to_browser_compatible(input_path: str, output_path: str) -> bool:
    """
    Convert video to browser-compatible format using FFmpeg.
    
    Args:
        input_path: Path to input video file
        output_path: Path to output browser-compatible video file
        
    Returns:
        True if conversion successful, False otherwise
    """
    if not is_ffmpeg_available():
        logger.error("❌ FFmpeg not available - cannot convert video to browser-compatible format")
        return False
    
    try:
        # FFmpeg command for browser-compatible MP4
        cmd = [
            'ffmpeg', '-y',  # Overwrite output file
            '-i', input_path,  # Input file
            '-vcodec', 'libx264',  # H.264 video codec
            '-pix_fmt', 'yuv420p',  # Compatible pixel format
            '-profile:v', 'baseline',  # Baseline profile for maximum compatibility
            '-level', '3.0',  # H.264 level
            '-movflags', '+faststart',  # Move metadata to beginning for streaming
            '-preset', 'medium',  # Balance between speed and compression
            '-crf', '23',  # Constant Rate Factor (good quality)
            '-acodec', 'aac',  # AAC audio codec
            '-ar', '44100',  # Audio sample rate
            '-b:a', '128k',  # Audio bitrate
            output_path
        ]
        
        logger.info(f"🔄 Converting {input_path} to browser-compatible format...")
        logger.debug(f"FFmpeg command: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            timeout=300  # 5 minute timeout
        )
        
        if result.returncode == 0:
            # Verify the output file was created and has content
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                logger.info(f"✅ Successfully converted to browser-compatible MP4: {output_path}")
                return True
            else:
                logger.error(f"❌ Conversion failed - output file is empty or missing: {output_path}")
                return False
        else:
            logger.error(f"❌ FFmpeg conversion failed:")
            logger.error(f"   Return code: {result.returncode}")
            logger.error(f"   STDERR: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error(f"❌ FFmpeg conversion timed out for {input_path}")
        return False
    except Exception as e:
        logger.error(f"❌ FFmpeg conversion error: {e}")
        return False

def get_browser_compatible_codec() -> Tuple[int, str]:
    """
    Get the best available codec for OpenCV that's closest to browser compatibility.
    
    Returns:
        Tuple of (fourcc, codec_name)
    """
    # Try codecs in order of preference for browser compatibility
    preferred_codecs = [
        ('H264', 'H.264'),  # Best for browsers
        ('X264', 'x264'),   # Alternative H.264
        ('avc1', 'AVC'),    # Another H.264 variant
        ('mp4v', 'MPEG-4'), # Fallback
    ]
    
    for codec_str, codec_name in preferred_codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec_str)
            # Test if codec works
            test_writer = cv2.VideoWriter('test_codec.mp4', fourcc, 30, (640, 480))
            if test_writer.isOpened():
                test_writer.release()
                os.remove('test_codec.mp4')
                logger.info(f"✅ Selected OpenCV codec: {codec_name} ({codec_str})")
                return fourcc, codec_name
            test_writer.release()
        except Exception as e:
            logger.debug(f"Codec {codec_str} not available: {e}")
            continue
    
    # Ultimate fallback
    logger.warning("⚠️ Using fallback codec mp4v - may need FFmpeg conversion")
    return cv2.VideoWriter_fourcc(*'mp4v'), 'MPEG-4 (fallback)'

def create_browser_compatible_video_opencv_ffmpeg(input_video_path: str, 
                                                output_video_path: str, 
                                                annotation_function: callable,
                                                **annotation_kwargs) -> Optional[str]:
    """
    Create a browser-compatible annotated video using OpenCV → FFmpeg pipeline.
    
    This function implements the exact workflow you specified:
    1. Use OpenCV with mp4v codec to create raw annotated video
    2. Use FFmpeg to convert to H.264 browser-compatible format
    3. Clean up temporary files
    
    Args:
        input_video_path: Path to input video
        output_video_path: Path to final output video
        annotation_function: Function that creates the annotated video
        **annotation_kwargs: Arguments for the annotation function
        
    Returns:
        Path to browser-compatible video file, or None if failed
    """
    
    logger.info(f"🎬 Creating browser-compatible video using OpenCV → FFmpeg pipeline")
    logger.info(f"📹 Input: {input_video_path}")
    logger.info(f"📹 Output: {output_video_path}")
    
    # Create temporary file for OpenCV output (raw mp4v)
    temp_dir = tempfile.gettempdir()
    temp_opencv_path = os.path.join(temp_dir, f"opencv_raw_{os.getpid()}_{os.path.basename(output_video_path)}")
    
    try:
        # Step 1: Create annotated video with OpenCV using mp4v codec
        logger.info(f"🎬 Step 1: Creating annotated video with OpenCV (mp4v codec)")
        
        # Call the annotation function to create the video with mp4v
        result_path = annotation_function(
            video_path=input_video_path,
            output_path=temp_opencv_path,
            **annotation_kwargs
        )
        
        if not result_path or not os.path.exists(result_path):
            logger.error(f"❌ OpenCV annotation failed to create video")
            return None
            
        # Verify the OpenCV output
        file_size = os.path.getsize(result_path)
        logger.info(f"✅ OpenCV video created: {result_path} ({file_size} bytes)")
        
        if file_size < 1024:  # Less than 1KB indicates failure
            logger.error(f"❌ OpenCV output file is too small ({file_size} bytes)")
            return None
        
        # Step 2: Convert to browser-compatible H.264 using FFmpeg
        logger.info(f"🔄 Step 2: Converting to H.264 with FFmpeg for browser compatibility")
        
        if not is_ffmpeg_available():
            logger.warning(f"⚠️ FFmpeg not available - using raw OpenCV output (may not play in browsers)")
            os.rename(result_path, output_video_path)
            return output_video_path
        
        # FFmpeg conversion with your specified parameters
        success = convert_to_browser_compatible(result_path, output_video_path)
        
        if success:
            # Verify the FFmpeg output
            final_size = os.path.getsize(output_video_path)
            logger.info(f"✅ FFmpeg conversion successful: {output_video_path} ({final_size} bytes)")
            # If the annotation function produced a timing sidecar next to the temp OpenCV file,
            # copy it so it sits next to the final H.264 output with the same basename.
            try:
                sidecar_src = os.path.splitext(result_path)[0] + "_timing.json"
                sidecar_dst = os.path.splitext(output_video_path)[0] + "_timing.json"
                if os.path.exists(sidecar_src):
                    shutil.copyfile(sidecar_src, sidecar_dst)
                    logger.info(f"🕒 Copied timing sidecar to final location: {sidecar_dst}")
                else:
                    logger.debug(f"No timing sidecar found at temp location: {sidecar_src}")
            except Exception as e:
                logger.warning(f"Could not move timing sidecar: {e}")
            
            # Clean up temporary OpenCV file
            try:
                os.remove(result_path)
                logger.debug(f"🧹 Cleaned up temporary OpenCV file: {result_path}")
            except Exception as e:
                logger.warning(f"Could not clean up temp file {result_path}: {e}")
            
            return output_video_path
        else:
            logger.error(f"❌ FFmpeg conversion failed")
            # Use raw OpenCV output as fallback
            logger.warning(f"⚠️ Using raw OpenCV output (may not play in browsers)")
            os.rename(result_path, output_video_path)
            return output_video_path
            
    except Exception as e:
        logger.error(f"❌ Error in OpenCV → FFmpeg pipeline: {e}")
        
        # Clean up any temporary files
        for temp_file in [temp_opencv_path]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    logger.debug(f"🧹 Cleaned up temp file: {temp_file}")
                except Exception:
                    pass
        
        return None

# Keep the original function for backward compatibility
create_browser_compatible_video = create_browser_compatible_video_opencv_ffmpeg

def ensure_ffmpeg_available() -> bool:
    """
    Ensure FFmpeg is available and provide installation instructions if not.
    
    Returns:
        True if FFmpeg is available, False otherwise
    """
    if is_ffmpeg_available():
        logger.info("✅ FFmpeg is available for video conversion")
        return True
    
    logger.warning("⚠️ FFmpeg not found - browser video compatibility may be limited")
    logger.info("📋 To install FFmpeg:")
    logger.info("   Ubuntu/Debian: sudo apt update && sudo apt install ffmpeg")
    logger.info("   CentOS/RHEL: sudo yum install ffmpeg")
    logger.info("   Amazon Linux: sudo amazon-linux-extras install epel && sudo yum install ffmpeg")
    logger.info("   Or download from: https://ffmpeg.org/download.html")
    
    return False

# Initialize FFmpeg check on module import
_ffmpeg_available = ensure_ffmpeg_available()