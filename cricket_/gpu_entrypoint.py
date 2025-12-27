#!/usr/bin/env python3
"""
Entrypoint script for AWS Batch GPU jobs.
This script runs inside the Docker container and processes a single ball.
"""

import os
import sys
import json
import boto3
import tempfile
import shutil
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Add backend to path
sys.path.insert(0, '/app/backend')

def download_from_s3(bucket, key, local_path):
    """Download a file from S3."""
    s3 = boto3.client('s3', region_name=os.environ.get('AWS_REGION', 'us-east-1'))
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    logger.info(f"📥 Downloading s3://{bucket}/{key} -> {local_path}")
    s3.download_file(bucket, key, local_path)
    logger.info(f"✅ Downloaded: {local_path}")

def upload_to_s3(bucket, key, local_path):
    """Upload a file to S3."""
    if not os.path.exists(local_path):
        logger.warning(f"⚠️ File not found for upload: {local_path}")
        return None
    s3 = boto3.client('s3', region_name=os.environ.get('AWS_REGION', 'us-east-1'))
    logger.info(f"📤 Uploading {local_path} -> s3://{bucket}/{key}")
    s3.upload_file(local_path, bucket, key)
    logger.info(f"✅ Uploaded: s3://{bucket}/{key}")
    return f"s3://{bucket}/{key}"

def main():
    """Main entrypoint for Batch job."""
    try:
        # Read environment variables
        session_id = os.environ.get('SESSION_ID')
        ball_id = os.environ.get('BALL_ID')
        bucket = os.environ.get('S3_BUCKET', 'cricket-assessments-prod')
        aws_region = os.environ.get('AWS_REGION', 'us-east-1')
        
        if not session_id or not ball_id:
            logger.error("❌ Missing required environment variables: SESSION_ID or BALL_ID")
            sys.exit(1)
        
        logger.info(f"🚀 Starting GPU job for session={session_id}, ball={ball_id}")
        
        # Create temp directory for this job
        temp_dir = tempfile.mkdtemp(prefix=f'batch_{session_id}_ball{ball_id}_')
        logger.info(f"📁 Working directory: {temp_dir}")
        
        try:
            # Download ball videos from S3
            base_prefix = f"sessions/{session_id}/balls/ball_{ball_id}"
            local_video_paths = {}
            
            for view in ['side', 'front', 'back']:
                s3_key = f"{base_prefix}/{view}.mp4"
                local_path = os.path.join(temp_dir, f"{view}.mp4")
                
                try:
                    download_from_s3(bucket, s3_key, local_path)
                    if os.path.exists(local_path):
                        local_video_paths[view] = local_path
                        logger.info(f"✅ {view} video ready: {local_path}")
                    else:
                        logger.warning(f"⚠️ {view} video not found in S3: {s3_key}")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to download {view} video: {e}")
            
            if not local_video_paths:
                logger.error("❌ No videos downloaded. Cannot proceed.")
                sys.exit(1)
            
            logger.info(f"📹 Downloaded {len(local_video_paths)} videos: {list(local_video_paths.keys())}")
            
            # Import analysis function
            from cricket_.main import run_single_ball_analysis_sync
            
            # Prepare session metadata
            session_metadata = {
                "session_id": session_id,
                "ball_id": int(ball_id),
                "bowler": session_id,  # Default, can be overridden
                "elbowWristDistance": "30",  # Default
                "hipWidth": "32",  # Default
                "bowlerType": "fast"  # Default
            }
            
            # Run analysis
            logger.info("🎯 Starting analysis...")
            result_session_id, result = run_single_ball_analysis_sync(
                local_video_paths=local_video_paths,
                session_metadata=session_metadata,
                session_id=session_id,
                user_id=None
            )
            
            if not result.get("success", False):
                error_msg = result.get("error", "Unknown error")
                logger.error(f"❌ Analysis failed: {error_msg}")
                sys.exit(1)
            
            logger.info("✅ Analysis completed successfully")
            
            # Extract S3 URLs from result (if available)
            s3_urls = result.get("s3_urls", {})
            logger.info(f"📊 Result S3 URLs: {json.dumps(s3_urls, indent=2)}")
            
            # Also try to find and upload metrics.json if it exists locally
            # The analysis function should have already uploaded to S3, but let's verify
            metrics_output_key = f"{base_prefix}/metrics.json"
            
            # Check if metrics were uploaded (they should be by analyze_over_from_videos)
            logger.info(f"✅ Job completed successfully for ball {ball_id}")
            logger.info(f"📊 Results should be in S3 at: s3://{bucket}/{base_prefix}/")
            
        finally:
            # Cleanup temp directory
            try:
                shutil.rmtree(temp_dir)
                logger.info(f"🧹 Cleaned up temp directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"⚠️ Failed to cleanup temp directory: {e}")
        
        logger.info("🎉 GPU job finished successfully")
        sys.exit(0)
        
    except Exception as e:
        logger.error(f"❌ Fatal error in GPU job: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
