"""
Cricket Analysis Dashboard
A Streamlit interface for the Cricket Bowling Biomechanics Analysis API
"""

import streamlit as st
import requests
import time
import json
from pathlib import Path
import tempfile
import os

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="Cricket Analysis Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #e2580f;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stProgress > div > div > div > div {
        background-color: #e2580f;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
        margin: 1rem 0;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'current_session_id' not in st.session_state:
    st.session_state.current_session_id = None
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None


def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def get_progress(session_id):
    """Get real-time progress for a session"""
    try:
        response = requests.get(f"{API_BASE_URL}/progress/{session_id}")
        return response.json() if response.status_code == 200 else None
    except:
        return None


def upload_and_analyze(files, session_id, bowler_name, elbow_wrist, hip_width, progress_callback=None):
    """Upload videos and start analysis with progress tracking"""
    try:
        # Prepare files for upload
        files_dict = {}
        for key, file in files.items():
            if file is not None:
                files_dict[key] = (file.name, file.getvalue(), 'video/mp4')
        
        # Prepare form data
        data = {
            'session_id': session_id,
            'bowler_name': bowler_name,
            'elbow_wrist_distance': elbow_wrist,
            'hip_width': hip_width
        }
        
        # Start analysis in background (async)
        import threading
        result_container = {"result": None, "error": None}
        
        def do_analysis():
            try:
                response = requests.post(
                    f"{API_BASE_URL}/analyze",
                    files=files_dict,
                    data=data,
                    timeout=600
                )
                result_container["result"] = response.json() if response.status_code == 200 else None
            except Exception as e:
                result_container["error"] = str(e)
        
        # Start analysis in background thread
        thread = threading.Thread(target=do_analysis)
        thread.start()
        
        # Poll for progress while analysis is running
        while thread.is_alive():
            if progress_callback:
                progress = get_progress(session_id)
                if progress:
                    progress_callback(progress)
            time.sleep(1)  # Poll every second
        
        # Wait for thread to finish
        thread.join()
        
        if result_container["error"]:
            st.error(f"Error: {result_container['error']}")
            return None
        
        return result_container["result"]
        
    except Exception as e:
        st.error(f"Error during analysis: {str(e)}")
        return None


def analyze_with_paths(paths, session_id, bowler_name, elbow_wrist, hip_width, progress_callback=None):
    """Analyze videos using file paths with progress tracking"""
    try:
        data = {
            'session_id': session_id,
            'bowler_name': bowler_name,
            'elbow_wrist_distance': elbow_wrist,
            'hip_width': hip_width
        }
        
        # Add paths
        for key, path in paths.items():
            if path:
                data[key] = path
        
        # Start analysis in background
        import threading
        result_container = {"result": None, "error": None}
        
        def do_analysis():
            try:
                response = requests.post(
                    f"{API_BASE_URL}/analyze-paths",
                    data=data,
                    timeout=600
                )
                result_container["result"] = response.json() if response.status_code == 200 else None
            except Exception as e:
                result_container["error"] = str(e)
        
        # Start analysis in background thread
        thread = threading.Thread(target=do_analysis)
        thread.start()
        
        # Poll for progress while analysis is running
        while thread.is_alive():
            if progress_callback:
                progress = get_progress(session_id)
                if progress:
                    progress_callback(progress)
            time.sleep(1)  # Poll every second
        
        # Wait for thread to finish
        thread.join()
        
        if result_container["error"]:
            st.error(f"Error: {result_container['error']}")
            return None
        
        return result_container["result"]
        
    except Exception as e:
        st.error(f"Error during analysis: {str(e)}")
        return None


def get_session_results(session_id):
    """Get analysis results for a session"""
    try:
        response = requests.get(f"{API_BASE_URL}/results/{session_id}")
        return response.json() if response.status_code == 200 else None
    except:
        return None


def download_all_files(session_id):
    """Download all files as ZIP"""
    try:
        response = requests.get(f"{API_BASE_URL}/download-all/{session_id}")
        if response.status_code == 200:
            return response.content
        return None
    except:
        return None


def list_sessions():
    """Get list of all sessions"""
    try:
        response = requests.get(f"{API_BASE_URL}/sessions")
        return response.json() if response.status_code == 200 else None
    except:
        return None


# Header
st.markdown('<h1 class="main-header">🏏 Cricket Bowling Analysis Dashboard</h1>', unsafe_allow_html=True)

# Check API health
api_healthy = check_api_health()
if not api_healthy:
    st.error("⚠️ API is not running! Please start the API server first.")
    st.code("python cricket_/main.py", language="bash")
    st.stop()
else:
    st.success("✅ API is running and healthy")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    analysis_mode = st.radio(
        "Analysis Mode",
        ["Upload Videos", "Use File Paths", "View Sessions"],
        help="Choose how to provide videos for analysis"
    )
    
    st.divider()
    
    if analysis_mode in ["Upload Videos", "Use File Paths"]:
        st.subheader("Bowler Information")
        
        session_id = st.text_input(
            "Session ID",
            placeholder="Leave empty for auto-generation",
            help="Unique identifier for this analysis session"
        )
        
        bowler_name = st.text_input(
            "Bowler Name",
            placeholder="Enter bowler name",
            help="Optional: Name of the bowler being analyzed"
        )
        
        st.divider()
        st.subheader("Body Measurements")
        
        elbow_wrist = st.text_input(
            "Elbow-Wrist Distance (cm)",
            value="30",
            help="Distance from elbow to wrist in centimeters"
        )
        
        hip_width = st.text_input(
            "Hip Width (cm)",
            value="32",
            help="Hip width in centimeters"
        )

# Main content
if analysis_mode == "Upload Videos":
    st.header("📤 Upload Videos for Analysis")
    
    st.info("Upload at least 2 views (side, front, back, or top) for analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Side View")
        side_video = st.file_uploader(
            "Upload Side View Video",
            type=['mp4', 'avi', 'mov'],
            key="side"
        )
        
        st.subheader("Front View")
        front_video = st.file_uploader(
            "Upload Front View Video",
            type=['mp4', 'avi', 'mov'],
            key="front"
        )
    
    with col2:
        st.subheader("Back View")
        back_video = st.file_uploader(
            "Upload Back View Video",
            type=['mp4', 'avi', 'mov'],
            key="back"
        )
        
        st.subheader("Top View (Optional)")
        top_video = st.file_uploader(
            "Upload Top View Video",
            type=['mp4', 'avi', 'mov'],
            key="top"
        )
    
    # Count uploaded files
    uploaded_count = sum([side_video is not None, front_video is not None, 
                         back_video is not None, top_video is not None])
    
    st.divider()
    
    if uploaded_count >= 2:
        st.success(f"✓ {uploaded_count} video(s) uploaded")
        
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
            files = {
                'side_video': side_video,
                'front_video': front_video,
                'back_video': back_video,
                'top_video': top_video
            }
            
            with st.spinner("🔄 Analyzing videos... This may take several minutes..."):
                # Show progress stages
                progress_bar = st.progress(0)
                status_text = st.empty()
                details_text = st.empty()
                view_text = st.empty()
                
                # Progress callback function
                def update_progress(progress_data):
                    progress_bar.progress(progress_data.get('progress', 0))
                    status_text.text(f"🎯 {progress_data.get('stage', 'Processing...')}")
                    details_text.text(progress_data.get('details', ''))
                    if progress_data.get('current_view'):
                        view_text.text(f"📹 Current view: {progress_data['current_view']}")
                    else:
                        view_text.text("")
                
                result = upload_and_analyze(
                    files, 
                    session_id or f"session_{int(time.time())}", 
                    bowler_name, 
                    elbow_wrist, 
                    hip_width,
                    progress_callback=update_progress
                )
                
                if result and result.get('status') == 'completed':
                    progress_bar.progress(100)
                    status_text.text("✅ Analysis Complete!")
                    
                    st.session_state.current_session_id = result['session_id']
                    st.session_state.analysis_complete = True
                    st.session_state.analysis_result = result
                    
                    st.success(f"✅ Analysis completed successfully!")
                    st.balloons()
                    
                    # Display results
                    st.subheader("📊 Analysis Results")
                    st.json(result)
                    
                    # Download button
                    st.divider()
                    if st.button("📥 Download All Results (ZIP)", use_container_width=True):
                        zip_data = download_all_files(result['session_id'])
                        if zip_data:
                            st.download_button(
                                label="💾 Save ZIP File",
                                data=zip_data,
                                file_name=f"{result['session_id']}_results.zip",
                                mime="application/zip",
                                use_container_width=True
                            )
                else:
                    st.error("❌ Analysis failed. Please check the logs.")
    else:
        st.warning(f"⚠️ Please upload at least 2 videos ({uploaded_count}/2)")

elif analysis_mode == "Use File Paths":
    st.header("📁 Analyze Videos from File Paths")
    
    st.info("Provide file paths to videos already on your local machine")
    
    col1, col2 = st.columns(2)
    
    with col1:
        side_path = st.text_input(
            "Side View Path",
            placeholder="C:/videos/side.mp4",
            help="Full path to side view video"
        )
        
        front_path = st.text_input(
            "Front View Path",
            placeholder="C:/videos/front.mp4",
            help="Full path to front view video"
        )
    
    with col2:
        back_path = st.text_input(
            "Back View Path",
            placeholder="C:/videos/back.mp4",
            help="Full path to back view video"
        )
        
        top_path = st.text_input(
            "Top View Path (Optional)",
            placeholder="C:/videos/top.mp4",
            help="Full path to top view video"
        )
    
    paths_count = sum([bool(side_path), bool(front_path), bool(back_path), bool(top_path)])
    
    st.divider()
    
    if paths_count >= 2:
        st.success(f"✓ {paths_count} path(s) provided")
        
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
            paths = {
                'side_path': side_path,
                'front_path': front_path,
                'back_path': back_path,
                'top_path': top_path
            }
            
            with st.spinner("🔄 Analyzing videos... This may take several minutes..."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                details_text = st.empty()
                view_text = st.empty()
                
                # Progress callback function
                def update_progress(progress_data):
                    progress_bar.progress(progress_data.get('progress', 0))
                    status_text.text(f"🎯 {progress_data.get('stage', 'Processing...')}")
                    details_text.text(progress_data.get('details', ''))
                    if progress_data.get('current_view'):
                        view_text.text(f"📹 Current view: {progress_data['current_view']}")
                    else:
                        view_text.text("")
                
                result = analyze_with_paths(
                    paths,
                    session_id or f"session_{int(time.time())}",
                    bowler_name,
                    elbow_wrist,
                    hip_width,
                    progress_callback=update_progress
                )
                
                if result and result.get('status') == 'completed':
                    progress_bar.progress(100)
                    status_text.text("✅ Analysis Complete!")
                    
                    st.session_state.current_session_id = result['session_id']
                    st.session_state.analysis_complete = True
                    st.session_state.analysis_result = result
                    
                    st.success(f"✅ Analysis completed successfully!")
                    st.balloons()
                    
                    # Display results
                    st.subheader("📊 Analysis Results")
                    st.json(result)
                    
                    # Download button
                    st.divider()
                    if st.button("📥 Download All Results (ZIP)", use_container_width=True):
                        zip_data = download_all_files(result['session_id'])
                        if zip_data:
                            st.download_button(
                                label="💾 Save ZIP File",
                                data=zip_data,
                                file_name=f"{result['session_id']}_results.zip",
                                mime="application/zip",
                                use_container_width=True
                            )
                else:
                    st.error("❌ Analysis failed. Please check the logs.")
    else:
        st.warning(f"⚠️ Please provide at least 2 file paths ({paths_count}/2)")

elif analysis_mode == "View Sessions":
    st.header("📋 Previous Analysis Sessions")
    
    if st.button("🔄 Refresh Sessions"):
        st.rerun()
    
    sessions_data = list_sessions()
    
    if sessions_data and sessions_data.get('sessions'):
        sessions = sessions_data['sessions']
        st.info(f"Found {len(sessions)} session(s)")
        
        for session in sessions:
            with st.expander(f"🏏 Session: {session['session_id']}", expanded=False):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.write(f"**Status:** {session['status']}")
                    st.write(f"**Views Processed:** {', '.join(session['views_processed'])}")
                    st.write(f"**Output Directory:** `{session['output_dir']}`")
                
                with col2:
                    # Download button
                    if st.button(f"📥 Download", key=f"download_{session['session_id']}"):
                        zip_data = download_all_files(session['session_id'])
                        if zip_data:
                            st.download_button(
                                label="💾 Save ZIP",
                                data=zip_data,
                                file_name=f"{session['session_id']}_results.zip",
                                mime="application/zip",
                                key=f"save_{session['session_id']}"
                            )
                
                # Show detailed results
                if st.checkbox("Show Details", key=f"details_{session['session_id']}"):
                    result = get_session_results(session['session_id'])
                    if result:
                        st.json(result)
    else:
        st.info("No previous sessions found. Start a new analysis!")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem 0;'>
    <p>Cricket Bowling Biomechanics Analysis System</p>
    <p>Powered by MediaPipe & OpenCV | Built with FastAPI & Streamlit</p>
</div>
""", unsafe_allow_html=True)

