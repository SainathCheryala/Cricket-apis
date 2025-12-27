"""
unit_conversion.py

Utility module for converting pixel measurements to real-world units.
Uses reference measurements for dynamic scaling based on camera distance.
"""

import math
import numpy as np

# Reference measurements in cm
SIDE_VIEW_REFERENCE_LENGTH = 30.0  # cm (right elbow to wrist)
FRONT_BACK_REFERENCE_LENGTH = 35.0  # cm (hip to hip distance)

def calculate_pixel_distance(p1, p2):
    """Calculate pixel distance between two points."""
    if p1 is None or p2 is None:
        return None
    return math.sqrt((p2['x'] - p1['x'])**2 + (p2['y'] - p1['y'])**2)

def get_crease_scale_factor(data, frame_idx):
    """
    Return pixels-per-cm scale derived from manual crease reference points.
    GUI stores 'scale_cm_per_pixel' (cm per pixel). We invert it here.
    """
    if frame_idx is None or frame_idx >= len(data):
        return None
    cm_per_pixel = data[frame_idx].get('scale_cm_per_pixel')
    if cm_per_pixel in (None, 0):
        return None
    if isinstance(cm_per_pixel, (int, float)) and cm_per_pixel > 0:
        return 1.0 / cm_per_pixel
    return None


def get_side_view_scale_factor(data, frame_idx, reference_length=None):
    """
    Calculate scale factor for side view using right elbow to wrist distance.
    Returns pixels per cm.
    
    Args:
        data: Frame data containing keypoints
        frame_idx: Index of the frame to process
        reference_length: Custom reference length in cm (default: SIDE_VIEW_REFERENCE_LENGTH)
    """
    if frame_idx is None or frame_idx >= len(data):
        return None

    kps = data[frame_idx]['keypoints']
    right_elbow = kps.get('right_elbow')
    right_wrist = kps.get('right_wrist')

    if right_elbow is None or right_wrist is None:
        return None

    pixel_distance = calculate_pixel_distance(right_elbow, right_wrist)
    if pixel_distance is None or pixel_distance == 0:
        return None

    # Use custom reference length if provided, otherwise use default
    if reference_length is None:
        reference_length = SIDE_VIEW_REFERENCE_LENGTH
    
    # Scale factor: pixels per cm
    scale_factor = pixel_distance / reference_length
    return scale_factor

def get_front_back_scale_factor(data, frame_idx, reference_length=None):
    """
    Calculate scale factor for front/back view using hip-to-hip distance.
    Returns pixels per cm.
    
    Args:
        data: Frame data containing keypoints
        frame_idx: Index of the frame to process
        reference_length: Custom reference length in cm (default: FRONT_BACK_REFERENCE_LENGTH)
    """
    if frame_idx is None or frame_idx >= len(data):
        return None
    
    kps = data[frame_idx]['keypoints']
    left_hip = kps.get('left_hip')
    right_hip = kps.get('right_hip')
    
    if left_hip is None or right_hip is None:
        return None
    
    pixel_distance = calculate_pixel_distance(left_hip, right_hip)
    if pixel_distance is None or pixel_distance == 0:
        return None
    
    # Use custom reference length if provided, otherwise use default
    if reference_length is None:
        reference_length = FRONT_BACK_REFERENCE_LENGTH
    
    # Scale factor: pixels per cm
    scale_factor = pixel_distance / reference_length
    return scale_factor

def pixels_to_cm(pixel_value, scale_factor):
    """Convert pixel measurement to centimeters."""
    if pixel_value is None or scale_factor is None or scale_factor == 0:
        return None
    return pixel_value / scale_factor

def px_per_sec_to_km_per_hr(px_per_sec, scale_factor):
    """Convert pixels per second to kilometers per hour."""
    if px_per_sec is None or scale_factor is None or scale_factor == 0:
        return None
    
    # Convert px/s to cm/s
    cm_per_sec = px_per_sec / scale_factor
    
    # Convert cm/s to km/hr
    km_per_hr = (cm_per_sec * 3600) / 100000  # (cm/s * 3600s/hr) / (100cm/m * 1000m/km)
    
    return km_per_hr

def convert_side_view_metrics(metrics, data, reference_length=None):
    """
    Convert side view metrics using MEDIAN scaling.
    Uses right elbow to wrist distance as reference, calculating median scale factor across all frames.
    
    Args:
        metrics: Dictionary of metrics to convert
        data: Frame data containing keypoints
        reference_length: Custom reference length in cm for elbow-wrist distance (default: 30.0 cm)
    """
    converted_metrics = {}
    
    # Prefer manual scale (crease reference) when available, fall back to elbow-wrist
    scale_factors = []
    scale_factor_source = 'crease_reference'
    for i in range(len(data)):
        crease_sf = get_crease_scale_factor(data, i)
        if crease_sf is not None:
            scale_factors.append(crease_sf)
    if not scale_factors:
        scale_factor_source = 'elbow_wrist_reference'
        for i, frame in enumerate(data):
            scale_factor = get_side_view_scale_factor(data, i, reference_length)
            if scale_factor is not None:
                scale_factors.append(scale_factor)
    
    if not scale_factors:
        print("Warning: Could not calculate scale factors for side view. Using original pixel values.")
        return metrics
    
    # Calculate median scale factor for consistent scaling
    median_scale_factor = np.median(scale_factors)
    scale_variation = np.std(scale_factors)
    
    print(f"Side view (MEDIAN) scale factors:")
    if reference_length is not None:
        print(f"  Custom reference length: {reference_length} cm")
    print(f"  Median: {median_scale_factor:.3f} pixels/cm")
    print(f"  Range: {min(scale_factors):.3f} - {max(scale_factors):.3f} pixels/cm")
    print(f"  Std Dev: {scale_variation:.3f} pixels/cm")
    print(f"  Variation: {(scale_variation/median_scale_factor)*100:.1f}%")
    print(f"  Using MEDIAN scale factor for all conversions: {median_scale_factor:.3f} pixels/cm")
    
    for metric_name, metric_data in metrics.items():
        if isinstance(metric_data, dict) and 'value' in metric_data:
            value = metric_data['value']
            frame_idx = metric_data.get('frame', 0)
            
            # Get frame-specific scale factor for comparison (prefer crease reference)
            frame_scale_factor = get_crease_scale_factor(data, frame_idx)
            if frame_scale_factor is None:
                frame_scale_factor = get_side_view_scale_factor(data, frame_idx, reference_length)
            if frame_scale_factor is None:
                frame_scale_factor = median_scale_factor
            
            # Use the LARGER scale factor (more conservative conversion)
            scale_factor = max(frame_scale_factor, median_scale_factor)
            
            # Convert pixel-based measurements to cm
            if metric_name in ['release_height', 'bound_height', 'stride_length_at_ffc']:
                if value is not None and isinstance(value, (int, float)):
                    converted_value = pixels_to_cm(value, scale_factor)
                    # Apply guardrails after conversion
                    original_converted = converted_value
                    if metric_name == 'bound_height':
                        if converted_value < 0:
                            converted_value = 0
                            status = 'clamped'
                        elif converted_value > 200:  # Reasonable max bound height
                            converted_value = 200
                            status = 'clamped'
                        else:
                            status = metric_data.get('status', 'pass')
                    elif metric_name == 'stride_length_at_ffc':
                        if converted_value < 0:
                            converted_value = 0
                            status = 'clamped'
                        elif converted_value > 300:  # Reasonable max stride length
                            converted_value = 300
                            status = 'clamped'
                        else:
                            status = metric_data.get('status', 'pass')
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    result = {
                        **metric_data,
                        'value': converted_value,
                        'status': status,
                        'unit': 'cm',
                        'original_pixels': value,
                        'median_scale_factor': median_scale_factor,
                        'frame_scale_factor': frame_scale_factor,
                        'used_scale_factor': scale_factor,
                        'scale_factor_choice': 'larger_of_frame_or_median',
                        'scale_factor_source': scale_factor_source
                    }
                    if status == 'clamped' and original_converted != converted_value:
                        result['original_value'] = original_converted
                    converted_metrics[metric_name] = result
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Convert speed measurements to km/hr
            elif metric_name in ['approach_speed']:
                if value is not None and isinstance(value, (int, float)):
                    converted_value = px_per_sec_to_km_per_hr(value, scale_factor)
                    # Apply guardrails: approach speed should be 5-34 km/hr
                    original_converted = converted_value
                    if converted_value < 5.0:
                        converted_value = 5.0
                        status = 'clamped'
                    elif converted_value > 34.0:
                        converted_value = 34.0
                        status = 'clamped'
                    else:
                        status = 'pass'
                    
                    result = {
                        **metric_data,
                        'value': converted_value,
                        'status': status,
                        'unit': 'km/hr',
                        'original_px_per_sec': value,
                        'median_scale_factor': median_scale_factor,
                        'frame_scale_factor': frame_scale_factor,
                        'used_scale_factor': scale_factor,
                        'scale_factor_choice': 'larger_of_frame_or_median',
                        'scale_factor_source': scale_factor_source
                    }
                    # Add original_value if clamped
                    if status == 'clamped' and original_converted != converted_value:
                        result['original_value'] = original_converted
                    converted_metrics[metric_name] = result
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Keep angular measurements as is (degrees) but apply guardrails
            elif metric_name in ['front_knee_angle_at_ffc', 'min_front_knee_angle_post_ffc', 
                               'front_knee_angle_at_release', 'back_knee_angle_at_bfc',
                               'min_back_knee_angle_post_bfc']:
                # Knee angles: 110-195 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 110:
                        value = 110
                        status = 'clamped'
                    elif value > 195:
                        value = 195
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'trunk_forward_flexion_at_release':
                # Trunk flexion: -10 to 90 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < -10:
                        value = -10
                        status = 'clamped'
                    elif value > 90:
                        value = 90
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'bowling_arm_hyperextension_angle':
                # Hyperextension: 0-195 degrees (only reported if > 180 or < 0)
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 195:
                        value = 195
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'back_knee_collapse':
                # Back knee collapse: 0-60 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 60:
                        value = 60
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'front_knee_flexion':
                # Front knee flexion: -15 to 60 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < -15:
                        value = -15
                        status = 'clamped'
                    elif value > 60:
                        value = 60
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            
            # Keep angular velocity measurements as is (deg/s) but apply guardrails
            elif metric_name in ['front_knee_extension_velocity', 'peak_forward_flexion_velocity']:
                # Angular velocities: 0-1500 deg/s
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 1500:
                        value = 1500
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'deg/s',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'deg/s'
                    }
            
            # Convert linear velocity measurements to km/hr
            elif metric_name in ['lead_arm_drop_speed']:
                if value is not None and isinstance(value, (int, float)):
                    converted_value = px_per_sec_to_km_per_hr(value, scale_factor)
                    # Apply guardrails: lead arm drop speed should be reasonable (0 to 100 km/hr)
                    original_value = converted_value
                    if converted_value < 0:
                        converted_value = 0
                        status = 'clamped'
                    elif converted_value > 100:
                        converted_value = 100
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': converted_value,
                        'status': status,
                        **({'original_value': original_value} if status == 'clamped' and original_value != converted_value else {}),
                        'unit': 'km/hr',
                        'original_px_per_sec': value,
                        'median_scale_factor': median_scale_factor,
                        'frame_scale_factor': frame_scale_factor,
                        'used_scale_factor': scale_factor,
                        'scale_factor_choice': 'larger_of_frame_or_median',
                        'scale_factor_source': scale_factor_source
                    }
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Keep time measurements as is (seconds) but apply guardrails
            elif metric_name in ['bound_flight_time']:
                # Bound flight time: 0.1-0.5 seconds
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0.1:
                        value = 0.1
                        status = 'clamped'
                    elif value > 0.5:
                        value = 0.5
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'seconds',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'seconds'
                    }
            
            # Keep categorical and composite scores as is but apply guardrails to numeric scores
            elif metric_name == 'directional_efficiency_score':
                # Directional efficiency score: 0-1
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 1:
                        value = 1
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = metric_data
            elif metric_name == 'front_leg_kinematics':
                converted_metrics[metric_name] = metric_data
            
            # Default: keep as is
            else:
                converted_metrics[metric_name] = metric_data
        else:
            converted_metrics[metric_name] = metric_data
    
    return converted_metrics

def convert_front_view_metrics(metrics, data, reference_length=None):
    """
    Convert front view metrics using FRAME-SPECIFIC scaling.
    Uses hip-to-hip distance as reference for each frame.
    
    Args:
        metrics: Dictionary of metrics to convert
        data: Frame data containing keypoints
        reference_length: Custom reference length in cm for hip-to-hip distance (default: 35.0 cm)
    """
    converted_metrics = {}
    
    # Calculate scale factors for all frames to show dynamic scaling
    scale_factors = []
    for i, frame in enumerate(data):
        scale_factor = get_front_back_scale_factor(data, i, reference_length)
        if scale_factor is not None:
            scale_factors.append(scale_factor)
    
    if not scale_factors:
        print("Warning: Could not calculate scale factors for front view. Using original pixel values.")
        return metrics
    
    # Calculate statistics for reporting
    median_scale_factor = np.median(scale_factors)
    scale_variation = np.std(scale_factors)
    
    print(f"Front view (FRAME-SPECIFIC) scale factors:")
    if reference_length is not None:
        print(f"  Custom reference length: {reference_length} cm")
    print(f"  Median: {median_scale_factor:.3f} pixels/cm")
    print(f"  Range: {min(scale_factors):.3f} - {max(scale_factors):.3f} pixels/cm")
    print(f"  Std Dev: {scale_variation:.3f} pixels/cm")
    print(f"  Variation: {(scale_variation/median_scale_factor)*100:.1f}%")
    
    for metric_name, metric_data in metrics.items():
        if isinstance(metric_data, dict) and 'value' in metric_data:
            value = metric_data['value']
            frame_idx = metric_data.get('frame', 0)
            
            # Get scale factor for this specific frame
            frame_scale_factor = get_front_back_scale_factor(data, frame_idx, reference_length)
            if frame_scale_factor is None:
                frame_scale_factor = median_scale_factor  # Fallback to median
            
            # Convert pixel-based measurements to cm
            # NOTE: front_metrics.py now returns pixel values only - conversion happens here
            if metric_name in ['step_width_ffc', 
                             'release_lateral_offset_release', 'pelvic_drop_ffc']:
                if value is not None and isinstance(value, (int, float)):
                    # Convert from pixels to cm using frame-specific scale factor
                    converted_value = pixels_to_cm(value, frame_scale_factor)
                    # Apply guardrails after conversion
                    original_converted = converted_value
                    if metric_name == 'step_width_ffc':
                        if converted_value < 10:
                            converted_value = 10
                            status = 'clamped'
                        elif converted_value > 120:
                            converted_value = 120
                            status = 'clamped'
                        else:
                            status = metric_data.get('status', 'pass')
                    elif metric_name == 'release_lateral_offset_release':
                        if converted_value < -80:
                            converted_value = -80
                            status = 'clamped'
                        elif converted_value > 80:
                            converted_value = 80
                            status = 'clamped'
                        else:
                            status = metric_data.get('status', 'pass')
                    elif metric_name == 'pelvic_drop_ffc':
                        if converted_value < 0:
                            converted_value = 0
                            status = 'clamped'
                        elif converted_value > 30:
                            converted_value = 30
                            status = 'clamped'
                        else:
                            status = metric_data.get('status', 'pass')
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    result = {
                        **metric_data,
                        'value': converted_value,
                        'status': status,
                        'unit': 'cm',
                        'original_pixels': value,
                        'frame_scale_factor': frame_scale_factor,
                        'median_scale_factor': median_scale_factor
                    }
                    if status == 'clamped' and original_converted != converted_value:
                        result['original_value'] = original_converted
                    converted_metrics[metric_name] = result
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Convert coordinate measurements to cm
            elif metric_name in ['release_wrist_finger_midpoint']:
                if value is not None and isinstance(value, dict) and 'x' in value and 'y' in value:
                    converted_x = pixels_to_cm(value['x'], frame_scale_factor)
                    converted_y = pixels_to_cm(value['y'], frame_scale_factor)
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': {'x': converted_x, 'y': converted_y},
                        'unit': 'cm',
                        'original_pixels': value,
                        'frame_scale_factor': frame_scale_factor,
                        'median_scale_factor': median_scale_factor
                    }
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Keep angular measurements as is (degrees) but apply guardrails
            elif metric_name == 'shoulder_hip_separation_ffc':
                # Shoulder-hip separation: 0-80 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 80:
                        value = 80
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'trunk_lateral_flexion_release':
                # Trunk lateral flexion: 0-70 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 70:
                        value = 70
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'foot_alignment_release':
                # Foot alignment: -90 to 90 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < -90:
                        value = -90
                        status = 'clamped'
                    elif value > 90:
                        value = 90
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            elif metric_name == 'arm_slot_release':
                converted_metrics[metric_name] = {
                    **metric_data,
                    'unit': 'degrees'
                }
            
            # Keep angular velocity measurements as is (deg/s) but apply guardrails
            elif metric_name in ['shoulder_hip_separation_velocity_ffc', 'peak_lateral_flexion_rate_release']:
                # Angular velocities: 0-1500 deg/s
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 1500:
                        value = 1500
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'deg/s',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'deg/s'
                    }
            
            # Default: keep as is
            else:
                converted_metrics[metric_name] = metric_data
        else:
            converted_metrics[metric_name] = metric_data
    
    return converted_metrics

def convert_back_view_metrics(metrics, data, reference_length=None):
    """
    Convert back view metrics using MEDIAN scaling.
    Uses hip-to-hip distance as reference, calculating median scale factor across all frames.
    
    Args:
        metrics: Dictionary of metrics to convert
        data: Frame data containing keypoints
        reference_length: Custom reference length in cm for hip-to-hip distance (default: 35.0 cm)
    """
    converted_metrics = {}
    scale_factor_source = 'hip_to_hip_reference'
    
    # Calculate scale factors for all frames to get median
    scale_factors = []
    for i, frame in enumerate(data):
        scale_factor = get_front_back_scale_factor(data, i, reference_length)
        if scale_factor is not None:
            scale_factors.append(scale_factor)
    
    if not scale_factors:
        print("Warning: Could not calculate scale factors for back view. Using original pixel values.")
        return metrics
    
    # Calculate median scale factor for consistent scaling
    median_scale_factor = np.median(scale_factors)
    scale_variation = np.std(scale_factors)
    
    print(f"Back view (MEDIAN) scale factors:")
    if reference_length is not None:
        print(f"  Custom reference length: {reference_length} cm")
    print(f"  Median: {median_scale_factor:.3f} pixels/cm")
    print(f"  Range: {min(scale_factors):.3f} - {max(scale_factors):.3f} pixels/cm")
    print(f"  Std Dev: {scale_variation:.3f} pixels/cm")
    print(f"  Variation: {(scale_variation/median_scale_factor)*100:.1f}%")
    print(f"  Using MEDIAN scale factor for all conversions: {median_scale_factor:.3f} pixels/cm")
    
    for metric_name, metric_data in metrics.items():
        if isinstance(metric_data, dict) and 'value' in metric_data:
            value = metric_data['value']
            frame_idx = metric_data.get('frame', 0)
            
            # Get frame-specific scale factor for comparison
            frame_scale_factor = get_front_back_scale_factor(data, frame_idx, reference_length)
            if frame_scale_factor is None:
                frame_scale_factor = median_scale_factor
            
            # Use the LARGER scale factor (more conservative conversion)
            scale_factor = max(frame_scale_factor, median_scale_factor)
            
            # Convert pixel-based measurements to cm
            if metric_name in ['pelvic_drop_ffc']:
                if value is not None and isinstance(value, (int, float)):
                    converted_value = pixels_to_cm(value, scale_factor)
                    # Apply guardrails after conversion: 0-25 cm for back view
                    original_converted = converted_value
                    if converted_value < 0:
                        converted_value = 0
                        status = 'clamped'
                    elif converted_value > 25:
                        converted_value = 25
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    result = {
                        **metric_data,
                        'value': converted_value,
                        'status': status,
                        'unit': 'cm',
                        'original_pixels': value,
                        'median_scale_factor': median_scale_factor,
                        'frame_scale_factor': frame_scale_factor,
                        'used_scale_factor': scale_factor,
                        'scale_factor_choice': 'larger_of_frame_or_median',
                        'scale_factor_source': scale_factor_source
                    }
                    if status == 'clamped' and original_converted != converted_value:
                        result['original_value'] = original_converted
                    converted_metrics[metric_name] = result
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Keep angular measurements as is (degrees) but apply guardrails
            elif metric_name in ['hip_shoulder_separation_release', 'bowling_arm_abduction_release']:
                # Hip-shoulder separation / arm abduction: 0-80 degrees
                if value is not None and isinstance(value, (int, float)):
                    original_value = value
                    if value < 0:
                        value = 0
                        status = 'clamped'
                    elif value > 80:
                        value = 80
                        status = 'clamped'
                    else:
                        status = metric_data.get('status', 'pass')
                    
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'value': value,
                        'status': status,
                        'unit': 'degrees',
                        **({'original_value': original_value} if status == 'clamped' and original_value != value else {})
                    }
                else:
                    converted_metrics[metric_name] = {
                        **metric_data,
                        'unit': 'degrees'
                    }
            
            # Keep time measurements as is (seconds)
            elif metric_name in ['ffc_to_release_time']:
                converted_metrics[metric_name] = {
                    **metric_data,
                    'unit': 'seconds'
                }
            
            # Keep path coordinates as is (but could be converted if needed)
            elif metric_name in ['runup_path']:
                converted_metrics[metric_name] = metric_data
            
            # Default: keep as is
            else:
                converted_metrics[metric_name] = metric_data
        else:
            converted_metrics[metric_name] = metric_data
    
    return converted_metrics

def convert_top_view_metrics(metrics, data):
    """
    Convert top view metrics using manual scale factor.
    Scale factor must be set manually by the user.
    """
    converted_metrics = {}
    
    # Manual scale factor (pixels per cm) - to be set by user
    manual_scale_factor = None  # User should set this value manually
    
    for metric_name, metric_data in metrics.items():
        if isinstance(metric_data, dict) and 'value' in metric_data:
            value = metric_data['value']
            
            # Convert pixel-based measurements to cm
            if metric_name in ['step_width_at_ffc']:
                if value is not None and isinstance(value, (int, float)):
                    if manual_scale_factor is not None and manual_scale_factor > 0:
                        # Convert from pixels to cm using manual scale factor
                        converted_value = pixels_to_cm(value, manual_scale_factor)
                        converted_metrics[metric_name] = {
                            **metric_data,
                            'value': converted_value,
                            'unit': 'cm',
                            'original_pixels': value,
                            'scale_factor': manual_scale_factor
                        }
                    else:
                        # No scale factor provided, keep as pixels
                        converted_metrics[metric_name] = {
                            **metric_data,
                            'value': value,
                            'unit': 'pixels'
                        }
                else:
                    converted_metrics[metric_name] = metric_data
            
            # Keep angular measurements as is (degrees)
            elif metric_name == 'front_foot_alignment_at_release':
                converted_metrics[metric_name] = {
                    **metric_data,
                    'unit': 'degrees'
                }
            
            # Default: keep as is
            else:
                converted_metrics[metric_name] = metric_data
        else:
            converted_metrics[metric_name] = metric_data
    
    return converted_metrics
