"""
top_metrics.py

Module to compute top-view biomechanical metrics:
- Front foot alignment at release (degrees) - angle of front foot relative to reference
- Step width at FFC (cm) - horizontal distance between ankles at Front Foot Contact

Assumes input data is a list of frames with keypoints and phase labels.
"""

import json
import math

PELVIC_WIDTH_CM = 21.814437798175497  # Assumed pelvic width for current bowler (cm, bowler-specific)

def safe_get_keypoint(kps, key):
    """Safely get a keypoint dictionary with 'x' and 'y' or return None if missing or incomplete."""
    if key not in kps:
        return None
    pt = kps[key]
    if pt is None or 'x' not in pt or 'y' not in pt:
        return None
    return pt


def apply_guardrail(value, min_val, max_val):
    """
    Clamp numeric value to [min_val, max_val] and return (value, status, original_value_if_clamped).
    status: 'pass' if unchanged, 'clamped' if adjusted, 'missing' if None/non-numeric.
    """
    if value is None or not isinstance(value, (int, float)):
        return value, 'missing', None
    original = value
    clamped = max(min_val, min(max_val, value))
    if clamped != original:
        return clamped, 'clamped', original
    return clamped, 'pass', None


def get_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    if p1 is None or p2 is None:
        return None
    return math.sqrt((p2['x'] - p1['x'])**2 + (p2['y'] - p1['y'])**2)


def get_phase_indices(data):
    """Get indices for BFC, FFC, and release phases."""
    bfc_idx = next((i for i, f in enumerate(data) if f.get('phase') == 'BFC'), None)
    if bfc_idx is None:
        bfc_idx = next((i for i, f in enumerate(data) if f.get('markers') and 'BFC' in f.get('markers', [])), None)
    ffc_idx = next((i for i, f in enumerate(data) if f.get('phase') == 'FFC'), None)
    if ffc_idx is None:
        ffc_idx = next((i for i, f in enumerate(data) if f.get('markers') and 'FFC' in f.get('markers', [])), None)
    release_idx = next((i for i, f in enumerate(data) if f.get('phase') == 'release'), None)
    if release_idx is None:
        release_idx = next((i for i, f in enumerate(data) if f.get('markers') and 'release' in f.get('markers', [])), None)
    return bfc_idx, ffc_idx, release_idx


def get_bfc_ffc_legs(data):
    """Determine which leg is back foot (BFC) and which is front foot (FFC)."""
    bfc_idx, ffc_idx, _ = get_phase_indices(data)
    if bfc_idx is None or ffc_idx is None:
        return None, None
    kps_bfc = data[bfc_idx]['keypoints']
    
    # Check if ankle keypoints exist
    left_ankle = safe_get_keypoint(kps_bfc, 'left_ankle')
    right_ankle = safe_get_keypoint(kps_bfc, 'right_ankle')
    
    if left_ankle is None or right_ankle is None:
        return None, None
    
    # In top view, we use Y coordinate (assuming Y increases downward or forward)
    # Lower Y (or higher depending on coordinate system) = back foot
    # For top view, we might need to use a different method - using the same logic as front/back views
    # Assuming the bowler is moving forward, the back foot would be behind (lower Y if Y increases downward)
    left_ankle_y_bfc = left_ankle['y']
    right_ankle_y_bfc = right_ankle['y']
    bfc_leg = 'left' if left_ankle_y_bfc > right_ankle_y_bfc else 'right'
    ffc_leg = 'right' if bfc_leg == 'left' else 'left'
    return bfc_leg, ffc_leg


def calculate_front_foot_alignment_at_release(data, release_idx, ffc_leg):
    """
    Calculate front foot alignment angle at release.
    
    In top view, this measures the angle of the front foot relative to a vertical reference.
    The angle is calculated between the foot direction vector (from heel to foot_index) 
    and a vertical line passing through the heel keypoint.
    
    Args:
        data: List of frame data
        release_idx: Index of release frame
        ffc_leg: Which leg is the front foot ('left' or 'right')
    
    Returns:
        angle: Angle in degrees, or None if calculation not possible
        coordinates: Tuple of (heel, foot_index, heel) for visualization (vertical passes through heel)
    """
    if release_idx is None or ffc_leg is None:
        return None, None
    
    kps = data[release_idx]['keypoints']
    heel = safe_get_keypoint(kps, f'{ffc_leg}_heel')
    foot_index = safe_get_keypoint(kps, f'{ffc_leg}_foot_index')
    
    # Fallback to ankle if heel is not available
    if heel is None:
        heel = safe_get_keypoint(kps, f'{ffc_leg}_ankle')
    
    if heel is None or foot_index is None:
        return None, None
    
    # Calculate foot direction vector (from heel to foot_index)
    foot_dx = foot_index['x'] - heel['x']
    foot_dy = foot_index['y'] - heel['y']
    
    # Vertical reference vector (0, -1) pointing upward (assuming Y increases downward)
    # In top view, vertical means straight up/down in the image
    ref_dx = 0
    ref_dy = -1  # Upward direction (negative Y)
    
    # Calculate angle between foot direction and vertical reference
    foot_magnitude = math.sqrt(foot_dx**2 + foot_dy**2)
    ref_magnitude = 1.0  # Vertical vector magnitude is 1
    
    if foot_magnitude == 0:
        return None, None
    
    # Dot product
    dot_product = (foot_dx * ref_dx + foot_dy * ref_dy) / foot_magnitude
    dot_product = max(-1.0, min(1.0, dot_product))
    
    # Calculate angle in degrees
    angle = math.degrees(math.acos(dot_product))
    
    # Determine sign: positive if foot is rotated clockwise relative to vertical
    # Cross product to determine direction
    cross_product = foot_dx * ref_dy - foot_dy * ref_dx
    if cross_product < 0:
        angle = -angle
    
    # Prepare coordinates for visualization
    # Return (heel, foot_index, heel) - vertical line passes through heel
    coordinates = (heel, foot_index, heel)
    
    return angle, coordinates


def calculate_step_width_at_ffc(data, ffc_idx):
    """
    Calculate step width at Front Foot Contact.
    
    Step width is the horizontal distance between the left and right ankles at FFC.
    In top view, this is the Euclidean distance between the two ankle positions.
    
    Args:
        data: List of frame data
        ffc_idx: Index of FFC frame
    
    Returns:
        width: Distance in pixels, or None if calculation not possible
    """
    if ffc_idx is None:
        return None
    
    kps = data[ffc_idx]['keypoints']
    left_ankle = safe_get_keypoint(kps, 'left_ankle')
    right_ankle = safe_get_keypoint(kps, 'right_ankle')
    
    if left_ankle is None or right_ankle is None:
        return None
    
    # Calculate Euclidean distance between ankles
    width = get_distance(left_ankle, right_ankle)
    return width


def calculate_all_top_metrics(phased_json_path):
    """
    Calculate all top-view metrics.
    
    Args:
        phased_json_path: Path to JSON file containing phased keypoint data
    
    Returns:
        metrics: Dictionary of calculated metrics
    """
    with open(phased_json_path) as f:
        data = json.load(f)

    metrics = {}

    bfc_idx, ffc_idx, release_idx = get_phase_indices(data)
    bfc_leg, ffc_leg = get_bfc_ffc_legs(data)

    # 1. Front foot alignment at release (degrees)
    # NOTE: Guardrails are applied after conversion in unit_conversion.py
    if release_idx is not None and ffc_leg is not None:
        alignment_angle, coordinates = calculate_front_foot_alignment_at_release(data, release_idx, ffc_leg)
        if alignment_angle is not None:
            metrics['front_foot_alignment_at_release'] = {
                'value': alignment_angle,
                'frame': release_idx,
                'coordinates': coordinates,
                'leg': ffc_leg
            }
        else:
            metrics['front_foot_alignment_at_release'] = {
                'value': None,
                'frame': release_idx,
                'coordinates': None,
                'leg': ffc_leg
            }

    # 2. Step width at FFC (pixels - will be converted to cm by unit_conversion.py)
    if ffc_idx is not None:
        step_width = calculate_step_width_at_ffc(data, ffc_idx)
        metrics['step_width_at_ffc'] = {
            'value': step_width,  # Value in pixels
            'frame': ffc_idx
        }

    # NOTE: Conversion from pixels to cm is handled by unit_conversion.py
    # This ensures only one conversion happens per metric

    return metrics



