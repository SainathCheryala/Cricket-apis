"""
phase.py

This module detects phases from a master keypoints file (e.g., side-view)
and synchronizes these phases across multiple keypoint files from different views.
"""
import json
import sys
import math
import os

# --- Helper functions from the original file (unchanged) ---

def get_torso_mid_y(frame):
    # (Implementation from original file)
    kp = frame.get('keypoints', {})
    try:
        y = (
            kp['left_hip']['y'] + kp['right_hip']['y'] +
            kp['left_shoulder']['y'] + kp['right_shoulder']['y']
        ) / 4
        return y
    except KeyError:
        return None

# --- Configuration (zone enforcement) ---
PHASE_ZONE_X_MIN = 270
PHASE_ZONE_X_MAX = 920
CONSISTENT_SHOULDER_WINDOW = 3

def interpolate_missing_values(values, max_gap=3):
    """
    Interpolate missing values (None) in a list using linear interpolation.
    Only interpolates gaps of max_gap or smaller to avoid over-interpolation.
    """
    if not values:
        return values

    result = values.copy()
    n = len(result)

    # Find gaps and interpolate
    i = 0
    while i < n:
        if result[i] is None:
            # Find the start and end of the gap
            gap_start = i
            gap_end = i
            while gap_end < n and result[gap_end] is None:
                gap_end += 1

            gap_size = gap_end - gap_start

            # Only interpolate if gap is small enough
            if gap_size <= max_gap and gap_start > 0 and gap_end < n:
                # Get values before and after gap
                before_val = result[gap_start - 1]
                after_val = result[gap_end]

                if before_val is not None and after_val is not None:
                    # Linear interpolation
                    for j in range(gap_start, gap_end):
                        alpha = (j - gap_start + 1) / (gap_size + 1)
                        result[j] = before_val + alpha * (after_val - before_val)

            i = gap_end
        else:
            i += 1

    return result

def _has_both_shoulders(frame):
    kp = frame.get('keypoints', {})
    return kp.get('left_shoulder') is not None and kp.get('right_shoulder') is not None

def _shoulder_mid_y(frame):
    kp = frame.get('keypoints', {})
    ls = kp.get('left_shoulder')
    rs = kp.get('right_shoulder')
    if not ls or not rs:
        return None
    return (ls['y'] + rs['y']) / 2.0

def _shoulder_mid_x(frame):
    kp = frame.get('keypoints', {})
    ls = kp.get('left_shoulder')
    rs = kp.get('right_shoulder')
    if not ls or not rs:
        return None
    return (ls['x'] + rs['x']) / 2.0

def _in_zone_x(value_x: float) -> bool:
    return value_x is not None and PHASE_ZONE_X_MIN <= value_x <= PHASE_ZONE_X_MAX

# --- Helpers for stabilizing left/right between BFC and FFC ---
def _get_point_xy(point):
    if not point:
        return None
    x = point.get('x')
    y = point.get('y')
    if x is None or y is None:
        return None
    return (x, y)

def _avg_cost_trip(prev_trip, cur_trip):
    # prev_trip and cur_trip are lists of length 3 containing tuples or None
    import math
    distances = []
    for p, c in zip(prev_trip, cur_trip):
        if p is None or c is None:
            continue
        distances.append(math.hypot(c[0] - p[0], c[1] - p[1]))
    if not distances:
        return float('inf')
    return sum(distances) / len(distances)

def _shoulder_width_xy(kp_dict):
    ls = _get_point_xy(kp_dict.get('left_shoulder'))
    rs = _get_point_xy(kp_dict.get('right_shoulder'))
    if ls is None or rs is None:
        return 1.0
    import math
    return math.hypot(ls[0] - rs[0], ls[1] - rs[1]) + 1e-6

def _stabilize_lr_between(prev_kp, cur_kp, swap_margin=0.12):
    """Return possibly L/R-swapped copy of cur_kp (hips/knees/ankles only) and swapped flag.
       Only used between BFC and FFC to avoid transient identity flips."""
    if prev_kp is None:
        return cur_kp, False

    # Build trips (hip, knee, ankle) for left/right
    prev_L = [
        _get_point_xy(prev_kp.get('left_hip')),
        _get_point_xy(prev_kp.get('left_knee')),
        _get_point_xy(prev_kp.get('left_ankle')),
    ]
    prev_R = [
        _get_point_xy(prev_kp.get('right_hip')),
        _get_point_xy(prev_kp.get('right_knee')),
        _get_point_xy(prev_kp.get('right_ankle')),
    ]
    cur_L = [
        _get_point_xy(cur_kp.get('left_hip')),
        _get_point_xy(cur_kp.get('left_knee')),
        _get_point_xy(cur_kp.get('left_ankle')),
    ]
    cur_R = [
        _get_point_xy(cur_kp.get('right_hip')),
        _get_point_xy(cur_kp.get('right_knee')),
        _get_point_xy(cur_kp.get('right_ankle')),
    ]

    keep_cost = _avg_cost_trip(prev_L, cur_L) + _avg_cost_trip(prev_R, cur_R)
    swap_cost = _avg_cost_trip(prev_L, cur_R) + _avg_cost_trip(prev_R, cur_L)
    shoulder_span = _shoulder_width_xy(prev_kp)

    if swap_cost + swap_margin * shoulder_span < keep_cost:
        # Create a shallow copy and swap hips/knees/ankles
        swapped = cur_kp.copy()
        swapped['left_hip'], swapped['right_hip'] = cur_kp.get('right_hip'), cur_kp.get('left_hip')
        swapped['left_knee'], swapped['right_knee'] = cur_kp.get('right_knee'), cur_kp.get('left_knee')
        swapped['left_ankle'], swapped['right_ankle'] = cur_kp.get('right_ankle'), cur_kp.get('left_ankle')
        return swapped, True
    else:
        return cur_kp, False

def _frame_in_zone_by_keys(frame, keys):
    kp = frame.get('keypoints', {})
    xs = []
    for k in keys:
        v = kp.get(k)
        if v is None:
            return False
        xs.append(v.get('x'))
    return all(_in_zone_x(x) for x in xs)

def check_parabolic_path(mid_ys, min_idx, window=3):
    # (Implementation from original file)
    left = max(0, min_idx - window)
    right = min(len(mid_ys) - 1, min_idx + window)

    for i in range(left, min_idx):
        if mid_ys[i] is None or mid_ys[i] < mid_ys[min_idx]:
            return False
    for i in range(min_idx + 1, right + 1):
        if mid_ys[i] is None or mid_ys[i] < mid_ys[min_idx]:
            return False

    return True

def moving_average(values, window=3):
    # (Implementation from original file)
    smoothed = []
    for i in range(len(values)):
        window_vals = [v for v in values[max(0, i-window//2):min(len(values), i+window//2+1)] if v is not None]
        if window_vals:
            smoothed.append(sum(window_vals) / len(window_vals))
        else:
            # If no valid values in window, try to use the original value or interpolate
            if values[i] is not None:
                smoothed.append(values[i])
            else:
                smoothed.append(None)
    return smoothed

def detect_bound_phase(data):
    """
    Detect bound using shoulder mid-point Y. Scans start from the first stretch
    of CONSISTENT_SHOULDER_WINDOW frames where both shoulders are detected.
    """
    print(f"[DEBUG] Starting bound phase detection on {len(data)} frames")
    print(f"[DEBUG] Consistent shoulder window: {CONSISTENT_SHOULDER_WINDOW} frames")

    # Find first index where we have a consistent run of shoulders
    start_scan = 0
    found = False
    for i in range(len(data)):
        ok = True
        for j in range(i, min(i + CONSISTENT_SHOULDER_WINDOW, len(data))):
            if not _has_both_shoulders(data[j]):
                ok = False
                break
        if ok:
            start_scan = i
            found = True
            print(f"[DEBUG] Found consistent shoulder window starting at frame {start_scan}")
            break
    if not found:
        return None, None

    # Build shoulder-midpoint Y series, ignoring frames before start_scan
    mid_ys = []
    for idx, frame in enumerate(data):
        if idx < start_scan:
            mid_ys.append(None)
        else:
            mid_ys.append(_shoulder_mid_y(frame))

    # Interpolate missing values before smoothing
    mid_ys_interpolated = interpolate_missing_values(mid_ys, max_gap=7)
    mid_ys_smoothed = moving_average(mid_ys_interpolated, window=5)
    # Apply interpolation again after smoothing to handle any remaining None values
    mid_ys_smoothed = interpolate_missing_values(mid_ys_smoothed, max_gap=5)
    valid_ys = [(i, y) for i, y in enumerate(mid_ys_smoothed) if y is not None]
    if not valid_ys:
        print("[DEBUG] No valid shoulder midpoint Y values found")
        return None, None
    min_idx, min_y = min(valid_ys, key=lambda x: x[1])
    print(f"[DEBUG] Found minimum shoulder Y at frame {min_idx}: {min_y:.1f}")

    if not check_parabolic_path(mid_ys_smoothed, min_idx):
        print(f"[DEBUG] Parabolic path validation failed at frame {min_idx}")
        return None, None
    print(f"[DEBUG] Parabolic path validation passed at frame {min_idx}")
    start_idx = min_idx
    for i in range(min_idx - 1, -1, -1):
        y_curr = mid_ys_smoothed[i]
        y_next = mid_ys_smoothed[i + 1]
        if y_curr is None or y_next is None:
            break
        if y_curr < y_next:
            break
        start_idx = i
    end_idx = min_idx
    for i in range(min_idx + 1, len(mid_ys_smoothed)):
        y_curr = mid_ys_smoothed[i]
        y_prev = mid_ys_smoothed[i - 1]
        y_start = mid_ys_smoothed[start_idx]
        if y_curr is None or y_prev is None or y_start is None:
            continue
        if y_curr > y_prev:
            end_idx = i
        if y_curr >= y_start:
            end_idx = i
            break

    print("[DEBUG] Bound phase boundaries determined:")
    print(f"  Start frame: {start_idx}, End frame: {end_idx}")
    print(f"  Bound duration: {end_idx - start_idx + 1} frames")

    # Guardrail (revised): bound can occur anytime, but must end before zone exit.
    # Compute first RIGHTWARD zone exit index (x > 920) after having been in zone at least once.
    in_zone_seen = False
    zone_exit_idx = None
    for idx in range(len(data)):
        midx = _shoulder_mid_x(data[idx])
        in_zone = _in_zone_x(midx)
        if in_zone:
            in_zone_seen = True
        elif in_zone_seen and midx is not None and midx > PHASE_ZONE_X_MAX:
            # Only consider rightward exits (x > 920), not leftward exits (x < 270)
            zone_exit_idx = idx
            print(f"DEBUG: Rightward zone exit detected at frame {idx}, shoulder x={midx}")
            break

    if zone_exit_idx is not None and end_idx >= zone_exit_idx:
        print(f"DEBUG: Bound end {end_idx} >= zone exit {zone_exit_idx}, recomputing with truncated data")
        # Recompute bound using only frames strictly before the zone exit
        truncated = data[:zone_exit_idx]
        if len(truncated) >= CONSISTENT_SHOULDER_WINDOW:
            # Find first consistent shoulders window in truncated data
            start_scan2 = None
            for i in range(len(truncated)):
                ok = True
                for j in range(i, min(i + CONSISTENT_SHOULDER_WINDOW, len(truncated))):
                    if not _has_both_shoulders(truncated[j]):
                        ok = False
                        break
                if ok:
                    start_scan2 = i
                    break
            if start_scan2 is not None:
                # Build shoulder mid Y for truncated
                mid_ys2 = []
                for idx, frame in enumerate(truncated):
                    if idx < start_scan2:
                        mid_ys2.append(None)
                    else:
                        mid_ys2.append(_shoulder_mid_y(frame))
                # Interpolate missing values before smoothing
                mid_ys2_interpolated = interpolate_missing_values(mid_ys2, max_gap=7)
                sm2 = moving_average(mid_ys2_interpolated, window=5)
                # Apply interpolation again after smoothing to handle any remaining None values
                sm2 = interpolate_missing_values(sm2, max_gap=5)
                valid2 = [(i, y) for i, y in enumerate(sm2) if y is not None]
                if valid2:
                    min2, _ = min(valid2, key=lambda x: x[1])
                    if check_parabolic_path(sm2, min2):
                        start2 = min2
                        for i in range(min2 - 1, -1, -1):
                            y_curr = sm2[i]
                            y_next = sm2[i + 1]
                            if y_curr is None or y_next is None:
                                break
                            if y_curr < y_next:
                                break
                            start2 = i
                        end2 = min2
                        for i in range(min2 + 1, len(sm2)):
                            y_curr = sm2[i]
                            y_prev = sm2[i - 1]
                            y_start = sm2[start2]
                            if y_curr is None or y_prev is None or y_start is None:
                                continue
                            if y_curr > y_prev:
                                end2 = i
                            if y_curr >= y_start:
                                end2 = i
                                break
                        return start2, end2
        # If unable to find a valid bound before zone exit, discard bound
        return None, None
    return start_idx, end_idx

def detect_and_synchronize_phases(master_keypoints_path, all_keypoint_paths, output_dir="."):
    """
    Detects phases from the master file and applies them to all files.

    Args:
        master_keypoints_path (str): Path to the keypoints JSON for phase detection (e.g., side view).
        all_keypoint_paths (list): A list of paths to all keypoint JSON files to be updated.

    Returns:
        list: A list of paths to the newly created phased JSON files.
    """
    with open(master_keypoints_path, 'r') as f:
        data = json.load(f)

    # This list will store the phase information for each frame
    phase_map = [{'phase': 'unknown'} for _ in range(len(data))]

    # --- Phase Detection Logic ---
    start_idx, end_idx = detect_bound_phase(data)
    back_foot, front_foot, bfc_idx, ffc_idx, release_idx = None, None, None, None, None

    # Determine peak bound frame (minimum shoulder midpoint Y) within the detected bound window
    peak_bound_idx = None
    if start_idx is not None and end_idx is not None and end_idx >= start_idx:
        min_val = None
        for i in range(start_idx, end_idx + 1):
            y = _shoulder_mid_y(data[i])
            if y is None:
                continue
            if min_val is None or y < min_val:
                min_val = y
                peak_bound_idx = i

    if start_idx is not None and end_idx is not None:
        for i in range(start_idx, end_idx):
            phase_map[i]['phase'] = 'bound'

        # Dynamic BFC logic: determine back/front foot after peak bound based on ground contact
        # First, establish ground reference from both feet at bound start
        kp_start = data[start_idx].get('keypoints', {})
        left_ankle = kp_start.get('left_ankle')
        right_ankle = kp_start.get('right_ankle')
        left_toe = kp_start.get('left_foot_index')
        right_toe = kp_start.get('right_foot_index')
        left_heel = kp_start.get('left_heel')
        right_heel = kp_start.get('right_heel')

        print(f"[DEBUG] Bound phase detected: frames {start_idx}-{end_idx}")
        print(f"[DEBUG] Peak bound frame: {peak_bound_idx}")
        print(f"[DEBUG] Bound start keypoints at frame {start_idx}:")
        print(f"  Left ankle: {left_ankle}")
        print(f"  Right ankle: {right_ankle}")
        print(f"  Left toe: {left_toe}")
        print(f"  Right toe: {right_toe}")

        # Calculate ground reference from the foot that's on the ground at bound start
        ground_level_min_ref = None
        ground_reference_foot = None
        if left_ankle and right_ankle:
            # Use the foot that's lower (closer to ground) for ground reference
            if left_ankle['y'] > right_ankle['y']:  # left foot is lower
                ground_reference_foot = 'left'
                if left_toe and left_toe.get('y') is not None:
                    ground_level_min_ref = left_toe['y']
                    print(f"[DEBUG] Ground reference from LEFT toe: {ground_level_min_ref}")
                elif left_ankle and left_ankle.get('y') is not None:
                    ground_level_min_ref = left_ankle['y']
                    print(f"[DEBUG] Ground reference from LEFT ankle: {ground_level_min_ref}")
            else:  # right foot is lower
                ground_reference_foot = 'right'
                if right_toe and right_toe.get('y') is not None:
                    ground_level_min_ref = right_toe['y']
                    print(f"[DEBUG] Ground reference from RIGHT toe: {ground_level_min_ref}")
                elif right_ankle and right_ankle.get('y') is not None:
                    ground_level_min_ref = right_ankle['y']
                    print(f"[DEBUG] Ground reference from RIGHT ankle: {ground_level_min_ref}")

        print(f"[DEBUG] Ground reference level: {ground_level_min_ref} (from {ground_reference_foot} foot)")

        # Dynamic BFC detection: find first leg that makes ground contact after peak bound
        if ground_level_min_ref is not None:
            # Guardrail: ensure BFC is searched strictly after the bound peak frame if available
            search_start = (peak_bound_idx + 1) if 'peak_bound_idx' in locals() and peak_bound_idx is not None else (start_idx + 1)
            search_end = len(data)

            # Use original keypoints without L/R stabilization
            stab_map = {}

            # Dynamic BFC detection: check both legs for ground contact
            # Ground contact criteria: ankle near ground AND (heel OR toe contact)
            ground_tolerance = 15  # pixels tolerance for "near ground"
            robust_bfc_idx = None

            print(f"[DEBUG] Starting dynamic BFC detection from frame {search_start} to {search_end}")
            print(f"[DEBUG] Peak bound frame: {peak_bound_idx}")
            print(f"[DEBUG] Ground tolerance: {ground_tolerance} pixels")
            print(f"[DEBUG] Ground level reference: {ground_level_min_ref} pixels")

            for idx in range(search_start, search_end):
                frame_kp = data[idx].get('keypoints', {})

                # Check both legs for ground contact
                for leg in ['left', 'right']:
                    ankle = frame_kp.get(f'{leg}_ankle')
                    heel = frame_kp.get(f'{leg}_heel')
                    toe = frame_kp.get(f'{leg}_foot_index')

                    if ankle and ankle.get('y') is not None:
                        ankle_y = ankle['y']
                        ankle_distance = abs(ankle_y - ground_level_min_ref)

                        # Check if ankle is near ground
                        if ankle_distance <= ground_tolerance:
                            # Check for heel or toe contact
                            heel_contact = False
                            toe_contact = False
                            heel_distance = None
                            toe_distance = None

                            if heel and heel.get('y') is not None:
                                heel_distance = abs(heel['y'] - ground_level_min_ref)
                                heel_contact = heel_distance <= ground_tolerance

                            if toe and toe.get('y') is not None:
                                toe_distance = abs(toe['y'] - ground_level_min_ref)
                                toe_contact = toe_distance <= ground_tolerance

                            print(f"[DEBUG] Frame {idx} - {leg} leg contact check:")
                            print(f"  Ankle Y: {ankle_y}, Distance from ground: {ankle_distance:.1f}")
                            if heel_distance is not None:
                                print(f"  Heel Y: {heel['y']}, Distance from ground: {heel_distance:.1f}, Contact: {heel_contact}")
                            if toe_distance is not None:
                                print(f"  Toe Y: {toe['y']}, Distance from ground: {toe_distance:.1f}, Contact: {toe_contact}")

                            # If this leg satisfies contact criteria, assign it as back_foot
                            if heel_contact or toe_contact:
                                back_foot = leg
                                front_foot = 'right' if leg == 'left' else 'left'
                                robust_bfc_idx = idx
                                print(f"[BFC] Dynamic detection: {leg} leg makes ground contact at frame {idx}")
                                print(f"[DEBUG] Assigned back_foot: {back_foot}, front_foot: {front_foot}")
                                break

                if robust_bfc_idx is not None:
                    break

            # If dynamic BFC detection found a contact, label and perform lookahead refinement
            if robust_bfc_idx is not None:
                bfc_idx = robust_bfc_idx
                # End bound at BFC: clear any bound labels at/after BFC
                for k in range(bfc_idx, end_idx):
                    if phase_map[k]['phase'] == 'bound':
                        phase_map[k]['phase'] = 'unknown'
                end_idx = bfc_idx
                # Initial BFC label
                phase_map[bfc_idx]['phase'] = 'BFC'
                phase_map[bfc_idx]['back_foot'] = back_foot
                print(f"[BFC] primary detected at frame {bfc_idx}")

                # Lookahead refinement (toe): up to next 10 frames, only shift if delta_y > 5 px
                current_best_idx = bfc_idx
                # Use toe y at BFC if present, else fallback to ankle y
                bfc_kp = data[bfc_idx].get('keypoints', {})
                bfc_toe = bfc_kp.get(f'{back_foot}_foot_index')
                initial_y = (bfc_toe.get('y') if bfc_toe else None)
                current_best_y = initial_y
                if current_best_y is None:
                    bfc_ank = bfc_kp.get(f'{back_foot}_ankle')
                    initial_y = bfc_ank.get('y') if bfc_ank else None
                    current_best_y = initial_y
                lookahead_end = min(bfc_idx + 10, len(data) - 1)
                for la in range(bfc_idx + 1, lookahead_end + 1):
                    la_kp = data[la].get('keypoints', {})
                    la_back_heel = la_kp.get(f'{back_foot}_heel')
                    la_back_toe = la_kp.get(f'{back_foot}_foot_index')
                    if not la_back_toe:
                        continue
                    la_bhx = la_back_heel.get('x') if la_back_heel else None
                    la_btx = la_back_toe.get('x') if la_back_toe else None
                    if not ((_in_zone_x(la_bhx) if la_bhx is not None else False) or (_in_zone_x(la_btx) if la_btx is not None else False)):
                        continue
                    la_y = la_back_toe.get('y')
                    if la_y is None or current_best_y is None:
                        continue
                    if la_y > current_best_y:
                        current_best_y = la_y
                        current_best_idx = la
                # Shift only if improvement exceeds threshold (5 px)
                if current_best_idx != bfc_idx and current_best_y is not None and initial_y is not None and (current_best_y - initial_y) > 5:
                    phase_map[bfc_idx]['phase'] = 'unknown'
                    bfc_idx = current_best_idx
                    phase_map[bfc_idx]['phase'] = 'BFC'
                    phase_map[bfc_idx]['back_foot'] = back_foot
            else:
                # Fallback: if dynamic detection failed, use ankle height comparison at bound start
                # This is a simpler fallback that assigns based on which foot was elevated at bound start
                print("[DEBUG] Fallback BFC detection: dynamic detection failed")
                print(f"[DEBUG] Peak bound frame: {peak_bound_idx}")
                print(f"[DEBUG] Ground level reference: {ground_level_min_ref} pixels")
                kp_start = data[start_idx].get('keypoints', {})
                left_ankle_start = kp_start.get('left_ankle')
                right_ankle_start = kp_start.get('right_ankle')

                if left_ankle_start and right_ankle_start:
                    # Elevated foot (smaller y) becomes back foot
                    if left_ankle_start['y'] < right_ankle_start['y']:
                        back_foot = 'left'
                        front_foot = 'right'
                    else:
                        back_foot = 'right'
                        front_foot = 'left'

                    # Now search for BFC using the assigned back foot
                    for i in range(search_start, search_end):
                        frame_kp = data[i].get('keypoints', {})
                        back_ankle_kp = frame_kp.get(f'{back_foot}_ankle')
                        back_heel_kp = frame_kp.get(f'{back_foot}_heel')
                        back_toe_kp = frame_kp.get(f'{back_foot}_foot_index')
                        if not back_ankle_kp:
                            continue
                        # Zone enforcement for BFC: require heel or toe x in zone
                        bhx = back_heel_kp.get('x') if back_heel_kp else None
                        btx = back_toe_kp.get('x') if back_toe_kp else None
                        if not ((_in_zone_x(bhx) if bhx is not None else False) or (_in_zone_x(btx) if btx is not None else False)):
                            continue
                        back_ankle_y = back_ankle_kp.get('y')
                        back_heel_y = back_heel_kp.get('y') if back_heel_kp else None
                        back_toe_y = back_toe_kp.get('y') if back_toe_kp else None
                        if back_ankle_y is None:
                            continue
                        heel_touching = (back_heel_y is not None) and (back_heel_y >= ground_level_min_ref - 5)
                        toe_touching = (back_toe_y is not None) and (back_toe_y >= ground_level_min_ref - 5)
                        ankle_near_ground = back_ankle_y >= ground_level_min_ref - 25
                        if (heel_touching or toe_touching) and ankle_near_ground:
                            bfc_idx = i
                            # End bound at BFC: clear any bound labels at/after BFC
                            for k in range(bfc_idx, end_idx):
                                if phase_map[k]['phase'] == 'bound':
                                    phase_map[k]['phase'] = 'unknown'
                            end_idx = bfc_idx
                            # Initial BFC label
                            phase_map[bfc_idx]['phase'] = 'BFC'
                            phase_map[bfc_idx]['back_foot'] = back_foot
                            print(f"[BFC] fallback detected at frame {bfc_idx} using ankle height assignment")
                            # Lookahead refinement: up to next 10 frames, shift only if delta_y > 5 px
                            current_best_idx = bfc_idx
                            initial_y = back_toe_y
                            current_best_y = back_toe_y
                            lookahead_end = min(bfc_idx + 10, len(data) - 1)
                            for la in range(bfc_idx + 1, lookahead_end + 1):
                                la_kp = data[la].get('keypoints', {})
                                la_back_heel = la_kp.get(f'{back_foot}_heel')
                                la_back_toe = la_kp.get(f'{back_foot}_foot_index')
                                if not la_back_toe:
                                    continue
                                # Maintain zone requirement for stability
                                la_bhx = la_back_heel.get('x') if la_back_heel else None
                                la_btx = la_back_toe.get('x') if la_back_toe else None
                                if not ((_in_zone_x(la_bhx) if la_bhx is not None else False) or (_in_zone_x(la_btx) if la_btx is not None else False)):
                                    continue
                                la_y = la_back_toe.get('y')
                                if la_y is None:
                                    continue
                                if la_y > current_best_y:
                                    current_best_y = la_y
                                    current_best_idx = la
                            if current_best_idx != bfc_idx and current_best_y is not None and initial_y is not None and (current_best_y - initial_y) > 5:
                                # Shift BFC label forward
                                phase_map[bfc_idx]['phase'] = 'unknown'
                                bfc_idx = current_best_idx
                                phase_map[bfc_idx]['phase'] = 'BFC'
                                phase_map[bfc_idx]['back_foot'] = back_foot
                            break

    if bfc_idx is not None and front_foot is not None:
        # Freeze front/back roles at BFC using ankle heights (existing logic already set back_foot/front_foot)
        # Pin ground near BFC using back-ankle over a small temporal window
        bfc_kp = data[bfc_idx].get('keypoints', {})
        bfc_back_ankle_y = bfc_kp.get(f'{back_foot}_ankle', {}).get('y')
        # Compute a robust ground reference as median back-ankle y from [bfc-2, bfc+2]
        ys = []
        for k in range(max(0, bfc_idx - 2), min(len(data), bfc_idx + 3)):
            yk = data[k].get('keypoints', {}).get(f'{back_foot}_ankle', {})
            yv = yk.get('y') if yk else None
            if yv is not None:
                ys.append(yv)
        ground_level_min = (sorted(ys)[len(ys)//2] if ys else bfc_back_ankle_y)

        # Stabilization state between BFC and FFC
        cooldown = 3
        since_swap = cooldown
        prev_between = None

        # Search for FFC frame: primary (robust) within capped window, then fallback (current proximity/X-zone)
        min_frames_after_bfc = 2
        search_start = bfc_idx + min_frames_after_bfc
        # Estimate fps via timestamps around BFC to decide window cap
        frames_cap = 21
        if bfc_idx + 10 < len(data):
            ts0 = data[bfc_idx].get('timestamp')
            tsN = data[bfc_idx + 10].get('timestamp')
            if ts0 is not None and tsN is not None and (tsN - ts0) > 0:
                avg_dt = (tsN - ts0) / 10.0
                # 90fps ~ 11.1ms -> avg_dt <= 1/80 ≈ 12.5ms
                frames_cap = 30 if avg_dt is not None and avg_dt <= (1.0/80.0) else 21
        search_limit = min(len(data) - 1, bfc_idx + frames_cap)

        print("[DEBUG] FFC detection starting:")
        print(f"  BFC at frame {bfc_idx}, search from frame {search_start}")
        print(f"  Search limit: frame {search_limit} (frames_cap: {frames_cap})")
        print(f"  Back foot: {back_foot}, Front foot: {front_foot}")
        print(f"  Ground level reference: {ground_level_min}")

        # Primary robust detection: toe+heel, smooth w=3, STABLE band = 1 px, sustained >=3 after DOWN
        def _smooth3(arr):
            out = []
            for ii in range(len(arr)):
                win = [arr[jj] for jj in (ii-1, ii, ii+1) if 0 <= jj < len(arr) and arr[jj] is not None]
                out.append(sum(win)/len(win) if win else None)
            return out
        def _trend1(sm):
            vel = [None]
            for ii in range(1, len(sm)):
                a, b = sm[ii-1], sm[ii]
                vel.append(None if (a is None or b is None) else (b - a))
            tr = []
            for v in vel:
                if v is None:
                    tr.append('UNK')
                elif v > 1.0:
                    tr.append('DOWN')
                elif v < -1.0:
                    tr.append('UP')
                else:
                    tr.append('STABLE')
            return vel, tr

        robust_ffc_idx = None
        frames_win = list(range(max(search_start, 0), search_limit + 1))
        for part in (f'{front_foot}_foot_index', f'{front_foot}_heel'):
            ys = []
            for ii in frames_win:
                kp_i = data[ii].get('keypoints', {})
                pt = kp_i.get(part) or {}
                ys.append(pt.get('y'))
            sm = _smooth3(ys)
            vel, tr = _trend1(sm)
            for ii in range(1, len(tr) - 3):
                # first sustained STABLE (>=3) after a DOWN
                if tr[ii-1] == 'DOWN' and all(t == 'STABLE' for t in tr[ii:ii+3]):
                    cand_idx = frames_win[ii]
                    # Zone check via heel/toe x
                    kp_c = data[cand_idx].get('keypoints', {})
                    front_ankle = kp_c.get(f'{front_foot}_ankle', {})
                    front_heel = kp_c.get(f'{front_foot}_heel', {})
                    front_toe = kp_c.get(f'{front_foot}_foot_index', {})
                    fhx = front_heel.get('x') if front_heel else None
                    ftx = front_toe.get('x') if front_toe else None
                    if not ((_in_zone_x(fhx) if fhx is not None else False) or (_in_zone_x(ftx) if ftx is not None else False)):
                        continue
                    # Per-frame ground at candidate (median over [i-2, i+2] using back-foot heel/toe, fallback to ankle)
                    ys_i = []
                    for kk in range(max(0, cand_idx - 2), min(len(data), cand_idx + 3)):
                        kp_k = data[kk].get('keypoints', {})
                        bh = kp_k.get(f'{back_foot}_heel', {})
                        bt = kp_k.get(f'{back_foot}_foot_index', {})
                        bh_y = bh.get('y') if bh else None
                        bt_y = bt.get('y') if bt else None
                        cand_y = None
                        if bh_y is not None and bt_y is not None:
                            cand_y = max(bh_y, bt_y)
                        elif bh_y is not None:
                            cand_y = bh_y
                        elif bt_y is not None:
                            cand_y = bt_y
                        else:
                            ba = kp_k.get(f'{back_foot}_ankle', {})
                            cand_y = ba.get('y') if ba else None
                        if cand_y is not None:
                            ys_i.append(cand_y)
                    ground_i = (sorted(ys_i)[len(ys_i)//2] if ys_i else ground_level_min)
                    front_ankle_y = front_ankle.get('y')
                    front_heel_y = front_heel.get('y') if front_heel else None
                    front_toe_y = front_toe.get('y') if front_toe else None
                    heel_touching = (front_heel_y is not None) and (front_heel_y >= ground_i - 8)
                    toe_touching = (front_toe_y is not None) and (front_toe_y >= ground_i - 8)
                    ankle_near = (front_ankle_y is not None) and (front_ankle_y >= ground_i - 25)
                    if ankle_near and (heel_touching or toe_touching):
                        robust_ffc_idx = cand_idx
                        break
            if robust_ffc_idx is not None:
                break

        if robust_ffc_idx is not None:
            ffc_idx = robust_ffc_idx
            phase_map[ffc_idx]['phase'] = 'FFC'
            phase_map[ffc_idx]['front_foot'] = front_foot
            print(f"[FFC] primary detected at frame {ffc_idx}")
            print("[DEBUG] FFC detection details:")
            kp_ffc = data[ffc_idx].get('keypoints', {})
            front_ankle = kp_ffc.get(f'{front_foot}_ankle')
            front_heel = kp_ffc.get(f'{front_foot}_heel')
            front_toe = kp_ffc.get(f'{front_foot}_foot_index')
            if front_ankle:
                print(f"  Front ankle Y: {front_ankle.get('y')}, Distance from ground: {abs(front_ankle.get('y', 0) - ground_level_min):.1f}")
            if front_heel:
                print(f"  Front heel Y: {front_heel.get('y')}, Distance from ground: {abs(front_heel.get('y', 0) - ground_level_min):.1f}")
            if front_toe:
                print(f"  Front toe Y: {front_toe.get('y')}, Distance from ground: {abs(front_toe.get('y', 0) - ground_level_min):.1f}")
            # annotate contact type
            kp_c = data[ffc_idx].get('keypoints', {})
            f_heel = kp_c.get(f'{front_foot}_heel', {})
            f_toe = kp_c.get(f'{front_foot}_foot_index', {})
            fy_h = f_heel.get('y') if f_heel else None
            fy_t = f_toe.get('y') if f_toe else None
            phase_map[ffc_idx]['markers'] = phase_map[ffc_idx].get('markers', [])
            if 'FFC' not in phase_map[ffc_idx]['markers']:
                phase_map[ffc_idx]['markers'].append('FFC')
            if fy_h is not None and fy_t is not None and abs(fy_h - fy_t) <= 2:
                phase_map[ffc_idx]['contact_type'] = 'flat'
            elif fy_h is not None and (fy_t is None or fy_h >= fy_t):
                phase_map[ffc_idx]['contact_type'] = 'heel_first'
            else:
                phase_map[ffc_idx]['contact_type'] = 'toe_first'
        else:
            # Fallback: current proximity/X-zone logic (uncapped range)
            search_end = len(data)
        for i in range(search_start, search_end):
            # Enforce delivery zone during FFC search
            midx = _shoulder_mid_x(data[i])
            if not _in_zone_x(midx):
                prev_between = data[i].get('keypoints', {})
                continue

            # Stabilize L/R for ankles/knees/hips only between BFC and FFC
            cur_kp = data[i].get('keypoints', {})
            stab_kp, swapped = _stabilize_lr_between(prev_between, cur_kp, swap_margin=0.12)
            prev_between = stab_kp
            since_swap = 0 if swapped else min(cooldown, since_swap + 1)
            if since_swap < cooldown:
                continue

            front_ankle = stab_kp.get(f'{front_foot}_ankle', {})
            front_heel = stab_kp.get(f'{front_foot}_heel', {})
            front_toe = stab_kp.get(f'{front_foot}_foot_index', {})
            back_toe = stab_kp.get(f'{back_foot}_foot_index', {})

            front_ankle_y = front_ankle.get('y')
            if front_ankle_y is None:
                continue
            front_heel_y = front_heel.get('y') if front_heel else None
            front_toe_y = front_toe.get('y') if front_toe else None

            # Compute per-frame ground using back-foot toe/heel (whichever is lower y),
            # median over [i-2, i+2]. Fallback to ankle-based if toe/heel unavailable.
            ys_i = []
            for kk in range(max(0, i - 2), min(len(data), i + 3)):
                kp_k = data[kk].get('keypoints', {})
                bh = kp_k.get(f'{back_foot}_heel', {})
                bt = kp_k.get(f'{back_foot}_foot_index', {})
                bh_y = bh.get('y') if bh else None
                bt_y = bt.get('y') if bt else None
                cand = None
                if bh_y is not None and bt_y is not None:
                    cand = max(bh_y, bt_y)  # larger y is closer to ground in image coords
                elif bh_y is not None:
                    cand = bh_y
                elif bt_y is not None:
                    cand = bt_y
                else:
                    ba = kp_k.get(f'{back_foot}_ankle', {})
                    cand = ba.get('y') if ba else None
                if cand is not None:
                    ys_i.append(cand)
            ground_level_min_i = (sorted(ys_i)[len(ys_i)//2] if ys_i else ground_level_min)

            # Check for ground contact using per-frame ground
            if front_heel_y is not None and front_toe_y is not None:
                heel_touching = front_heel_y >= ground_level_min_i - 8
                toe_touching = front_toe_y >= ground_level_min_i - 8
                ankle_near_ground = front_ankle_y >= ground_level_min_i - 25
                if (heel_touching or toe_touching) and ankle_near_ground:
                    ffc_idx = i
                    phase_map[ffc_idx]['phase'] = 'FFC'
                    phase_map[ffc_idx]['front_foot'] = front_foot
                    print(f"[FFC] fallback detected at frame {ffc_idx}")
                    phase_map[ffc_idx]['markers'] = phase_map[ffc_idx].get('markers', [])
                    if 'FFC' not in phase_map[ffc_idx]['markers']:
                        phase_map[ffc_idx]['markers'].append('FFC')
                    if heel_touching and toe_touching:
                        phase_map[ffc_idx]['contact_type'] = 'flat'
                    elif heel_touching:
                        phase_map[ffc_idx]['contact_type'] = 'heel_first'
                    else:
                        phase_map[ffc_idx]['contact_type'] = 'toe_first'
                    # Stop searching after the first FFC is found to avoid multiple FFC labels
                    break

    if ffc_idx is not None and back_foot is not None:
        # New logic: detect release when the wrist is inside a ±30° cone around
        # the vertical from the shoulder (overhead), combined with wrist velocity.
        # Fallback to the previous velocity-only approach if the cone condition
        # is never satisfied.

        # Helper to compute "inside cone" condition for a given frame index
        def inside_overhead_cone(frame_index: int) -> bool:
            frame_kp = data[frame_index].get('keypoints', {})
            shoulder = frame_kp.get(f'{back_foot}_shoulder')
            wrist = frame_kp.get(f'{back_foot}_wrist')
            if not shoulder or not wrist:
                return False
            dx = wrist['x'] - shoulder['x']
            dy = wrist['y'] - shoulder['y']
            # Overhead requires wrist to be above shoulder (smaller y in image coords)
            if wrist['y'] >= shoulder['y']:
                return False
            length = math.hypot(dx, dy)
            if length == 0:
                return False
            # Angle from vertical up (0° means perfectly vertical upward)
            # Vertical up vector is (0, -1) in image coordinates
            cos_theta = max(-1.0, min(1.0, (-dy) / length))
            angle_deg = math.degrees(math.acos(cos_theta))
            return angle_deg <= 30.0

        # Search window: up to 1.5 seconds AND 31 frames after FFC
        cone_indices = []
        max_vel_in_cone = -1.0
        max_vel_in_cone_idx_prev = None  # we will mark the previous frame as release

        print("[DEBUG] Release detection starting:")
        print(f"  FFC at frame {ffc_idx}, searching for release after FFC")
        print("  Search window: 1.5 seconds OR 31 frames after FFC")

        i = ffc_idx + 1
        while i < len(data) and (data[i]['timestamp'] - data[ffc_idx]['timestamp']) <= 1.5 and (i - ffc_idx) <= 31:
            if inside_overhead_cone(i):
                cone_indices.append(i)
                # If consecutive frames are inside the cone, evaluate velocity
                if i - 1 >= 0 and inside_overhead_cone(i - 1):
                    p1 = data[i-1]['keypoints'].get(f'{back_foot}_wrist')
                    p2 = data[i]['keypoints'].get(f'{back_foot}_wrist')
                    if p1 and p2:
                        vel = math.hypot(p2['x'] - p1['x'], p2['y'] - p1['y'])
                        if vel > max_vel_in_cone:
                            max_vel_in_cone = vel
                            max_vel_in_cone_idx_prev = i - 1
            i += 1

        if max_vel_in_cone_idx_prev is not None:
            # Use the frame just before peak wrist velocity, while still inside the cone
            release_idx = max_vel_in_cone_idx_prev
            phase_map[release_idx]['phase'] = 'release'
            print(f"[RELEASE] primary (cone+velocity) detected at frame {release_idx}")
            print("[DEBUG] Release detection details:")
            print(f"  Max velocity in cone: {max_vel_in_cone:.2f}")
            print(f"  Cone indices found: {len(cone_indices)} frames")
        elif cone_indices:
            # Fallback: first entry into the cone
            release_idx = cone_indices[0]
            phase_map[release_idx]['phase'] = 'release'
            print(f"[RELEASE] fallback A (first-in-cone) detected at frame {release_idx}")
            print("[DEBUG] Release detection details:")
            print("  Using first frame in cone (no velocity peak found)")
            print(f"  Cone indices found: {len(cone_indices)} frames")
        else:
            # Final fallback: original velocity-only approach within 1.5s AND 31 frames window
            max_vel, max_vel_idx = -1.0, -1
            for j in range(ffc_idx + 1, len(data)):
                if data[j]['timestamp'] - data[ffc_idx]['timestamp'] > 1.5 or (j - ffc_idx) > 31:
                    break
                p1 = data[j-1]['keypoints'].get(f'{back_foot}_wrist')
                p2 = data[j]['keypoints'].get(f'{back_foot}_wrist')
                if p1 and p2:
                    vel = math.hypot(p2['x'] - p1['x'], p2['y'] - p1['y'])
                    if vel > max_vel:
                        max_vel, max_vel_idx = vel, j
            if max_vel_idx != -1:
                release_idx = max_vel_idx - 1
                phase_map[release_idx]['phase'] = 'release'
                print(f"[RELEASE] fallback B (velocity-only) detected at frame {release_idx}")
            else:
                release_idx = None  # No release phase assigned if not within 1.5 seconds or 31 frames

    if bfc_idx is not None and release_idx is not None:
        for i in range(bfc_idx + 1, release_idx):
            # Skip FFC frame if it lies within this range
            if i == (ffc_idx or -1):
                continue
            if phase_map[i]['phase'] == 'unknown':
                # Only label delivery_stride if shoulder midpoint x is inside the zone
                midx = _shoulder_mid_x(data[i])
                if _in_zone_x(midx):
                    phase_map[i]['phase'] = 'delivery_stride'

    if release_idx is not None:
        for i in range(release_idx + 1, len(data)):
            if data[i].get('keypoints'):
                phase_map[i]['phase'] = 'follow_through'

    if start_idx is not None:
        # Label continuous frames with keypoints before start_idx as run_up
        i = start_idx - 1
        while i >= 0 and data[i].get('keypoints'):
            phase_map[i]['phase'] = 'run_up'
            i -= 1
        # Also label frames from 0 to i (inclusive) if they have keypoints
        for j in range(i + 1):
            if data[j].get('keypoints'):
                phase_map[j]['phase'] = 'run_up'

    # --- Fix runup phases for side view if needed ---
    # Check if frames before bound are labeled as unknown or if run_up already exists
    frames_before_bound_are_unknown = True
    has_runup_before_bound = False
    if start_idx is not None:
        for i in range(start_idx):
            if phase_map[i].get('phase') == 'run_up':
                has_runup_before_bound = True
                frames_before_bound_are_unknown = False
                break
            elif phase_map[i].get('phase') != 'unknown':
                frames_before_bound_are_unknown = False
                break

    # If frames before bound are unknown, label first 4 bound frames with keypoints as run_up
    if frames_before_bound_are_unknown and start_idx is not None:
        bound_count = 0
        for i in range(start_idx, len(phase_map)):
            if phase_map[i].get('phase') == 'bound' and bound_count < 4:
                # Check if keypoints are not empty
                if data[i].get('keypoints') and len(data[i].get('keypoints', {})) > 0:
                    phase_map[i]['phase'] = 'run_up'
                    bound_count += 1
                    print(f"Fixed: Labeled frame {i} as run_up")
            elif phase_map[i].get('phase') == 'bound':
                break

        # Label all frames before start_idx as unknown
        for i in range(start_idx):
            phase_map[i]['phase'] = 'unknown'

        print(f"Runup fixing completed: {bound_count} frames labeled as run_up")
    elif has_runup_before_bound:
        print("Run_up phases already exist before bound - no fixing needed")

    # --- Ensure all frames before first run_up are unknown ---
    first_runup_idx = None
    for i, frame in enumerate(phase_map):
        if frame.get('phase') == 'run_up':
            first_runup_idx = i
            break

    if first_runup_idx is not None:
        # Label all frames before the first run_up as unknown
        for i in range(first_runup_idx):
            phase_map[i]['phase'] = 'unknown'
        print(f"Labeled frames 0 to {first_runup_idx-1} as unknown")

    print(f"Phase detection complete. BFC: {bfc_idx}, FFC: {ffc_idx}, Release: {release_idx}")

    # --- Synchronization Step ---
    output_paths = []
    for file_path in all_keypoint_paths:
        with open(file_path, 'r') as f:
            view_data = json.load(f)

        # Add the synchronized phase information to each frame
        for i, frame in enumerate(view_data):
            if i < len(phase_map):
                frame.update(phase_map[i])

        base, ext = os.path.splitext(os.path.basename(file_path))
        output_path = os.path.join(output_dir, f"{base.replace('_keypoints', '')}_phased.json")

        with open(output_path, 'w') as f:
            json.dump(view_data, f, indent=2)
        output_paths.append(output_path)

    return output_paths

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python phase.py <master_keypoints_json> <other_keypoints_json_1> [other_keypoints_json_2]...")
        sys.exit(1)
    master_path = sys.argv[1]
    all_paths = sys.argv[1:]
    detect_and_synchronize_phases(master_path, all_paths)
