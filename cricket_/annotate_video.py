import cv2
import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import math

def draw_internal_knee_angle_arc(frame, hip, knee, ankle, color, radius=36):
    """
    Draw an arc showing the internal angle at the knee joint.
    This correctly visualizes the angle calculated by the calculate_angle function.
    """
    # Calculate the internal angle at the knee joint
    # Vector from knee to hip
    hip_vector = (hip['x'] - knee['x'], hip['y'] - knee['y'])
    # Vector from knee to ankle
    ankle_vector = (ankle['x'] - knee['x'], ankle['y'] - knee['y'])

    # Calculate the internal angle using the same method as calculate_angle function
    dot_product = hip_vector[0] * ankle_vector[0] + hip_vector[1] * ankle_vector[1]
    hip_magnitude = math.sqrt(hip_vector[0]**2 + hip_vector[1]**2)
    ankle_magnitude = math.sqrt(ankle_vector[0]**2 + ankle_vector[1]**2)

    if hip_magnitude > 0 and ankle_magnitude > 0:
        cos_angle = dot_product / (hip_magnitude * ankle_magnitude)
        cos_angle = max(-1.0, min(1.0, cos_angle))
        # internal_angle = math.degrees(math.acos(cos_angle))  # Not used in visualization

        # Calculate the angle between the two vectors for arc drawing
        angle1 = math.degrees(math.atan2(hip_vector[1], hip_vector[0]))
        angle2 = math.degrees(math.atan2(ankle_vector[1], ankle_vector[0]))

        # Normalize angles to [0, 360)
        def _norm(a):
            a = a % 360.0
            return a if a >= 0 else a + 360.0

        angle1 = _norm(angle1)
        angle2 = _norm(angle2)

        # Calculate the smaller angle between the two vectors
        angle_diff = abs(angle2 - angle1)
        if angle_diff > 180:
            angle_diff = 360 - angle_diff

        # Determine start and end angles for the internal angle arc
        if angle_diff <= 180:
            # Draw the internal angle (smaller arc)
            start_ang = min(angle1, angle2)
            end_ang = max(angle1, angle2)
        else:
            # Draw the internal angle (smaller arc) - need to go the other way
            start_ang = max(angle1, angle2)
            end_ang = min(angle1, angle2) + 360

        # Center the arc at the knee keypoint
        arc_center_x = int(knee['x'])
        arc_center_y = int(knee['y'])

        # Build arc polygon points and include center to create a wedge
        s = int(round(start_ang))
        e = int(round(end_ang))
        if e <= s:
            e += 360
        arc_pts = cv2.ellipse2Poly((arc_center_x, arc_center_y), (radius, radius), 0, s, e, 2)
        if len(arc_pts) >= 2:
            wedge = np.vstack([[(arc_center_x, arc_center_y)], arc_pts]).astype(np.int32)
            overlay = frame.copy()
            cv2.fillConvexPoly(overlay, wedge, color)
            cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)
            # Border along the arc
            cv2.ellipse(frame, (arc_center_x, arc_center_y), (radius, radius), 0, s, e, color, 3, cv2.LINE_AA)

        return True
    return False

# --- Theme Constants (BGR) ---
ORANGE = (15, 88, 226)      # #e2580f in BGR
DARK_GRAY = (99, 99, 102)   # slightly reddish gray in BGR (RGB ~ #666363)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

# HUD Color Palette - Professional Sports Analytics Theme
HUD_ORANGE = (15, 88, 226)  # #e2580f in BGR
HUD_BLACK = (0, 0, 0)       # #000000
HUD_WHITE = (255, 255, 255) # #ffffff
HUD_DARK_GRAY = (51, 51, 51) # #333333 in BGR
HUD_LIGHT_GRAY = (128, 128, 128) # #808080 in BGR

# HUD Theme Constants
HUD_CORNER_RADIUS = 12
HUD_CARD_PADDING = 8  # Reduced padding for tighter layout
HUD_BADGE_PADDING = (14, 8)  # (horizontal, vertical) - asymmetric padding handled in calculation
HUD_BORDER_WIDTH = 2
HUD_SHADOW_OFFSET = 5
HUD_SHADOW_BLUR = 8

# Metric box styles
# Allowed styles:
# - 'black_orange'  -> Black box + Orange text (orange border)
# - 'orange_black'  -> Orange box + Black text (black border)
# - 'white_black_orange_border' -> White box + Black text + Orange border

# Per-metric box style overrides (fallback is 'orange_black')
METRIC_BOX_STYLE = {
    'bound_flight_time': 'black_orange',
    'ffc_to_release_time': 'black_orange',
}

# Phase-based box style
PHASE_BOX_STYLE = {
    'run_up': 'white_black_orange_border',
    'bound': 'black_orange',
    'bfc': 'black_orange',
    'ffc': 'black_orange',
    'delivery_stride': 'orange_black',
    'release': 'black_orange',
    'follow_through': 'orange_black',
    'unknown': 'orange_black'
}

# Global helper functions for modern styling
def _neon_color(bgr):
    """Convert BGR color to neon version for glow effects."""
    color = np.uint8([[list(bgr)]])
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[0, 0]
    s = min(255, int(s) + 120)
    v = min(255, int(v) + 80)
    hsv[0, 0] = (h, s, v)
    neon = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(neon[0]), int(neon[1]), int(neon[2]))

def _draw_glow(img, rect_coords, border_bgr, thickness_px=8, alpha=0.3):
    """Draw glow effect around rectangle coordinates."""
    gx1, gy1, gx2, gy2 = rect_coords
    overlay = img.copy()
    neon = _neon_color(border_bgr)
    # Draw rounded rectangle glow
    cv2.rectangle(overlay, (gx1, gy1), (gx2, gy2), neon, thickness_px)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def _draw_rounded_box(img, rect_coords, fill_bgr, border_bgr, alpha=0.95):
    """Draw a rounded rectangle with PIL for smooth edges."""
    fx1, fy1, fx2, fy2 = rect_coords
    # Calculate adaptive corner radius
    box_height = fy2 - fy1
    corner_radius = min(12, box_height // 4)

    try:
        # Convert to PIL for rounded rectangle
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # Convert BGR to RGB
        fill_rgb = (int(fill_bgr[2]), int(fill_bgr[1]), int(fill_bgr[0]))
        border_rgb = (int(border_bgr[2]), int(border_bgr[1]), int(border_bgr[0]))

        # Draw rounded rectangle
        draw.rounded_rectangle([fx1, fy1, fx2, fy2], radius=corner_radius,
                             fill=fill_rgb, outline=border_rgb, width=2)

        # Convert back to OpenCV
        result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # Apply alpha blending
        cv2.addWeighted(result, alpha, img, 1 - alpha, 0, img)
    except Exception:
        # Fallback to regular rectangle
        overlay = img.copy()
        cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), fill_bgr, -1)
        cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), border_bgr, 2)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def _draw_metric_box(frame, rect, text, style, font_scale, thickness):
    """Draw a modern rounded metric label box according to style and render text via draw_text.
    rect: (x1, y1, x2, y2)
    style: one of the styles listed above
    """
    x1, y1, x2, y2 = rect
    style = style or 'orange_black'
    if style == 'black_orange':
        # Black fill, orange border, orange text
        _draw_glow(frame, (x1, y1, x2, y2), ORANGE)
        _draw_rounded_box(frame, (x1, y1, x2, y2), BLACK, ORANGE)
        # Center text in box
        text_w, text_h = get_text_size(text, font_scale=font_scale, thickness=thickness)
        text_x = x1 + (x2 - x1 - text_w) // 2
        text_y = y2 - (y2 - y1 - text_h) // 2
        draw_text(frame, text, (text_x, text_y), font_scale=font_scale, color=ORANGE, thickness=thickness, bold=True)
    elif style == 'white_black_orange_border':
        # White fill, orange border, black text
        _draw_glow(frame, (x1, y1, x2, y2), ORANGE)
        _draw_rounded_box(frame, (x1, y1, x2, y2), WHITE, ORANGE)
        # Center text in box
        text_w, text_h = get_text_size(text, font_scale=font_scale, thickness=thickness)
        text_x = x1 + (x2 - x1 - text_w) // 2
        text_y = y2 - (y2 - y1 - text_h) // 2
        draw_text(frame, text, (text_x, text_y), font_scale=font_scale, color=BLACK, thickness=thickness, bold=True)
    else:  # 'orange_black' default
        # Orange fill, black border, black text
        _draw_glow(frame, (x1, y1, x2, y2), ORANGE)
        _draw_rounded_box(frame, (x1, y1, x2, y2), ORANGE, BLACK)
        # Center text in box
        text_w, text_h = get_text_size(text, font_scale=font_scale, thickness=thickness)
        text_x = x1 + (x2 - x1 - text_w) // 2
        text_y = y2 - (y2 - y1 - text_h) // 2
        draw_text(frame, text, (text_x, text_y), font_scale=font_scale, color=BLACK, thickness=thickness, bold=True)

# Font paths for presentation-grade typography
FONT_PATH_REGULAR = os.path.join(os.path.dirname(__file__), 'InriaSans-Regular.ttf')
FONT_PATH_BOLD = os.path.join(os.path.dirname(__file__), 'InriaSans-Bold.ttf')

def _get_pil_font(font_scale: float, bold: bool = False):
    """Return a PIL ImageFont matching our scale, with graceful fallback."""
    # Map font_scale roughly to pixel height similar to previous logic
    font_height = int(round(28 * font_scale))
    font_height = max(font_height, 12)

    # Try bold font first if requested
    if bold:
        try:
            if os.path.exists(FONT_PATH_BOLD):
                return ImageFont.truetype(FONT_PATH_BOLD, size=font_height)
        except Exception:
            pass

    # Fallback to regular font
    try:
        if os.path.exists(FONT_PATH_REGULAR):
            return ImageFont.truetype(FONT_PATH_REGULAR, size=font_height)
    except Exception:
        pass

    return ImageFont.load_default()

def _get_rounded_rectangle_mask(size, radius):
    """Create a rounded rectangle mask for smooth corners."""
    width, height = size
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([0, 0, width, height], radius=radius, fill=255)
    return mask

def draw_text(img, text, org, font_scale=0.8, color=WHITE, thickness=2, bold=False):
    """Draw text using Pillow (PIL), falling back to cv2 if PIL fails.

    Note: thickness is approximated via stroke; visual weight comes from font size.
    """
    x, y = org
    try:
        font = _get_pil_font(font_scale, bold=bold)
        # Convert BGR (OpenCV) to RGB (PIL)
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        # Convert BGR color tuple to RGB for PIL
        rgb = (int(color[2]), int(color[1]), int(color[0]))
        # Compute bbox to translate from baseline (OpenCV) to top-left (PIL)
        bbox = ImageDraw.Draw(Image.new('RGB', (1, 1))).textbbox((0, 0), text, font=font)
        text_h = bbox[3] - bbox[1]
        # OpenCV expects (x, baseline_y); PIL expects (x, top_y)
        top_y = y - text_h
        # Draw plain text (no stroke)
        draw.text((x, top_y), text, fill=rgb, font=font)
        # Convert back to BGR and write in-place
        rendered = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        img[:, :, :] = rendered
    except Exception:
        # Fallback to OpenCV text if PIL fails
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

def draw_text_stroked(img, text, org, font_scale=0.8, color=WHITE, stroke_color=BLACK, stroke_width=1):
    """Draw text with a 1px stroke. Used only for metric boxes."""
    x, y = org
    try:
        font = _get_pil_font(font_scale)
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        rgb = (int(color[2]), int(color[1]), int(color[0]))
        stroke_rgb = (int(stroke_color[2]), int(stroke_color[1]), int(stroke_color[0]))
        bbox = ImageDraw.Draw(Image.new('RGB', (1, 1))).textbbox((0, 0), text, font=font, stroke_width=max(0, stroke_width))
        text_h = bbox[3] - bbox[1]
        top_y = y - text_h
        draw.text((x, top_y), text, fill=rgb, font=font, stroke_width=max(0, stroke_width), stroke_fill=stroke_rgb)
        rendered = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        img[:, :, :] = rendered
    except Exception:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)

def get_text_size(text, font_scale=0.8, thickness=2, bold=False):
    """Measure text size using Pillow (PIL), fallback to cv2.getTextSize."""
    try:
        font = _get_pil_font(font_scale, bold=bold)
        # Create a tiny dummy image to compute text bounding box
        dummy = Image.new('RGB', (10, 10), (0, 0, 0))
        draw = ImageDraw.Draw(dummy)
        # textbbox returns (left, top, right, bottom)
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return (w, h)
    except Exception:
        size, baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        return (size[0], size[1] + baseline)

def draw_branding_watermark(frame):
    """Draw FORGEON branding watermark at bottom-right corner."""
    try:
        height, width = frame.shape[:2]
        watermark_text = "FORGEON"

        # Position at bottom-right with padding
        padding = 20
        x = width - 200  # Reserve space for watermark
        y = height - padding

        # Draw semi-transparent background
        text_w, text_h = get_text_size(watermark_text, font_scale=0.7, bold=True)
        bg_x1 = x - 10
        bg_y1 = y - text_h - 5
        bg_x2 = x + text_w + 10
        bg_y2 = y + 5

        # Create rounded background
        overlay = frame.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Draw watermark text (centered in background)
        text_x = bg_x1 + (bg_x2 - bg_x1 - text_w) // 2
        text_y = bg_y1 + (bg_y2 - bg_y1 + text_h) // 2  # Vertical center
        draw_text(frame, watermark_text, (text_x, text_y), font_scale=0.7, color=(255, 255, 255), bold=True)
    except Exception:
        pass  # Fail silently for branding

def draw_phase_badge(frame, phase_name="RUN-UP", position=(30, 30)):
    """Draw a modern HUD-style phase badge in top-left corner.

    Args:
        frame: OpenCV frame
        phase_name: Phase name to display (will be converted to uppercase)
        position: (x, y) position for the badge
    """
    try:
        x, y = position
        phase_text = phase_name.upper()

        # Get text dimensions
        font_scale = 1.0
        text_w, text_h = get_text_size(phase_text, font_scale=font_scale, bold=True)

        # Calculate badge dimensions with asymmetric padding (minimal top, generous bottom)
        pad_h, pad_v = HUD_BADGE_PADDING
        badge_w = text_w + (pad_h * 2)
        # Minimal padding at top, much more at bottom for text baseline clearance
        badge_h = text_h + (pad_v // 2) + (pad_v * 3)  # pad_v//2 at top, 3*pad_v at bottom

        # Badge coordinates
        badge_x1 = x
        badge_y1 = y
        badge_x2 = x + badge_w
        badge_y2 = y + badge_h

        # Draw glow effect
        _draw_glow(frame, (badge_x1, badge_y1, badge_x2, badge_y2), HUD_ORANGE,
                  thickness_px=6, alpha=0.4)

        # Draw rounded badge background
        _draw_rounded_box(frame, (badge_x1, badge_y1, badge_x2, badge_y2),
                         HUD_BLACK, HUD_ORANGE, alpha=0.95)

        # Draw phase text (left-aligned, positioned with minimal top, generous bottom)
        text_x = x + pad_h  # Left-aligned with horizontal padding
        # Position text with minimal top padding, generous bottom clearance
        text_y = y + (pad_v // 2) + text_h  # minimal top padding, text_h for baseline
        draw_text(frame, phase_text, (text_x, text_y), font_scale=font_scale,
                 color=HUD_ORANGE, bold=True)

    except Exception:
        # Fallback to simple text
        draw_text(frame, phase_name, position, font_scale=1.0, color=HUD_ORANGE, bold=True)

def draw_metric_card(frame, title="Metric", value="0.0", position=(30, 110), icon_path=None, fixed_size=None, use_white_theme=True):
    """Draw a professional HUD-style metric card.

    Args:
        frame: OpenCV frame
        title: Metric label (e.g., "Approach Speed")
        value: Metric value (e.g., "26.1 km/h")
        position: (x, y) position for the card
        icon_path: Optional path to icon image
        fixed_size: Optional (width, height) tuple for fixed card size
    """
    try:
        x, y = position

        # Get text dimensions with adaptive font scales for fixed size cards
        if fixed_size:
            # Use smaller font scales for fixed size cards to prevent overflow
            title_font_scale = 0.571  # 16px height (16/28)
            value_font_scale = 0.7
        else:
            title_font_scale = 0.7
            value_font_scale = 1.0

        # Truncate long titles to fit in fixed size cards
        if fixed_size:
            card_w, card_h = fixed_size
            max_title_width = card_w - (HUD_CARD_PADDING * 2)

            # Check if title fits, if not truncate it
            title_w, title_h = get_text_size(title, font_scale=title_font_scale, bold=True)
            if title_w > max_title_width:
                # Truncate title with ellipsis
                while title_w > max_title_width and len(title) > 3:
                    title = title[:-1]
                    title_w, title_h = get_text_size(title + "...", font_scale=title_font_scale, bold=True)
                title = title + "..."
        else:
            title_w, title_h = get_text_size(title, font_scale=title_font_scale, bold=True)

        value_w, value_h = get_text_size(value, font_scale=value_font_scale, bold=True)

        # Calculate card dimensions
        if fixed_size:
            card_w, card_h = fixed_size
        else:
            card_w = max(title_w, value_w) + (HUD_CARD_PADDING * 2)
            card_h = title_h + value_h + (HUD_CARD_PADDING * 2) + 8  # 8px between lines

        # Card coordinates
        card_x1 = x
        card_y1 = y
        card_x2 = x + card_w
        card_y2 = y + card_h

        # Draw drop shadow
        shadow_x1 = card_x1 + HUD_SHADOW_OFFSET
        shadow_y1 = card_y1 + HUD_SHADOW_OFFSET
        shadow_x2 = card_x2 + HUD_SHADOW_OFFSET
        shadow_y2 = card_y2 + HUD_SHADOW_OFFSET

        # Create shadow overlay with rounded rectangle to match the card
        _draw_rounded_box(frame, (shadow_x1, shadow_y1, shadow_x2, shadow_y2),
                         HUD_LIGHT_GRAY, HUD_LIGHT_GRAY, alpha=0.3)

        # Draw rounded card background with alternating theme
        if use_white_theme:
            # White theme: white background, orange border
            _draw_rounded_box(frame, (card_x1, card_y1, card_x2, card_y2),
                             HUD_WHITE, HUD_ORANGE, alpha=0.9)
        else:
            # Orange-black theme: black background, orange border
            _draw_rounded_box(frame, (card_x1, card_y1, card_x2, card_y2),
                             HUD_BLACK, HUD_ORANGE, alpha=0.9)

        # Calculate vertical positioning for proper centering
        total_text_height = title_h + value_h + 8  # 8px spacing between lines
        start_y = y + (card_h - total_text_height) // 2

        # Draw title and value with alternating theme colors
        title_x = x + (card_w - title_w) // 2
        title_y = start_y + title_h
        value_x = x + (card_w - value_w) // 2
        value_y = title_y + value_h + 8  # 8px spacing

        if use_white_theme:
            # White theme: dark gray title, orange value
            draw_text(frame, title, (title_x, title_y), font_scale=title_font_scale,
                     color=HUD_DARK_GRAY, bold=True)
            draw_text(frame, value, (value_x, value_y), font_scale=value_font_scale,
                     color=HUD_ORANGE, bold=True)
        else:
            # Orange-black theme: white title, orange value
            draw_text(frame, title, (title_x, title_y), font_scale=title_font_scale,
                     color=HUD_WHITE, bold=True)
            draw_text(frame, value, (value_x, value_y), font_scale=value_font_scale,
                     color=HUD_ORANGE, bold=True)

    except Exception:
        # Fallback to simple text
        draw_text(frame, f"{title}: {value}", position, font_scale=0.8, color=HUD_ORANGE, bold=True)


def calculate_sync_timing_data(all_video_paths, all_keypoints_paths, all_metrics_paths, all_views):
    """
    Calculate synchronized timing data for multi-view video annotation.
    Returns timing data that ensures all videos have the same duration and are synchronized.
    """
    if not all_video_paths or not all_keypoints_paths or not all_views:
        return None
    
    # Find side view index for master timing
    side_view_idx = None
    for i, view in enumerate(all_views):
        if view == 'side':
            side_view_idx = i
            break
    
    if side_view_idx is None:
        # Use first view as master when side view is not in the provided views
        side_view_idx = 0
    
    # Load side view keypoints to find runup start
    side_keypoints_path = all_keypoints_paths[side_view_idx]
    with open(side_keypoints_path, 'r') as f:
        side_keypoints_data = json.load(f)
    
    # Find runup start frame in side view
    master_start_frame = 0
    for i, frame_data in enumerate(side_keypoints_data):
        phase = frame_data.get('phase')
        if isinstance(phase, str) and phase.lower() == 'run_up':
            master_start_frame = i
            break
    
    # Load side view metrics to calculate slow motion factors
    side_metrics_path = all_metrics_paths[side_view_idx] if all_metrics_paths else None
    frame_timings = {}
    
    if side_metrics_path and os.path.exists(side_metrics_path):
        with open(side_metrics_path, 'r') as f:
            side_metrics_data = json.load(f)
        
        # Calculate slow motion factors for each frame
        for frame_idx in range(len(side_keypoints_data)):
            slomo_factor = 1  # Default: no slow motion
            
            # Check for bound phase slow motion
            if frame_idx < len(side_keypoints_data):
                phase = side_keypoints_data[frame_idx].get('phase')
                if isinstance(phase, str) and phase.lower() == 'bound':
                    slomo_factor = 25  # 25 frames slow motion for bound phase
            
            # Check for metrics that need slow motion
            for metric_name, metric_info in side_metrics_data.items():
                if not isinstance(metric_info, dict):
                    continue
                
                metric_frame = metric_info.get('frame')
                if metric_frame == frame_idx:
                    if metric_name == 'bound_flight_time':
                        slomo_factor = max(slomo_factor, 45)  # 0.5 seconds at 90fps
                    elif metric_name == 'ffc_to_release_time':
                        slomo_factor = max(slomo_factor, 60)  # 0.67 seconds at 90fps (60/90 = 0.67s)
                    else:
                        # Other metrics: 1.5 seconds pause for 90fps
                        slomo_factor = max(slomo_factor, 135)  # 1.5 seconds at 90fps (135/90 = 1.5s)
            
            if slomo_factor > 1:
                frame_timings[frame_idx] = {'slomo_factor': slomo_factor}
    
    return {
        'master_start_frame': master_start_frame,
        'frame_timings': frame_timings
    }

def draw_knee_trail(frame, trail_data, current_frame_idx, color=(0, 255, 0)):
    """
    Draw fading trail of hip-knee-ankle lines for knee movement analysis.
    trail_data: list of dicts with 'frame', 'hip', 'knee', 'ankle' coordinates
    current_frame_idx: current frame being processed
    color: base color for the trail
    """
    if not trail_data:
        return

    # Find frames in trail that are <= current_frame_idx
    valid_trail = [t for t in trail_data if t['frame'] <= current_frame_idx]
    if not valid_trail:
        return

    # Draw trail with fading effect (oldest faint, newest solid)
    for i, trail_point in enumerate(valid_trail):
        # Calculate alpha based on position in trail (0 = oldest, 1 = newest)
        alpha = i / len(valid_trail) if len(valid_trail) > 1 else 1.0
        alpha = max(0.1, alpha)  # Minimum visibility

        # Calculate color with alpha
        r = int(color[0] * alpha)
        g = int(color[1] * alpha)
        b = int(color[2] * alpha)
        trail_color = (b, g, r)  # OpenCV uses BGR

        # Draw hip-knee-ankle line
        hip = (int(trail_point['hip'][0]), int(trail_point['hip'][1]))
        knee = (int(trail_point['knee'][0]), int(trail_point['knee'][1]))
        ankle = (int(trail_point['ankle'][0]), int(trail_point['ankle'][1]))

        # Draw lines with thickness based on alpha
        thickness = max(1, int(3 * alpha))
        cv2.line(frame, hip, knee, trail_color, thickness)
        cv2.line(frame, knee, ankle, trail_color, thickness)

        # Draw keypoints with size based on alpha
        radius = max(2, int(4 * alpha))
        cv2.circle(frame, hip, radius, trail_color, -1)
        cv2.circle(frame, knee, radius, trail_color, -1)
        cv2.circle(frame, ankle, radius, trail_color, -1)

def annotate_video(video_path, keypoints_json_path, output_path=None, metrics_json_path=None, view='side', phase_json_path: str = None, 
                  all_video_paths=None, all_keypoints_paths=None, all_metrics_paths=None, all_views=None, sync_timing_data=None):
    # Define skeleton connections (common for all views)
    skeleton = [
        ('left_shoulder', 'right_shoulder'),
        ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_wrist'),
        ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_wrist'),
        ('left_shoulder', 'left_hip'), ('left_hip', 'left_knee'), ('left_knee', 'left_ankle'),
        ('right_shoulder', 'right_hip'), ('right_hip', 'right_knee'), ('right_knee', 'right_ankle'),
        ('left_hip', 'right_hip')
    ]

    # Define face keypoints to exclude
    face_keypoints = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear']

    # Load keypoints
    with open(keypoints_json_path, 'r') as f:
        keypoints_data = json.load(f)

    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # type: ignore
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Ensure FPS is valid
    if fps is None or fps <= 0:
        fps = 30.0  # Default FPS
        print(f"Warning: Invalid FPS detected, using default: {fps}")

    # Read the first frame to get the correct dimensions
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read the first frame of the video.")
        return None
    height, width, _ = frame.shape
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Reset frame position to the beginning

    if output_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = f"{base}_annotated_{view}.mp4"

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Verify VideoWriter is properly initialized
    if not out.isOpened():
        print(f"Error: Could not initialize VideoWriter for {output_path}")
        print(f"Parameters: fourcc={fourcc}, fps={fps}, size=({width}, {height})")
        return None

    # Load metrics if provided
    metrics_data = None
    if metrics_json_path and os.path.exists(metrics_json_path):
        with open(metrics_json_path, 'r') as f:
            metrics_data = json.load(f)
        print(f"Loaded metrics from: {metrics_json_path}")

    # If no external sync_timing_data was provided, but we have metrics,
    # compute per-frame slow-motion factors from the side metrics JSON.
    if sync_timing_data is None and metrics_json_path and os.path.exists(metrics_json_path):
        try:
            sync_timing_data = calculate_sync_timing_data(
                all_video_paths=[video_path],
                all_keypoints_paths=[keypoints_json_path],
                all_metrics_paths=[metrics_json_path],
                all_views=[view],
            )
        except Exception as e:
            print(f"[WARN] Failed to compute sync timing data for slomo: {e}")

    # Start from frame 0 - don't skip any initial frames
    start_frame_idx = 0
    print("Starting video from frame 0 (keeping all initial frames)")

    frame_idx = start_frame_idx
    total_frames_processed = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx >= len(keypoints_data):
            break
        keypoints = keypoints_data[frame_idx]['keypoints']
        # Draw skeleton lines (blue with black borders)
        for pt1, pt2 in skeleton:
            if pt1 in keypoints and pt2 in keypoints:
                x1, y1 = keypoints[pt1]['x'], keypoints[pt1]['y']
                x2, y2 = keypoints[pt2]['x'], keypoints[pt2]['y']
                # Orange theme with black border
                cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)
                cv2.line(frame, (x1, y1), (x2, y2), ORANGE, 2)
        # Draw shoulder-hip midpoint connection (orange with black border)
        if all(k in keypoints for k in ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']):
            sx1, sy1 = keypoints['left_shoulder']['x'], keypoints['left_shoulder']['y']
            sx2, sy2 = keypoints['right_shoulder']['x'], keypoints['right_shoulder']['y']
            hx1, hy1 = keypoints['left_hip']['x'], keypoints['left_hip']['y']
            hx2, hy2 = keypoints['right_hip']['x'], keypoints['right_hip']['y']
            shoulder_mid = (int((sx1 + sx2) / 2), int((sy1 + sy2) / 2))
            hip_mid = (int((hx1 + hx2) / 2), int((hy1 + hy2) / 2))
            # Draw orange line with black border
            cv2.line(frame, shoulder_mid, hip_mid, (0, 0, 0), 3)  # Black border
            cv2.line(frame, shoulder_mid, hip_mid, (0, 165, 255), 2)  # Orange line
            # Draw midpoints (keep original colors)
            cv2.circle(frame, shoulder_mid, 7, ORANGE, -1)
            cv2.circle(frame, hip_mid, 7, ORANGE, -1)
        # Draw keypoints (grey with black borders) - exclude face keypoints
        for name, pt in keypoints.items():
            # Skip face keypoints
            if name in face_keypoints:
                continue
            x, y = pt['x'], pt['y']
            cv2.circle(frame, (x, y), 4, (0, 0, 0), -1)
            cv2.circle(frame, (x, y), 2, (20, 20, 20), -1)
        # Overlay phase using HUD badge styling and add branding
        phase = keypoints_data[frame_idx].get('phase', 'Unknown')
        # Ensure phase is a string before calling lower()
        if isinstance(phase, str) and phase.lower() != 'unknown':
            draw_phase_badge(frame, phase, position=(30, 30))
        draw_branding_watermark(frame)
        # Run-up specific overlays (speed segments and summary ranges)
        if view == 'runup' and metrics_data:
            try:
                # Current time in seconds
                current_time_s = (frame_idx / fps) if fps and fps > 0 else 0.0
            except Exception:
                current_time_s = 0.0
            # Show speed for current segment
            speed_segments = metrics_data.get('runup_speeds_kmh', []) or []
            current_speed_text = None
            for seg in speed_segments:
                try:
                    if seg.get('segment_start_s', -1) <= current_time_s <= seg.get('segment_end_s', -1):
                        kmh = seg.get('speed_kmh')
                        if isinstance(kmh, (int, float)):
                            current_speed_text = f"Run-up speed: {kmh:.1f} km/hr"
                        break
                except Exception:
                    continue
            if current_speed_text:
                sp_font = cv2.FONT_HERSHEY_SIMPLEX
                sp_scale = 0.8
                sp_thickness = 2
                sp_size, _ = cv2.getTextSize(current_speed_text, sp_font, sp_scale, sp_thickness)
                # Place below the phase badge area
                sp_x, sp_y = 20, 120
                cv2.rectangle(frame, (sp_x - 5, sp_y - sp_size[1] - 5), (sp_x + sp_size[0] + 5, sp_y + 5), (0, 0, 0), -1)
                cv2.rectangle(frame, (sp_x - 5, sp_y - sp_size[1] - 5), (sp_x + sp_size[0] + 5, sp_y + 5), (0, 255, 255), 2)
                cv2.putText(frame, current_speed_text, (sp_x, sp_y), sp_font, sp_scale, (0, 255, 255), sp_thickness, cv2.LINE_AA)
            # Show arm movement ranges on first frame
            if frame_idx == 0:
                fb = metrics_data.get('forward_backward_arm_movement_cm') or {}
                vr = metrics_data.get('vertical_arm_movement_cm') or {}
                fb_avg = fb.get('average_range_cm')
                vr_avg = vr.get('average_range_cm')
                lines = []
                if isinstance(fb_avg, (int, float)):
                    lines.append(f"FB arm swing: {fb_avg:.1f} cm")
                if isinstance(vr_avg, (int, float)):
                    lines.append(f"Vertical arm swing: {vr_avg:.1f} cm")
                for i, line_text in enumerate(lines):
                    ln_font = cv2.FONT_HERSHEY_SIMPLEX
                    ln_scale = 0.7
                    ln_thickness = 2
                    ln_size, _ = cv2.getTextSize(line_text, ln_font, ln_scale, ln_thickness)
                    ln_x, ln_y = 20, 120 + (i + (1 if current_speed_text else 0)) * 30
                    cv2.rectangle(frame, (ln_x - 5, ln_y - ln_size[1] - 5), (ln_x + ln_size[0] + 5, ln_y + 5), (0, 0, 0), -1)
                    cv2.rectangle(frame, (ln_x - 5, ln_y - ln_size[1] - 5), (ln_x + ln_size[0] + 5, ln_y + 5), (0, 255, 255), 2)
                    cv2.putText(frame, line_text, (ln_x, ln_y), ln_font, ln_scale, (0, 255, 255), ln_thickness, cv2.LINE_AA)

        # Trail visualizations removed: arcs already provide angle context

        # Check if this frame has metrics to annotate
        metrics_to_show = []
        if metrics_data:
            for metric_name, metric_info in metrics_data.items():
                # Skip if metric_info is not a dictionary
                if not isinstance(metric_info, dict):
                    continue
                # Skip release_wrist_finger_midpoint metric
                if metric_name == 'release_wrist_finger_midpoint':
                    continue
                # For head sway (front), allow per-frame
                if view == 'front' and metric_name.startswith('head_lateral_sway_') and metric_info.get('frame') == frame_idx:
                    metrics_to_show.append((metric_name, metric_info))
                elif metric_info.get('frame') == frame_idx:
                    metrics_to_show.append((metric_name, metric_info))
                # Special handling for bound flight time - show on all bound frames
                elif metric_name == 'bound_flight_time' and keypoints_data[frame_idx].get('phase') == 'bound':
                    metrics_to_show.append((metric_name, metric_info))
                # Special handling for FFC to release time - show on all frames between FFC and release
                elif metric_name == 'ffc_to_release_time' and any(t['frame'] == frame_idx for t in metric_info.get('frame_timings', [])):
                    metrics_to_show.append((metric_name, metric_info))

        # Calculate synchronized slow motion factor for this frame
        slomo_factor = 1  # Default: no slow motion
        if sync_timing_data and 'frame_timings' in sync_timing_data:
            frame_timing = sync_timing_data['frame_timings'].get(frame_idx, {})
            if frame_timing:
                slomo_factor = frame_timing.get('slomo_factor', 1)

        # Apply metrics annotation with rotation when we have enough slomo
        if metrics_to_show and slomo_factor >= len(metrics_to_show):
            num_metrics = len(metrics_to_show)
            base_repeats = slomo_factor // num_metrics
            remainder = slomo_factor % num_metrics

            for i, (metric_name, metric_info) in enumerate(metrics_to_show):
                repeats = base_repeats + (1 if i < remainder else 0)
                for _ in range(repeats):
                    frame_copy = frame.copy()
                    # metric_index is 0 here because we show one card per frame
                    annotate_metric_on_frame(frame_copy, metric_name, metric_info, 0, frame_idx, keypoints_data, view)
                    out.write(frame_copy)
                    total_frames_processed += 1
        else:
            # Fallback: draw all metrics on the same frame (last wins visually),
            # then apply slomo as simple repetition.
            if metrics_to_show:
                for i, (metric_name, metric_info) in enumerate(metrics_to_show):
                    annotate_metric_on_frame(frame, metric_name, metric_info, i, frame_idx, keypoints_data, view)

            for _ in range(slomo_factor):
                out.write(frame)
                total_frames_processed += 1
        frame_idx += 1
    cap.release()
    out.release()
    print(f"Annotated video saved to: {output_path}")
    print(f"Total frames processed: {frame_idx}, Total frames written: {total_frames_processed}")
    print(f"Video duration: {total_frames_processed / fps:.2f} seconds")
    return output_path



def annotate_metric_on_frame(frame, metric_name, metric_info, metric_index, frame_idx, keypoints_data, view):
    value = metric_info.get('value')
    coordinates = metric_info.get('coordinates')
    unit = metric_info.get('unit')  # Get unit from metric_info
    # Resolve current frame keypoints consistently (supports dict or list inputs)
    if isinstance(keypoints_data, dict):
        frame_kps_root = keypoints_data
    elif isinstance(keypoints_data, list) and 0 <= frame_idx < len(keypoints_data):
        frame_kps_root = keypoints_data[frame_idx].get('keypoints', {})
    else:
        frame_kps_root = {}
    # Define colors for different metrics (extend for front/back)
    colors = {
        # Side
        'stride_length_at_ffc': DARK_GRAY,
        'back_knee_angle_at_bfc': (0, 255, 255),
        'back_leg_collapse_angle': (255, 0, 255),
        'max_front_knee_extension_angle': (0, 255, 0),
        'front_knee_angle_at_ffc': (255, 165, 0),
        'min_front_knee_angle_post_ffc': (0, 255, 255),  # Cyan for min front knee angle post FFC
        'front_knee_flex_angle': (128, 0, 128),
        'front_knee_angle_at_release': (0, 128, 255),
        'back_alignment_at_release': (255, 0, 0),
        'hip_shoulder_separation_at_ffc': (0, 128, 0),
        'lead_arm_drop_speed': (255, 192, 203),
        'bowling_arm_hyperextension_angle': (255, 215, 0),
        'bound_flight_time': (0, 255, 255),
        'back_knee_collapse': (255, 0, 0),  # Red for back knee collapse
        'front_knee_flexion': (255, 255, 255),  # White for front knee flexion
        'front_leg_angle': (255, 165, 0),  # Orange for front leg angle
        'directional_efficiency_score': (0, 255, 255),  # Cyan for directional efficiency
        'arm_extension_at_ffc': (255, 0, 255),  # Purple for arm extension at FFC
        # Front
        'trunk_lateral_flexion_ffc': (0, 255, 0),  # Changed to green/neon
        'trunk_lateral_flexion_release': (0, 255, 0),  # Changed to green/neon
        'shoulder_alignment_bfc': (255, 0, 255),
        'shoulder_alignment_ffc': (255, 0, 128),
        'hip_alignment_bfc': (0, 255, 128),
        'hip_alignment_ffc': (0, 128, 255),
        'shoulder_hip_separation_ffc': (255, 255, 0),
        'front_foot_lateral_offset': (255, 128, 0),
        'front_foot_landing_angle': (128, 0, 255),
        'bowling_arm_slot_angle_release': (0, 255, 0),
        'head_lateral_sway_release': (255, 0, 0),
        # Additional metrics
        'release_height': (255, 255, 0),  # Yellow for release height
        'bound_height': DARK_GRAY,  # Use theme gray for bound height
        'front_knee_extension_velocity': ORANGE,  # Orange for knee extension velocity
        'peak_forward_flexion_velocity': (255, 165, 0),  # Orange for peak flexion velocity
        # Back
        'hip_shoulder_separation_release': (0, 255, 255),
        'pelvic_drop_ffc': (255, 0, 0),
        'bowling_arm_abduction_release': (0, 255, 0),
        'ffc_to_release_time': (255, 128, 0),  # Orange color for FFC to release time
    }
    color = colors.get(metric_name, (255, 255, 255))
    display_name = metric_name.replace('_', ' ').title()

    # Special handling for knee collapse and flexion metrics
    if metric_name == 'back_knee_collapse' and isinstance(metric_info, dict):
        # Single-line display only; no additional info box
        display_name = "Back Knee Collapse"
        display_value = f"{value:.1f}°"
        additional_info = None
    elif metric_name == 'front_knee_flexion' and isinstance(metric_info, dict):
        # Check if we should show front knee flexion based on kinematics type
        # Note: In extra file, we don't have access to metrics_data, so we'll show it by default
        # The main annotate_video.py file handles the conditional logic
        min_angle_frame_idx = metric_info.get('min_angle_frame_idx')
        if frame_idx == min_angle_frame_idx:
            # Show only the main value with arc visualization
            display_name = "Front Knee Flexion"
            display_value = f"{value:.1f}°"
            additional_info = None
        else:
            display_value = f"{value:.1f}°"
            additional_info = None
    else:
        # Special handling for bound flight time
        if metric_name == 'bound_flight_time':
            frame_timings = metric_info.get('frame_timings', [])
            first_frame = metric_info.get('first_frame', 0)
            last_frame = metric_info.get('last_frame', 0)

            # Check if frame_timings is a list of dictionaries (back view format) or list of floats (side view format)
            if frame_timings and isinstance(frame_timings[0], dict):
                # Back view format: list of dictionaries with 'frame', 'elapsed_time', 'total_time'
                current_timing = next((t for t in frame_timings if t['frame'] == frame_idx), None)
                if current_timing:
                    elapsed_time = current_timing['elapsed_time']
                    total_time = current_timing['total_time']
                    # Show only elapsed during bound; at the last bound frame show only total
                    if frame_idx < last_frame:
                        display_value = f"{elapsed_time:.3f}s"
                    else:
                        display_value = f"{total_time:.3f}s"
                    display_name = "Bound Flight Time"
                else:
                    display_value = f"{value:.3f} s"
            else:
                # Side view format: list of floats (timestamps), show on bound frames
                if first_frame <= frame_idx <= last_frame:
                    # Calculate elapsed time based on frame index (start from 0)
                    frame_index_in_bound = frame_idx - first_frame
                    if frame_index_in_bound < len(frame_timings):
                        elapsed_time = frame_timings[frame_index_in_bound] - frame_timings[0]  # Start from 0
                        # Show only elapsed during bound; at the last bound frame show only total
                        if frame_idx < last_frame:
                            display_value = f"{elapsed_time:.3f}s"
                        else:
                            display_value = f"{value:.3f}s"
                        display_name = "Bound Flight Time"
                    else:
                        display_value = f"{value:.3f} s"
                else:
                    display_value = f"{value:.3f} s"
        # Special handling for FFC to release time
        elif metric_name == 'ffc_to_release_time':
            # Show only the total time value, no progression
            display_value = f"{value:.3f} s"
            display_name = "FFC to Release Time"
        else:
            if value == 'data missing':
                display_value = 'data missing'
            elif value is None:
                display_value = "N/A"
            elif isinstance(value, dict):
                display_value = str(value)
            elif isinstance(value, (list, tuple)):
                display_value = f"({int(value[0])}, {int(value[1])})"
            elif isinstance(value, str):
                display_value = value.title()  # Handle string values in title case
            elif 'angle' in metric_name or 'tilt' in metric_name or 'slot' in metric_name or 'abduction' in metric_name:
                if value is not None:
                    display_value = f"{value:.1f}°"
                else:
                    display_value = "N/A"
            elif 'speed' in metric_name:
                if value is not None:
                    # Linear velocities should be in km/hr (converted by unit_conversion.py)
                    display_value = f"{value:.1f} km/hr"
                else:
                    display_value = "N/A"
            elif 'length' in metric_name or 'offset' in metric_name or 'drop' in metric_name:
                if value is not None:
                    display_value = f"{value:.1f} cm"
                else:
                    display_value = "N/A"
            elif 'time' in metric_name:
                if value is not None:
                    display_value = f"{value:.3f} s"
                else:
                    display_value = "N/A"
            else:
                if value is not None:
                    # Use unit from metric_info if available, normalize common angular unit to symbol
                    if unit:
                        if unit == 'degrees':
                            display_value = f"{value:.1f}°"
                        else:
                            display_value = f"{value:.1f} {unit}"
                    else:
                        display_value = f"{value:.1f}"
                else:
                    display_value = "N/A"
        additional_info = None

    # Calculate HUD card position (single column, single row - one metric per frame)
    card_width = 250   # Fixed width for each card
    card_height = 70   # Fixed height for each card

    # Single card positioned below phase badge
    card_x = 30  # Fixed left position (same as phase badge)
    card_y = 100  # Fixed top position, 100px from phase badge

    # Determine theme based on metric index (alternating)
    # Even indices (0, 2, 4...) use white theme, odd indices (1, 3, 5...) use orange-black theme
    use_white_theme = (metric_index % 2 == 0)

    # Draw HUD-style metric card with alternating theme
    draw_metric_card(frame,
                    title=display_name,
                    value=display_value,
                    position=(card_x, card_y),
                    fixed_size=(card_width, card_height),
                    use_white_theme=use_white_theme)

    # Add additional info if available
    if additional_info:
        additional_card_y = card_y + card_height + 10  # Position below main card
        draw_metric_card(frame,
                        title="Info",
                        value=additional_info,
                        position=(card_x, additional_card_y),
                        fixed_size=(card_width, card_height),
                        use_white_theme=use_white_theme)
    # Suppressed metric console logging
    # Per-metric drawing logic for each view
    if coordinates == 'data missing':
        print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        return # Skip drawing if coordinates are missing

    def safe_point(pt):
        if pt is None:
            return False
        if isinstance(pt, dict):
            return 'x' in pt and 'y' in pt and pt['x'] is not None and pt['y'] is not None
        else:
            return None not in pt
    # Side view (reuse existing logic)
    if view == 'side':
        if metric_name == 'stride_length_at_ffc':
            if coordinates is not None:
                try:
                    left_ankle, right_ankle = coordinates
                    if safe_point((left_ankle['x'], left_ankle['y'])) and safe_point((right_ankle['x'], right_ankle['y'])):
                        # Draw line between ankles
                        cv2.line(frame, (int(left_ankle['x']), int(left_ankle['y'])),
                                (int(right_ankle['x']), int(right_ankle['y'])), color, 3)
                        # Draw circles at ankles
                        cv2.circle(frame, (int(left_ankle['x']), int(left_ankle['y'])), 8, color, -1)
                        cv2.circle(frame, (int(right_ankle['x']), int(right_ankle['y'])), 8, color, -1)
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name in ['back_knee_angle_at_bfc', 'front_knee_angle_at_ffc', 'min_front_knee_angle_post_ffc', 'front_knee_angle_at_release']:
                # Draw knee angle arc at specified event frame for side view
                try:
                    # Determine which leg based on metric info, default to front for front_* and back for back_*
                    if metric_name.startswith('back_'):
                        leg = metric_info.get('leg', 'back')
                        # Map 'back' to left/right using heuristic: choose leg farther from camera horizontally
                        # If provided explicitly as 'left' or 'right', use it
                        if leg not in ('left', 'right'):
                            # Fallback: prefer right leg if available
                            leg = 'right'
                    else:
                        leg = metric_info.get('leg', 'front')
                        if leg not in ('left', 'right'):
                            leg = 'left'

                    frame_kps = keypoints_data if isinstance(keypoints_data, dict) else (keypoints_data[frame_idx].get('keypoints', {}) if isinstance(keypoints_data, list) else {})
                    hip = frame_kps.get(f'{leg}_hip')
                    knee = frame_kps.get(f'{leg}_knee')
                    ankle = frame_kps.get(f'{leg}_ankle')
                    if all(safe_point(p) for p in [hip, knee, ankle]):
                        # Draw leg segments
                        cv2.line(frame, (int(hip['x']), int(hip['y'])), (int(knee['x']), int(knee['y'])), color, 3)
                        cv2.line(frame, (int(knee['x']), int(knee['y'])), (int(ankle['x']), int(ankle['y'])), color, 3)

                        # Draw the internal angle arc using the helper function
                        draw_internal_knee_angle_arc(frame, hip, knee, ankle, ORANGE)

                        # Compute midpoints for visualization
                        hip_knee_mid = ((hip['x'] + knee['x']) // 2, (hip['y'] + knee['y']) // 2)
                        knee_ankle_mid = ((knee['x'] + ankle['x']) // 2, (knee['y'] + ankle['y']) // 2)

                        # Draw keypoints
                        cv2.circle(frame, (int(hip['x']), int(hip['y'])), 6, color, -1)
                        cv2.circle(frame, (int(knee['x']), int(knee['y'])), 8, color, -1)
                        cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 6, color, -1)

                        # Draw midpoints
                        cv2.circle(frame, hip_knee_mid, 4, (255, 255, 255), -1)
                        cv2.circle(frame, knee_ankle_mid, 4, (255, 255, 255), -1)
                    else:
                        print(f"[WARN] Missing hip/knee/ankle for {metric_name} at frame {frame_idx}")
                except Exception as e:
                    print(f"[WARN] Error drawing knee angle for {metric_name} at frame {frame_idx}: {e}")
        elif metric_name == 'release_height':
            # Box annotation near the wrist and an orange circle on the wrist
            if coordinates is not None:
                try:
                    wrist_x = (frame_kps_root.get('right_wrist', {}) or frame_kps_root.get('left_wrist', {})).get('x')
                    wrist_y = (frame_kps_root.get('right_wrist', {}) or frame_kps_root.get('left_wrist', {})).get('y')
                    if wrist_x is not None and wrist_y is not None:
                        # Circle in ORANGE
                        cv2.circle(frame, (int(wrist_x), int(wrist_y)), 8, ORANGE, -1)
                        # Note: HUD card is already drawn above, no need for local box
                    else:
                        print(f"[WARN] Missing wrist keypoint for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'bound_height':
            # Only box annotation; no inline cv2.putText duplication
            pass
        elif metric_name == 'front_knee_extension_velocity':
            # Orange circle at knee; box annotation handled by main box logic
            if coordinates is not None:
                try:
                    knee = coordinates  # (x, y)
                    if safe_point((knee[0], knee[1])):
                        cv2.circle(frame, (int(knee[0]), int(knee[1])), 10, ORANGE, -1)
                        cv2.circle(frame, (int(knee[0]), int(knee[1])), 12, ORANGE, 2)
                    else:
                        print(f"[WARN] Missing knee coordinates for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'peak_forward_flexion_velocity':
            # Highlight trunk at peak flexion velocity frame (box handles text)
            if coordinates is not None:
                try:
                    mid_shoulder, mid_hip = coordinates
                    if safe_point(mid_shoulder) and safe_point(mid_hip):
                        # Draw trunk line
                        cv2.line(frame, (int(mid_shoulder[0]), int(mid_shoulder[1])),
                                (int(mid_hip[0]), int(mid_hip[1])), color, 3)
                        # Draw circles at shoulder and hip midpoints
                        cv2.circle(frame, (int(mid_shoulder[0]), int(mid_shoulder[1])), 8, color, -1)
                        cv2.circle(frame, (int(mid_hip[0]), int(mid_hip[1])), 8, color, -1)
                    else:
                        print(f"[WARN] Missing trunk coordinates for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'arm_extension_at_ffc':
            if coordinates is not None:
                try:
                    shoulder, wrist = coordinates
                    if safe_point((shoulder['x'], shoulder['y'])) and safe_point((wrist['x'], wrist['y'])):
                        # Draw a line from shoulder to wrist
                        cv2.line(frame, (int(shoulder['x']), int(shoulder['y'])), (int(wrist['x']), int(wrist['y'])), color, 3)
                        # Draw circles at shoulder and wrist
                        cv2.circle(frame, (int(shoulder['x']), int(shoulder['y'])), 8, color, -1)
                        cv2.circle(frame, (int(wrist['x']), int(wrist['y'])), 8, color, -1)

                        # Draw a horizontal line at shoulder level for reference
                        shoulder_y = int(shoulder['y'])
                        cv2.line(frame, (int(shoulder['x']) - 50, shoulder_y), (int(shoulder['x']) + 50, shoulder_y), (0, 255, 0), 2)
                        # No inline text; box handles label
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name in ['back_knee_collapse', 'back_leg_collapse_angle']:
            # Draw arc visualization for back knee collapse
            try:
                # Get the back leg from metric info
                back_leg = metric_info.get('leg', 'left')
                frame_kps = frame_kps_root

                hip = frame_kps.get(f'{back_leg}_hip')
                knee = frame_kps.get(f'{back_leg}_knee')
                ankle = frame_kps.get(f'{back_leg}_ankle')

                if all(safe_point(p) for p in [hip, knee, ankle]):
                    # Calculate midpoints
                    hip_knee_mid = ((hip['x'] + knee['x']) // 2, (hip['y'] + knee['y']) // 2)
                    knee_ankle_mid = ((knee['x'] + ankle['x']) // 2, (knee['y'] + ankle['y']) // 2)

                    # Draw the internal angle arc using the helper function
                    draw_internal_knee_angle_arc(frame, hip, knee, ankle, ORANGE)

                    # Draw keypoints
                    cv2.circle(frame, (int(hip['x']), int(hip['y'])), 6, color, -1)
                    cv2.circle(frame, (int(knee['x']), int(knee['y'])), 8, color, -1)
                    cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 6, color, -1)

                    # Draw midpoints
                    cv2.circle(frame, hip_knee_mid, 4, (255, 255, 255), -1)
                    cv2.circle(frame, knee_ankle_mid, 4, (255, 255, 255), -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            except (TypeError, ValueError, KeyError) as e:
                print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
    # Front view
    elif view == 'front':
        if metric_name in ['trunk_lateral_flexion_ffc', 'trunk_lateral_flexion_release']:
            # Before unpacking coordinates, check for 'data missing' or None
            if coordinates == 'data missing' or coordinates is None:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
            else:
                mid_shoulder, mid_hip = coordinates
                if mid_shoulder and mid_hip:
                    # Draw the trunk midline (shoulder to hip line)
                    cv2.line(frame, (int(mid_shoulder['x']), int(mid_shoulder['y'])), (int(mid_hip['x']), int(mid_hip['y'])), color, 3)
                    cv2.circle(frame, (int(mid_shoulder['x']), int(mid_shoulder['y'])), 7, color, -1)
                    cv2.circle(frame, (int(mid_hip['x']), int(mid_hip['y'])), 7, color, -1)

                    # Draw a vertical reference line (dashed) from the mid_hip point in green/neon color
                    vertical_length = 100  # Length of vertical reference line
                    vertical_x = int(mid_hip['x'])
                    vertical_y1 = int(mid_hip['y'])
                    vertical_y2 = vertical_y1 - vertical_length

                    # Draw dashed vertical line in green/neon color
                    dash_length = 10
                    for i in range(0, vertical_length, dash_length * 2):
                        y1 = vertical_y1 - i
                        y2 = max(vertical_y1 - i - dash_length, vertical_y2)
                        if y1 >= vertical_y2:
                            cv2.line(frame, (vertical_x, y1), (vertical_x, y2), (0, 255, 0), 2)  # Green/neon color

                    # Draw angle arc
                    center = (int(mid_hip['x']), int(mid_hip['y']))
                    radius = 30
                    # Start angle is 270 degrees (vertical upward)
                    start_angle = 270
                    # End angle depends on trunk orientation
                    trunk_dx = mid_shoulder['x'] - mid_hip['x']
                    trunk_dy = mid_shoulder['y'] - mid_hip['y']
                    end_angle = math.degrees(math.atan2(trunk_dx, trunk_dy))
                    if end_angle < 0:
                        end_angle += 360

                    # Draw angle arc
                    # cv2.ellipse(frame, center, (radius, radius), 0, start_angle, end_angle, color, 2)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
        elif metric_name in ['shoulder_alignment_bfc', 'shoulder_alignment_ffc']:
            if coordinates is not None:
                p1, p2 = coordinates
                if safe_point(p1) and safe_point(p2):
                    cv2.line(frame, (int(p1['x']), int(p1['y'])), (int(p2['x']), int(p2['y'])), color, 3)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name in ['hip_alignment_bfc', 'hip_alignment_ffc']:
            if coordinates is not None:
                p1, p2 = coordinates
                if safe_point(p1) and safe_point(p2):
                    cv2.line(frame, (int(p1['x']), int(p1['y'])), (int(p2['x']), int(p2['y'])), color, 3)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'shoulder_hip_separation_ffc':
            # Handle None value case first
            if value is None:
                display_value = "N/A"
            else:
                # Separation is an angular measure; show in degrees symbol
                display_value = f"{value:.1f}°"

            p1, p2 = frame_kps_root.get('left_shoulder'), frame_kps_root.get('right_shoulder')
            h1, h2 = frame_kps_root.get('left_hip'), frame_kps_root.get('right_hip')

            # Check if all keypoints exist before accessing their properties
            if p1 is not None and p2 is not None and h1 is not None and h2 is not None:
                if safe_point((p1['x'], p1['y'])) and safe_point((p2['x'], p2['y'])) and safe_point((h1['x'], h1['y'])) and safe_point((h2['x'], h2['y'])):
                    cv2.line(frame, (int(p1['x']), int(p1['y'])), (int(p2['x']), int(p2['y'])), (0, 255, 0), 4)
                    cv2.line(frame, (int(h1['x']), int(h1['y'])), (int(h2['x']), int(h2['y'])), (255, 0, 0), 4)
                else:
                    print(f"[WARN] Invalid keypoint coordinates for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
        elif metric_name == 'front_foot_lateral_offset':
            if coordinates is not None:
                try:
                    back_ankle, front_ankle = coordinates
                    if safe_point((back_ankle['x'], back_ankle['y'])) and safe_point((front_ankle['x'], front_ankle['y'])):
                        cv2.line(frame, (int(back_ankle['x']), int(back_ankle['y'])), (int(front_ankle['x']), int(front_ankle['y'])), color, 3)
                        cv2.circle(frame, (int(back_ankle['x']), int(back_ankle['y'])), 8, color, -1)
                        cv2.circle(frame, (int(front_ankle['x']), int(front_ankle['y'])), 8, color, -1)
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'front_foot_landing_angle':
            if coordinates is not None:
                try:
                    ankle, toe = coordinates
                    if safe_point((ankle['x'], ankle['y'])) and safe_point((toe['x'], toe['y'])):
                        cv2.line(frame, (int(ankle['x']), int(ankle['y'])), (int(toe['x']), int(toe['y'])), color, 3)
                        cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 8, color, -1)
                        cv2.circle(frame, (int(toe['x']), int(toe['y'])), 8, color, -1)
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'bowling_arm_slot_angle_release':
            if coordinates is not None:
                try:
                    shoulder, elbow, wrist = coordinates
                    if safe_point((shoulder['x'], shoulder['y'])) and safe_point((elbow['x'], elbow['y'])) and safe_point((wrist['x'], wrist['y'])):
                        cv2.line(frame, (int(shoulder['x']), int(shoulder['y'])), (int(elbow['x']), int(elbow['y'])), color, 3)
                        cv2.line(frame, (int(elbow['x']), int(elbow['y'])), (int(wrist['x']), int(wrist['y'])), color, 3)
                        cv2.circle(frame, (int(elbow['x']), int(elbow['y'])), 8, color, -1)
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'ball_release_point':
            if value is not None:
                x, y = value
                cv2.circle(frame, (int(x), int(y)), 12, color, -1)
                cv2.putText(frame, "Release", (int(x)+10, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        elif metric_name.startswith('head_lateral_sway'):
            if coordinates is not None:
                try:
                    nose, mid_hip = coordinates
                    if safe_point((nose['x'], nose['y'])) and safe_point((mid_hip['x'], mid_hip['y'])):
                        cv2.circle(frame, (int(nose['x']), int(nose['y'])), 8, color, -1)
                        cv2.circle(frame, (int(mid_hip['x']), int(mid_hip['y'])), 8, color, -1)
                        cv2.line(frame, (int(nose['x']), int(nose['y'])), (int(mid_hip['x']), int(mid_hip['y'])), color, 2)
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        # Lead Arm Drop Speed
        elif metric_name == 'lead_arm_drop_speed':
            # Get keypoints for current frame
            frame_kps = frame_kps_root
            # Get the lead arm from metric info
            lead_arm = metric_info.get('lead_arm', 'left')  # Default to left if not specified
            wrist = frame_kps.get(f'{lead_arm}_wrist')
            if safe_point(wrist):
                cv2.circle(frame, (wrist['x'], wrist['y']), 8, color, -1)
                cv2.circle(frame, (wrist['x'], wrist['y']), 10, color, 2)
                # Add text showing drop speed value in km/hr
                cv2.putText(frame, f"Drop Speed: {value:.1f} km/hr", (int(wrist['x']) + 15, int(wrist['y'])),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        elif metric_name == 'front_knee_angle_at_ffc':
            # Draw arc visualization for front knee angle at FFC (same as back knee collapse)
            try:
                # Get the front leg from metric info
                front_leg = metric_info.get('leg', 'left')
                frame_kps = frame_kps_root

                hip = frame_kps.get(f'{front_leg}_hip')
                knee = frame_kps.get(f'{front_leg}_knee')
                ankle = frame_kps.get(f'{front_leg}_ankle')

                if all(safe_point(p) for p in [hip, knee, ankle]):
                    # Calculate midpoints
                    hip_knee_mid = ((hip['x'] + knee['x']) // 2, (hip['y'] + knee['y']) // 2)
                    knee_ankle_mid = ((knee['x'] + ankle['x']) // 2, (knee['y'] + ankle['y']) // 2)

                    # Draw the internal angle arc using the helper function
                    draw_internal_knee_angle_arc(frame, hip, knee, ankle, color)

                    # Draw keypoints
                    cv2.circle(frame, (int(hip['x']), int(hip['y'])), 6, color, -1)
                    cv2.circle(frame, (int(knee['x']), int(knee['y'])), 8, color, -1)
                    cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 6, color, -1)

                    # Draw midpoints
                    cv2.circle(frame, hip_knee_mid, 4, (255, 255, 255), -1)
                    cv2.circle(frame, knee_ankle_mid, 4, (255, 255, 255), -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            except (TypeError, ValueError, KeyError) as e:
                print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
        elif metric_name == 'min_front_knee_angle_post_ffc':
            # Draw arc visualization for min front knee angle post FFC (same as back knee collapse)
            try:
                # Get the front leg from metric info
                front_leg = metric_info.get('leg', 'left')
                frame_kps = frame_kps_root

                hip = frame_kps.get(f'{front_leg}_hip')
                knee = frame_kps.get(f'{front_leg}_knee')
                ankle = frame_kps.get(f'{front_leg}_ankle')

                if all(safe_point(p) for p in [hip, knee, ankle]):
                    # Calculate midpoints
                    hip_knee_mid = ((hip['x'] + knee['x']) // 2, (hip['y'] + knee['y']) // 2)
                    knee_ankle_mid = ((knee['x'] + ankle['x']) // 2, (knee['y'] + ankle['y']) // 2)

                    # Draw the internal angle arc using the helper function
                    draw_internal_knee_angle_arc(frame, hip, knee, ankle, color)

                    # Draw keypoints
                    cv2.circle(frame, (int(hip['x']), int(hip['y'])), 6, color, -1)
                    cv2.circle(frame, (int(knee['x']), int(knee['y'])), 8, color, -1)
                    cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 6, color, -1)

                    # Draw midpoints
                    cv2.circle(frame, hip_knee_mid, 4, (255, 255, 255), -1)
                    cv2.circle(frame, knee_ankle_mid, 4, (255, 255, 255), -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            except (TypeError, ValueError, KeyError) as e:
                print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
        elif metric_name in ['front_knee_flexion', 'front_knee_flex_angle']:
            # Draw angle arc showing flexion from FFC to minimum angle
            try:
                leg = metric_info.get('leg', 'left')
                frame_kps = keypoints_data[frame_idx].get('keypoints', {})

                hip = frame_kps.get(f'{leg}_hip')
                knee = frame_kps.get(f'{leg}_knee')
                ankle = frame_kps.get(f'{leg}_ankle')

                if all(safe_point(p) for p in [hip, knee, ankle]):
                    # Draw leg lines
                    cv2.line(frame, (int(hip['x']), int(hip['y'])), (int(knee['x']), int(knee['y'])), color, 3)
                    cv2.line(frame, (int(knee['x']), int(knee['y'])), (int(ankle['x']), int(ankle['y'])), color, 3)

                    # Draw the internal angle arc using the helper function
                    draw_internal_knee_angle_arc(frame, hip, knee, ankle, color)

                    # Draw keypoints
                    cv2.circle(frame, (int(hip['x']), int(hip['y'])), 6, color, -1)
                    cv2.circle(frame, (int(knee['x']), int(knee['y'])), 8, color, -1)
                    cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 6, color, -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            except (TypeError, ValueError, KeyError) as e:
                print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
        # Front Leg Angle
        elif metric_name == 'front_leg_angle':
            # Highlight the front leg (FFC leg) with the angle type
            leg = metric_info.get('leg', 'left')  # Default to left if not specified
            frame_kps = frame_kps_root
            hip, knee, ankle = frame_kps.get(f'{leg}_hip'), frame_kps.get(f'{leg}_knee'), frame_kps.get(f'{leg}_ankle')
            if all(safe_point(p) for p in [hip, knee, ankle]):
                # Draw the leg lines
                cv2.line(frame, (hip['x'], hip['y']), (knee['x'], knee['y']), color, 3)
                cv2.line(frame, (knee['x'], knee['y']), (ankle['x'], ankle['y']), color, 3)
                # Draw keypoints
                cv2.circle(frame, (hip['x'], hip['y']), 8, color, -1)
                cv2.circle(frame, (knee['x'], knee['y']), 8, color, -1)
                cv2.circle(frame, (ankle['x'], ankle['y']), 8, color, -1)

        # Directional Efficiency Score
        elif metric_name == 'directional_efficiency_score':
            # Visualize the composite metric by highlighting key components
            # Draw trunk midline and arm position indicators
            frame_kps = frame_kps_root
            left_shoulder = frame_kps.get('left_shoulder')
            right_shoulder = frame_kps.get('right_shoulder')
            left_hip = frame_kps.get('left_hip')
            right_hip = frame_kps.get('right_hip')
            wrist = frame_kps.get('right_wrist')

            if all(safe_point(p) for p in [left_shoulder, right_shoulder, left_hip, right_hip, wrist]):
                # Draw trunk midline
                shoulder_center = ((left_shoulder['x'] + right_shoulder['x']) / 2,
                                 (left_shoulder['y'] + right_shoulder['y']) / 2)
                hip_center = ((left_hip['x'] + right_hip['x']) / 2,
                             (left_hip['y'] + right_hip['y']) / 2)

                # Draw trunk line
                cv2.line(frame, (int(shoulder_center[0]), int(shoulder_center[1])),
                        (int(hip_center[0]), int(hip_center[1])), color, 3)

                # Draw wrist position indicator
                cv2.circle(frame, (int(wrist['x']), int(wrist['y'])), 10, color, -1)
                cv2.circle(frame, (int(wrist['x']), int(wrist['y'])), 12, color, 2)

                # Draw trunk center reference
                trunk_center_x = (left_shoulder['x'] + right_shoulder['x'] + left_hip['x'] + right_hip['x']) / 4
                cv2.circle(frame, (int(trunk_center_x), int(hip_center[1])), 6, (255, 255, 255), -1)

        # Trunk Forward Flexion
        elif metric_name == 'trunk_forward_flexion_at_release':
            mid_shoulder, mid_hip = coordinates
            if safe_point(mid_shoulder) and safe_point(mid_hip):
                # Draw trunk line (shoulder to hip)
                cv2.line(frame, (int(mid_shoulder[0]), int(mid_shoulder[1])),
                        (int(mid_hip[0]), int(mid_hip[1])), color, 3)

                # Draw vertical line through hip midpoint
                vertical_length = 100
                vertical_x = int(mid_hip[0])
                vertical_y1 = int(mid_hip[1]) - vertical_length
                vertical_y2 = int(mid_hip[1]) + vertical_length
                cv2.line(frame, (vertical_x, vertical_y1), (vertical_x, vertical_y2), (255, 255, 255), 2)

                # Draw angle arc
                center = (int(mid_hip[0]), int(mid_hip[1]))
                radius = 30
                # Start angle is 270 degrees (vertical upward)
                start_angle = 270
                # End angle depends on trunk orientation
                trunk_dx = mid_hip[0] - mid_shoulder[0]
                trunk_dy = mid_hip[1] - mid_shoulder[1]
                end_angle = math.degrees(math.atan2(trunk_dy, trunk_dx))
                if end_angle < 0:
                    end_angle += 360

                # Draw angle arc
                cv2.ellipse(frame, center, (radius, radius), 0, start_angle, end_angle, color, 2)

                # Draw keypoints
                cv2.circle(frame, (int(mid_shoulder[0]), int(mid_shoulder[1])), 6, color, -1)
                cv2.circle(frame, (int(mid_hip[0]), int(mid_hip[1])), 6, color, -1)
        elif metric_name == 'foot_alignment_release':
            if coordinates is not None:
                ankle, toe, knee = coordinates
                if safe_point((ankle['x'], ankle['y'])) and safe_point((toe['x'], toe['y'])) and safe_point((knee['x'], knee['y'])):
                    # Draw foot line (ankle to toe)
                    cv2.line(frame, (int(ankle['x']), int(ankle['y'])), (int(toe['x']), int(toe['y'])), color, 3)
                    cv2.circle(frame, (int(ankle['x']), int(ankle['y'])), 8, color, -1)
                    cv2.circle(frame, (int(toe['x']), int(toe['y'])), 8, color, -1)

                    # Draw vertical reference line through knee
                    vertical_length = 80
                    vertical_x = int(knee['x'])
                    vertical_y1 = int(knee['y']) - vertical_length
                    vertical_y2 = int(knee['y']) + vertical_length
                    cv2.line(frame, (vertical_x, vertical_y1), (vertical_x, vertical_y2), (255, 255, 255), 2)

                    # Draw angle arc
                    center = (int(knee['x']), int(knee['y']))
                    radius = 25
                    # Start angle is 270 degrees (vertical upward)
                    start_angle = 270
                    # End angle depends on foot orientation
                    foot_dx = toe['x'] - ankle['x']
                    foot_dy = toe['y'] - ankle['y']
                    end_angle = math.degrees(math.atan2(foot_dx, foot_dy))
                    if end_angle < 0:
                        end_angle += 360

                    # Draw angle arc
                    # cv2.ellipse(frame, center, (radius, radius), 0, start_angle, end_angle, color, 2)

                    # Draw knee point
                    cv2.circle(frame, (int(knee['x']), int(knee['y'])), 6, color, -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
    # Back view
    elif view == 'back':
        if metric_name == 'hip_shoulder_separation_release':
            if coordinates is not None:
                left_shoulder, right_shoulder, left_hip, right_hip = coordinates
                if (safe_point(left_shoulder) and safe_point(right_shoulder) and
                    safe_point(left_hip) and safe_point(right_hip)):
                    # Draw shoulder line (blue)
                    cv2.line(frame, (int(left_shoulder['x']), int(left_shoulder['y'])),
                            (int(right_shoulder['x']), int(right_shoulder['y'])), (255, 0, 0), 3)
                    cv2.circle(frame, (int(left_shoulder['x']), int(left_shoulder['y'])), 7, (255, 0, 0), -1)
                    cv2.circle(frame, (int(right_shoulder['x']), int(right_shoulder['y'])), 7, (255, 0, 0), -1)

                    # Draw hip line (orange)
                    cv2.line(frame, (int(left_hip['x']), int(left_hip['y'])),
                            (int(right_hip['x']), int(right_hip['y'])), (0, 165, 255), 3)
                    cv2.circle(frame, (int(left_hip['x']), int(left_hip['y'])), 7, (0, 165, 255), -1)
                    cv2.circle(frame, (int(right_hip['x']), int(right_hip['y'])), 7, (0, 165, 255), -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'pelvic_drop_ffc':
            y_lhip, y_rhip = metric_info.get('y_coords', (None, None))
            lx = frame_kps_root.get('left_hip', {}).get('x')
            rx = frame_kps_root.get('right_hip', {}).get('x')
            if y_lhip is not None and y_rhip is not None and lx is not None and rx is not None:
                cv2.line(frame, (lx, int(y_lhip)), (rx, int(y_rhip)), color, 3)
                cv2.circle(frame, (lx, int(y_lhip)), 8, color, -1)
                cv2.circle(frame, (rx, int(y_rhip)), 8, color, -1)
            else:
                print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
        elif metric_name == 'bowling_arm_abduction_release':
            if coordinates is not None:
                S, E = coordinates
                if safe_point((S['x'], S['y'])) and safe_point((E['x'], E['y'])):
                    # Draw arm line (shoulder to elbow)
                    cv2.line(frame, (int(S['x']), int(S['y'])), (int(E['x']), int(E['y'])), color, 3)
                    # Draw vertical reference line
                    vertical_length = 80
                    vertical_x = int(S['x'])
                    vertical_y1 = int(S['y']) - vertical_length
                    vertical_y2 = int(S['y']) + vertical_length
                    cv2.line(frame, (vertical_x, vertical_y1), (vertical_x, vertical_y2), (255, 255, 255), 2)
                    # Draw keypoints
                    cv2.circle(frame, (int(S['x']), int(S['y'])), 8, color, -1)
                    cv2.circle(frame, (int(E['x']), int(E['y'])), 8, color, -1)
                else:
                    print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
    # Top view
    elif view == 'top':
        if metric_name == 'front_foot_alignment_at_release':
            if coordinates is not None:
                try:
                    heel, foot_index, heel_ref = coordinates
                    if safe_point((heel['x'], heel['y'])) and safe_point((foot_index['x'], foot_index['y'])):
                        # Draw foot line (heel to foot_index)
                        cv2.line(frame, (int(heel['x']), int(heel['y'])), 
                                (int(foot_index['x']), int(foot_index['y'])), color, 3)
                        cv2.circle(frame, (int(heel['x']), int(heel['y'])), 8, color, -1)
                        cv2.circle(frame, (int(foot_index['x']), int(foot_index['y'])), 8, color, -1)
                        
                        # Draw vertical reference line passing through heel (green)
                        # Vertical line: straight up/down through heel point
                        vertical_length = 100  # Length of vertical line segment
                        vertical_x = int(heel['x'])
                        vertical_y1 = int(heel['y']) - vertical_length  # Upward
                        vertical_y2 = int(heel['y']) + vertical_length  # Downward
                        cv2.line(frame, (vertical_x, vertical_y1), (vertical_x, vertical_y2), (0, 255, 0), 2)  # Green vertical reference
                        cv2.circle(frame, (int(heel['x']), int(heel['y'])), 6, (0, 255, 0), -1)  # Highlight heel point
                    else:
                        print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")
                except (TypeError, ValueError, KeyError) as e:
                    print(f"[WARN] Error processing coordinates for {metric_name} at frame {frame_idx}: {e}")
            else:
                print(f"[WARN] Missing coordinates for {metric_name} at frame {frame_idx}")
        elif metric_name == 'step_width_at_ffc':
            # Draw line between left and right ankles at FFC
            frame_kps = frame_kps_root
            left_ankle = frame_kps.get('left_ankle')
            right_ankle = frame_kps.get('right_ankle')
            
            if left_ankle is not None and right_ankle is not None:
                if safe_point((left_ankle['x'], left_ankle['y'])) and safe_point((right_ankle['x'], right_ankle['y'])):
                    # Draw line between ankles
                    cv2.line(frame, (int(left_ankle['x']), int(left_ankle['y'])), 
                            (int(right_ankle['x']), int(right_ankle['y'])), color, 3)
                    # Draw circles at ankles
                    cv2.circle(frame, (int(left_ankle['x']), int(left_ankle['y'])), 8, color, -1)
                    cv2.circle(frame, (int(right_ankle['x']), int(right_ankle['y'])), 8, color, -1)
                else:
                    print(f"[WARN] Invalid keypoint coordinates for {metric_name} at frame {frame_idx}")
            else:
                print(f"[WARN] Missing keypoints for {metric_name} at frame {frame_idx}")

def annotate_video_browser_compatible(video_path, keypoints_json_path, metrics_json_path=None, view='side', output_path=None, phase_json_path: str = None,
                                      all_video_paths=None, all_keypoints_paths=None, all_metrics_paths=None, all_views=None, sync_timing_data=None):
        """
        Wrapper that creates an annotated video and ensures browser-compatible output using FFmpeg when available.
        """
        try:
            from video_encoder import create_browser_compatible_video
        except Exception:
            return annotate_video(video_path, keypoints_json_path, output_path=output_path, metrics_json_path=metrics_json_path, view=view)

        if output_path is None:
            base = os.path.splitext(os.path.basename(video_path))[0]
            output_path = f"{base}_annotated_{view}.mp4"

        return create_browser_compatible_video(
            input_video_path=video_path,
            output_video_path=output_path,
            annotation_function=annotate_video,
            keypoints_json_path=keypoints_json_path,
            metrics_json_path=metrics_json_path,
            view=view,
            phase_json_path=phase_json_path,
            all_video_paths=all_video_paths,
            all_keypoints_paths=all_keypoints_paths,
            all_metrics_paths=all_metrics_paths,
            all_views=all_views,
            sync_timing_data=sync_timing_data
        )

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("Usage: python annotate_video.py <video_path> <keypoints_json_path> <view> [metrics_json_path]")
        sys.exit(1)
    video_path = sys.argv[1]
    keypoints_json_path = sys.argv[2]
    view = sys.argv[3]
    metrics_json_path = sys.argv[4] if len(sys.argv) > 4 else None
    annotate_video(video_path, keypoints_json_path, metrics_json_path=metrics_json_path, view=view)
