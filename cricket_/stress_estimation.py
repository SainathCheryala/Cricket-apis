# stress_estimation.py
# ------------------------------------------------------------
# Delivery-stride stress estimation (2-D), leg-wise, CAPPED-only output.
# - Accepts either a single combined phased JSON (--phased) or split files
#   (--phased_side + --phased_front). Auto-reads fps & events from meta.
# - Smooths COM trajectories (Savitzky–Golay if available; else zero-lag MA),
#   differentiates (2nd-order central), enforces per-foot friction cones,
#   caps AP ±3×BW and ML ≤1×BW per foot (Vertical uncapped),
#   runs per-leg inverse dynamics (ankle/knee/hip; sagittal),
#   and performs validations (friction, stance zeros, sum checks, etc.).
# - Writes ONE JSON (capped & validated) to --out.
# ------------------------------------------------------------

import json, argparse, os
from typing import Any, Dict, Tuple, Optional
import numpy as np

G = 9.80665
MU_DEFAULT = 0.8
CAP_AP_XBW  = 3.0   # per foot
CAP_ML_XBW  = 1.0   # per foot

# ------------------------ I/O ------------------------

def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# -------------------- Keypoint utils -----------------

def kp(frame: Dict, name: str):
    return frame.get("keypoints", {}).get(name)

def dist_px(a, b) -> float:
    if not a or not b: return np.nan
    ax, ay = a.get("x"), a.get("y"); bx, by = b.get("x"), b.get("y")
    if None in (ax,ay,bx,by): return np.nan
    return float(((bx-ax)**2 + (by-ay)**2)**0.5)

def infer_img_h(frames) -> int:
    H = 1080
    for fr in frames:
        for pt in fr.get("keypoints", {}).values():
            if isinstance(pt, dict) and "y" in pt:
                H = max(H, int(pt["y"]+1))
    return H

def to_xy(frames, name: str, img_h: int, scale: float) -> np.ndarray:
    out = np.full((len(frames), 2), np.nan, float)
    for i, fr in enumerate(frames):
        pt = kp(fr, name)
        if pt and "x" in pt and "y" in pt:
            out[i,0] = pt["x"]*scale
            out[i,1] = (img_h - pt["y"])*scale  # y-up
    return out

# -------------------- Filters / Diff -----------------

def movavg_zero_lag(X: np.ndarray, win: int) -> np.ndarray:
    if win < 3: return X.copy()
    if win % 2 == 0: win += 1
    pad = win//2; k = np.ones(win)/win
    Xp = np.pad(X, [(0,0)]*(X.ndim-1)+[(pad,pad)], mode="edge")
    Yf = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), -1, Xp)
    Yb = np.apply_along_axis(lambda v: np.convolve(v[::-1], k, mode="valid")[::-1], -1, Xp)
    return 0.5*(Yf+Yb)

def try_savgol(X: np.ndarray, win: int = 15, poly: int = 3) -> np.ndarray:
    try:
        from scipy.signal import savgol_filter
        if win % 2 == 0: win += 1
        Y = np.zeros_like(X)
        for d in range(X.shape[1]):
            Y[:,d] = savgol_filter(X[:,d], window_length=win, polyorder=poly, mode="interp")
        return Y
    except Exception:
        return movavg_zero_lag(X, win=win)

def finite_diff2(x: np.ndarray, fps: float) -> np.ndarray:
    dt = 1.0/fps
    a = np.zeros_like(x)
    a[1:-1,:] = (x[2:,:] - 2*x[1:-1,:] + x[:-2,:])/(dt*dt)
    a[0,:] = a[2,:]; a[-1,:] = a[-3,:]
    return a

def vy(series: np.ndarray, fps: float) -> np.ndarray:
    dt = 1.0/fps
    v = np.zeros_like(series)
    v[1:-1] = (series[2:] - series[:-2])/(2*dt)
    v[0] = (series[1] - series[0]) / dt
    v[-1]= (series[-1]- series[-2]) / dt
    return v

# --------------- Segments, COM, masses ---------------

def segment_com(prox: np.ndarray, dist: np.ndarray, frac: float) -> np.ndarray:
    return prox + frac*(dist - prox)

def build_segments(body_mass: float) -> Dict[str, Dict[str, float]]:
    # Dempster mass fractions (% body mass)
    D = {"foot": 1.45, "shank": 4.65, "thigh": 10.0}
    def limb(): return {s: {"mass": body_mass*D[s]/100.0} for s in ("foot","shank","thigh")}
    L = limb(); R = limb()
    legs_mass = sum(d["mass"] for d in L.values()) + sum(d["mass"] for d in R.values())
    HAT_mass  = max(0.0, body_mass - legs_mass)
    return {"L_foot":L["foot"],"L_shank":L["shank"],"L_thigh":L["thigh"],
            "R_foot":R["foot"],"R_shank":R["shank"],"R_thigh":R["thigh"],
            "HAT":{"mass":HAT_mass}}

def safe_mwm(points: np.ndarray, masses: np.ndarray) -> np.ndarray:
    finite = np.isfinite(points).all(axis=1)
    if not np.any(finite): return np.array([np.nan, np.nan], float)
    m = masses[finite]; p = points[finite]
    return (m[:,None]*p).sum(axis=0) / m.sum()

def whole_body_com(frames, img_h: int, scale: float, segs: Dict[str, Dict[str, float]]) -> np.ndarray:
    T = len(frames); pos = np.zeros((T,2), float)
    masses = np.array([segs["L_foot"]["mass"],segs["L_shank"]["mass"],segs["L_thigh"]["mass"],
                       segs["R_foot"]["mass"],segs["R_shank"]["mass"],segs["R_thigh"]["mass"],
                       segs["HAT"]["mass"]], float)
    prev=None
    for t, fr in enumerate(frames):
        k = fr.get("keypoints", {})
        def P(n):
            pt = k.get(n)
            if pt and "x" in pt and "y" in pt:
                return np.array([pt["x"]*scale, (img_h-pt["y"])*scale], float)
            return np.array([np.nan, np.nan], float)
        hipL, hipR = P("left_hip"), P("right_hip")
        shL, shR   = P("left_shoulder"), P("right_shoulder")

        L_ank,L_toe,L_heel,L_knee,L_hip = P("left_ankle"),P("left_foot_index"),P("left_heel"),P("left_knee"),hipL
        R_ank,R_toe,R_heel,R_knee,R_hip = P("right_ankle"),P("right_foot_index"),P("right_heel"),P("right_knee"),hipR

        L_dist = L_toe if np.all(np.isfinite(L_toe)) else L_heel
        R_dist = R_toe if np.all(np.isfinite(R_toe)) else R_heel

        L_foot_COM  = segment_com(L_ank, L_dist, 0.50)
        L_shank_COM = segment_com(L_knee, L_ank, 0.433)
        L_thigh_COM = segment_com(L_hip,  L_knee,0.433)
        R_foot_COM  = segment_com(R_ank, R_dist, 0.50)
        R_shank_COM = segment_com(R_knee,R_ank, 0.433)
        R_thigh_COM = segment_com(R_hip, R_knee,0.433)

        hip_mid = (hipL+hipR)/2.0
        sh_mid  = (shL+shR)/2.0 if (np.all(np.isfinite(shL)) and np.all(np.isfinite(shR))) else hip_mid
        HAT_COM = segment_com(hip_mid, sh_mid, 0.50)

        cms = np.vstack([L_foot_COM,L_shank_COM,L_thigh_COM,R_foot_COM,R_shank_COM,R_thigh_COM,HAT_COM])
        p = safe_mwm(cms, masses)
        if not np.all(np.isfinite(p)) and prev is not None: p = prev
        pos[t,:] = p; prev = p
    return pos

# --------------- Inverse dynamics (2D) ---------------

def zcross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0]*b[1] - a[1]*b[0])

def inverse_link_about_prox(prox_xy: np.ndarray, dist_xy: np.ndarray,
                            a_com_force_at_com: Tuple[np.ndarray,np.ndarray],
                            distal_R: np.ndarray, distal_M: float,
                            ext_forces: Dict[str, Tuple[np.ndarray,np.ndarray]]) -> Tuple[np.ndarray,float]:
    F_ext=np.zeros(2,float); M_terms=0.0
    for _,(p,F) in ext_forces.items():
        p=np.nan_to_num(p, nan=0.0); F=np.nan_to_num(F, nan=0.0)
        F_ext += F; M_terms += zcross(p-prox_xy, F)
    pI,FI=a_com_force_at_com; pI=np.nan_to_num(pI, nan=0.0); FI=np.nan_to_num(FI, nan=0.0)
    F_ext += FI; M_terms += zcross(pI-prox_xy, FI)
    dist_xy=np.nan_to_num(dist_xy, nan=0.0); distal_R=np.nan_to_num(distal_R, nan=0.0)
    M_terms += zcross(dist_xy-prox_xy, distal_R) + distal_M
    R_prox = -F_ext - distal_R; M_prox = -M_terms
    return R_prox, M_prox

def seg_com_and_acc(prox: np.ndarray, dist: np.ndarray, frac: float, fps: float) -> Tuple[np.ndarray,np.ndarray]:
    com = prox + frac*(dist-prox)
    com_s = try_savgol(com, win=9, poly=2)
    a     = finite_diff2(com_s, fps=fps)
    return np.nan_to_num(com_s, nan=0.0), np.nan_to_num(a, nan=0.0)

def inv_chain_leg(tag: str, stance_mask: np.ndarray,
                  F_AP_leg: np.ndarray, F_V_leg: np.ndarray,
                  ankle: np.ndarray, knee: np.ndarray, hip: np.ndarray,
                  heel: np.ndarray, toe: np.ndarray,
                  mass: float, fps: float,
                  front_tag: str, ffc_local: int, bfo_idx: int) -> Dict[str, Any]:
    foot_com,foot_a   = seg_com_and_acc(ankle, toe,   0.50, fps)
    shank_com,shank_a = seg_com_and_acc(knee,  ankle, 0.433, fps)
    thigh_com,thigh_a = seg_com_and_acc(hip,   knee,  0.433, fps)

    mseg = build_segments(mass); side_key = 'L' if tag=='left' else 'R'
    m_foot  = mseg[f"{side_key}_foot"]["mass"]
    m_shank = mseg[f"{side_key}_shank"]["mass"]
    m_thigh = mseg[f"{side_key}_thigh"]["mass"]

    N=len(stance_mask)
    ankle_M=np.zeros(N); knee_M=np.zeros(N); hip_M=np.zeros(N)
    ankle_R=np.zeros((N,2)); knee_R=np.zeros((N,2)); hip_R=np.zeros((N,2))

    def phase_frac(t,start,end):
        if end<=start: return 0.0
        return min(1.0, max(0.0, (t-start)/(end-start)))

    for t in range(N):
        if not stance_mask[t]: continue
        GRF = np.array([F_AP_leg[t], F_V_leg[t]], float)
        if tag==front_tag: s=phase_frac(t, ffc_local, N-1); alpha=0.40+0.35*s
        else:              s=phase_frac(t, 0, bfo_idx);     alpha=0.40+0.30*s
        COP = heel[t] + alpha*(toe[t]-heel[t])

        aR,aM = inverse_link_about_prox(ankle[t], COP, (foot_com[t], -m_foot*foot_a[t]),
                                        np.array([0.0,0.0]), 0.0, {"GRF": (COP, GRF)})
        ankle_R[t]=aR; ankle_M[t]=aM

        kR,kM = inverse_link_about_prox(knee[t], ankle[t], (shank_com[t], -m_shank*shank_a[t]),
                                        -aR, -aM, {})
        knee_R[t]=kR; knee_M[t]=kM

        hR,hM = inverse_link_about_prox(hip[t], knee[t], (thigh_com[t], -m_thigh*thigh_a[t]),
                                        -kR, -kM, {})
        hip_R[t]=hR; hip_M[t]=hM

    return {
        "ankle":{"moment_Nm": ankle_M.tolist(), "moment_Nm_per_kg": (ankle_M/mass).tolist(), "reaction_N": ankle_R.tolist()},
        "knee" :{"moment_Nm":  knee_M.tolist(), "moment_Nm_per_kg":  (knee_M/mass).tolist(), "reaction_N": knee_R.tolist()},
        "hip"  :{"moment_Nm":   hip_M.tolist(), "moment_Nm_per_kg":   (hip_M/mass).tolist(), "reaction_N": hip_R.tolist()}
    }

# ----------------- GRF split / events ----------------

def enforce_friction(F_AP: np.ndarray, F_ML: np.ndarray, F_V: np.ndarray, mu: float):
    Ft = np.sqrt(F_AP**2 + F_ML**2)
    limit = mu*np.maximum(F_V, 0.0)
    scale = np.ones_like(Ft)
    mask  = Ft > (limit + 1e-9)
    scale[mask] = (limit[mask] / Ft[mask])
    return F_AP*scale, F_ML*scale

def detect_bfo(Fs, tag: str, img_h_side: int, scale_side: float, ffc_local: int, fps: float) -> int:
    heel = to_xy(Fs, f"{tag}_heel",        img_h_side, scale_side)[:,1]
    toe  = to_xy(Fs, f"{tag}_foot_index",  img_h_side, scale_side)[:,1]
    v_h, v_t = vy(heel, fps), vy(toe, fps)
    start = max(0, ffc_local-2); end = min(len(Fs)-1, start+8)
    base_h = np.nanmin(heel[start:end+1]); base_t = np.nanmin(toe[start:end+1])
    dh = heel - base_h; dt = toe - base_t
    for i in range(ffc_local, len(Fs)-2):
        if (dh[i] > 0.015 and dt[i] > 0.015) and (v_h[i] > 0.1 and v_t[i] > 0.1 and v_h[i+1] > 0.0 and v_t[i+1] > 0.0):
            return i
    return min(len(Fs)-1, ffc_local+3)

# ----------------- Meta readers / loaders ---------------

def _extract_meta(obj: Any) -> Tuple[list, Dict[str,Any]]:
    """Accepts list[frames] or dict with 'frames' and optional 'meta'."""
    if isinstance(obj, list):
        frames = obj; meta = {}
    elif isinstance(obj, dict):
        frames = obj.get("frames", obj.get("data", []))
        if not isinstance(frames, list):
            raise ValueError("Phased JSON missing 'frames' list.")
        meta = obj.get("meta", {})
        if frames and isinstance(frames[0], dict) and "meta" in frames[0]:
            inner = frames[0]["meta"]
            if isinstance(inner, dict): meta = {**inner, **meta}
    else:
        raise ValueError("Phased JSON must be a list or dict with 'frames'.")
    return frames, meta

def _read_events(meta: Dict[str,Any]) -> Dict[str, Optional[int]]:
    ev = meta.get("events") or meta.get("phases") or meta.get("window_frames") or {}
    def pick(*names):
        for n in names:
            if n in ev and ev[n] is not None: return int(ev[n])
            if n in meta and meta[n] is not None: return int(meta[n])
        return None
    return {"BFC": pick("BFC","bfc","back_foot_contact"),
            "FFC": pick("FFC","ffc","front_foot_contact"),
            "Release": pick("Release","REL","release","ball_release","br")}

def _read_fps(meta_side: Dict[str,Any], meta_front: Dict[str,Any]) -> Optional[float]:
    for m in (meta_side, meta_front):
        if not m: continue
        for k in ("fps","frame_rate","frames_per_second"):
            if k in m:
                try: return float(m[k])
                except: pass
    return None

def load_combined(path: str, fps_override: Optional[float] = None):
    obj = load_json(path)
    if not isinstance(obj, dict) or ("frames_side" not in obj or "frames_front" not in obj):
        raise SystemExit("Combined phased JSON must be a dict with 'frames_side' and 'frames_front'.")
    frames_side, meta_side   = _extract_meta({"frames": obj["frames_side"],  "meta": obj.get("meta_side",  obj.get("meta", {}))})
    frames_front, meta_front = _extract_meta({"frames": obj["frames_front"], "meta": obj.get("meta_front", obj.get("meta", {}))})
    fps = fps_override if (fps_override is not None) else _read_fps(meta_side, meta_front)
    if fps is None:
        fps = 90.0
    evs_side  = _read_events(meta_side)
    evs_front = _read_events(meta_front)
    BFC = evs_side["BFC"] or evs_front["BFC"]
    FFC = evs_side["FFC"] or evs_front["FFC"]
    REL = evs_side["Release"] or evs_front["Release"]
    if BFC is None or FFC is None or REL is None:
        # Assume already windowed; need local FFC
        FFC_local = evs_side["FFC"] or evs_front["FFC"]
        if FFC_local is None:
            raise SystemExit("Combined phased JSON: missing events and no local FFC in meta.")
        BFC, REL, FFC = 0, len(frames_side)-1, int(FFC_local)
    return float(fps), int(BFC), int(FFC), int(REL), frames_side, frames_front


def load_split(side_path: str, front_path: str, fps_override: Optional[float] = None):
    side_obj = load_json(side_path)
    front_obj= load_json(front_path)
    frames_side, meta_side   = _extract_meta(side_obj)
    frames_front, meta_front = _extract_meta(front_obj)
    fps = fps_override if (fps_override is not None) else _read_fps(meta_side, meta_front)
    if fps is None:
        fps = 90.0
    evs_side  = _read_events(meta_side)
    evs_front = _read_events(meta_front)
    BFC = evs_side["BFC"] or evs_front["BFC"]
    FFC = evs_side["FFC"] or evs_front["FFC"]
    REL = evs_side["Release"] or evs_front["Release"]
    if BFC is None or FFC is None or REL is None:
        # Treat as full sequences: derive from frames
        def derive(frames: list):
            if not isinstance(frames, list):
                return (None, None, None)
            b=f=frel=None
            for i, fr in enumerate(frames):
                ph = fr.get("phase"); mk = fr.get("markers") or []
                if isinstance(mk, dict): mk = list(mk.values())
                if b is None and ph == "BFC": b = i
                if f is None and (ph == "FFC" or (isinstance(mk, list) and ("FFC" in mk))): f = i
                if frel is None and (ph == "release" or ph == "Release"): frel = i
                if b is not None and f is not None and frel is not None: break
            return (b,f,frel)
        b1,f1,r1 = derive(frames_side); b2,f2,r2 = derive(frames_front)
        BFC = b1 if b1 is not None else b2 if b2 is not None else 0
        FFC = f1 if f1 is not None else f2 if f2 is not None else BFC
        REL = r1 if r1 is not None else r2 if r2 is not None else (len(frames_side)-1 if isinstance(frames_side,list) else 0)
    return float(fps), int(BFC), int(FFC), int(REL), frames_side, frames_front

# --------------------- Validations ----------------------

def validate_payload(cap: Dict[str,Any], bw: float, mu: float) -> Dict[str,Any]:
    """Compute sanity checks and add a compact validation summary."""
    meta = cap["meta"]; split = cap["grf_split"]; masks = cap["stance_masks"]
    Ff = split["front"]; Fb = split["back"]; net = split.get("net", None)

    def arr(a): return np.asarray(a, dtype=float)
    APf, Vf, MLf = arr(Ff["AP_N"]), arr(Ff["Vertical_N"]), arr(Ff["ML_N"])
    APb, Vb, MLb = arr(Fb["AP_N"]), arr(Fb["Vertical_N"]), arr(Fb["ML_N"])

    stance_f = np.asarray(masks["front_leg"], int) > 0
    stance_b = np.asarray(masks["back_leg"],  int) > 0

    # Friction violations (should be 0 after enforcement + caps)
    def friction_viol(AP, ML, V, stance):
        Ft = np.sqrt(AP**2 + ML**2); lim = mu*np.maximum(V, 0.0)
        viol = np.logical_and(stance, Ft > (lim + 1e-6))
        return int(np.sum(viol))
    fric_front = friction_viol(APf, MLf, Vf, stance_f)
    fric_back  = friction_viol(APb, MLb, Vb, stance_b)

    # Off-stance zeros (tolerance 1 N)
    def offstance_nonzero(AP, V, ML, stance):
        nz = (~stance) & ((np.abs(AP)>1.0) | (np.abs(V)>1.0) | (np.abs(ML)>1.0))
        return int(np.sum(nz))
    off_f = offstance_nonzero(APf, Vf, MLf, stance_f)
    off_b = offstance_nonzero(APb, Vb, MLb, stance_b)

    # Double support count
    ds = int(np.sum(stance_f & stance_b))

    # Per-leg peaks in xBW
    def pkbw(x): return float(np.max(np.abs(x))/bw) if x.size else 0.0
    peaks = {
        "front": {"V_xBW": pkbw(Vf), "AP_xBW": pkbw(APf), "ML_xBW": pkbw(MLf)},
        "back":  {"V_xBW": pkbw(Vb), "AP_xBW": pkbw(APb), "ML_xBW": pkbw(MLb)}
    }

    # Net consistency (only if net present; note AP/ML expected to deviate)
    sums = {}
    if net is not None:
        APn, Vn, MLn = arr(net["AP_N"]), arr(net["Vertical_N"]), arr(net["ML_N"])
        def rmse(a,b): 
            d = a-b; return float(np.sqrt(np.nanmean(d*d))) if a.size else 0.0
        sums = {
            "vertical_sum_rmse_N": rmse(Vf+Vb, Vn),
            "AP_sum_rmse_N":       rmse(APf+APb, APn),
            "ML_sum_rmse_N":       rmse(MLf+MLb, MLn)
        }

    return {
        "friction_violations": {"front": fric_front, "back": fric_back},
        "off_stance_nonzeros": {"front": off_f, "back": off_b},
        "double_support_frames": ds,
        "peaks_xBW": peaks,
        **({"sum_checks_rmse": sums} if sums else {})
    }

# --------------------- Core run (CAPPED only) ----------------------

def run_capped_only(anthro: Dict[str,Any], fps: float, bfc: int, ffc: int, rel: int,
                    frames_side: list, frames_front: list,
                    mu: float = MU_DEFAULT) -> Dict[str, Any]:

    # Slice window
    Fs = frames_side[bfc:rel+1]
    Ff = frames_front[bfc:rel+1]
    T  = len(Fs)
    if T <= 2: raise SystemExit("Too few frames in BFC→Release window.")

    # Mass & segments
    mass = float(anthro["anthropometrics"]["weight"]["kg"])
    bw   = mass * G
    seg_cm = anthro["anthropometrics"]["segment_lengths_cm"]
    seg_m  = {k: seg_cm[k]/100.0 for k in ["thigh_length","shank_length","foot_length","pelvic_width"]}
    segs   = build_segments(mass)

    # Scales
    rat=[]
    for fr in Fs:
        for a,b,L in [
            ("left_hip","left_knee", seg_m["thigh_length"]),
            ("right_hip","right_knee",seg_m["thigh_length"]),
            ("left_knee","left_ankle", seg_m["shank_length"]),
            ("right_knee","right_ankle",seg_m["shank_length"]),
            ("left_ankle","right_ankle", None)  # ignored in ratio
        ]:
            if L is None: continue
            dpx=dist_px(kp(fr,a), kp(fr,b))
            if L and dpx and dpx>1: rat.append(L/dpx)
    scale_side = float(np.nanmedian(rat)) if rat else np.nan
    ffc_local  = ffc - bfc
    pelv_px = dist_px(kp(Ff[ffc_local], "left_hip"), kp(Ff[ffc_local], "right_hip"))
    scale_front = float(seg_m["pelvic_width"]/pelv_px) if (pelv_px and pelv_px>0) else np.nan
    img_h_side  = infer_img_h(Fs)
    img_h_front = infer_img_h(Ff)

    # Identify front/back leg
    L_ank = to_xy(Fs, "left_ankle",  img_h_side, scale_side)
    R_ank = to_xy(Fs, "right_ankle", img_h_side, scale_side)
    rear_is_L = L_ank[0,0] < R_ank[0,0]
    front_tag = "right" if rear_is_L else "left"
    back_tag  = "left"  if rear_is_L else "right"

    # COM & Net GRFs (AP/V from side; ML from front)
    COM_side  = try_savgol(whole_body_com(Fs, img_h_side,  scale_side,  segs), win=15, poly=3)
    COM_front = try_savgol(whole_body_com(Ff, img_h_front, scale_front, segs), win=15, poly=3)
    aCOM_side  = finite_diff2(COM_side,  fps)
    aCOM_front = finite_diff2(COM_front, fps)
    GRF_side   = mass*(aCOM_side  + np.array([0.0, -G]))
    GRF_front  = mass*(aCOM_front + np.array([0.0, -G]))
    F_AP_net   = GRF_side[:,0]
    F_V_net    = np.maximum(GRF_side[:,1], 0.0)
    F_ML_net   = GRF_front[:,0]

    # BFO detection & stance
    BFO_idx = detect_bfo(Fs, back_tag, img_h_side, scale_side, ffc_local, fps)
    stance_front = np.zeros(T, dtype=bool); stance_back = np.zeros(T, dtype=bool)
    stance_front[ffc_local:T] = True
    stance_back[0:BFO_idx+1]  = True

    # Foot kinematics & COPs
    def foot_points(tag):
        ankle=to_xy(Fs, f"{tag}_ankle",      img_h_side, scale_side)
        heel =to_xy(Fs, f"{tag}_heel",       img_h_side, scale_side)
        toe  =to_xy(Fs, f"{tag}_foot_index", img_h_side, scale_side)
        knee =to_xy(Fs, f"{tag}_knee",       img_h_side, scale_side)
        return ankle,heel,toe,knee
    ank_f, heel_f, toe_f, knee_f = foot_points(front_tag)
    ank_b, heel_b, toe_b, knee_b = foot_points(back_tag)
    hip_mid = 0.5*(to_xy(Fs,"left_hip",img_h_side,scale_side) + to_xy(Fs,"right_hip",img_h_side,scale_side))

    def phase_frac(t,start,end):
        if end<=start: return 0.0
        return min(1.0,max(0.0,(t-start)/(end-start)))

    COP_f = np.zeros((T,2), float); COP_b = np.zeros((T,2), float)
    for t in range(T):
        if stance_front[t]:
            s=phase_frac(t, ffc_local, T-1); alpha=0.40+0.35*s
            COP_f[t]=heel_f[t]+alpha*(toe_f[t]-heel_f[t])
        else:
            COP_f[t]=heel_f[t]
        if stance_back[t]:
            s=phase_frac(t, 0, BFO_idx);     alpha=0.40+0.30*s
            COP_b[t]=heel_b[t]+alpha*(toe_b[t]-heel_b[t])
        else:
            COP_b[t]=heel_b[t]

    # Split GRFs (leg-wise)
    F_AP_front=np.zeros(T); F_AP_back=np.zeros(T)
    F_V_front =np.zeros(T); F_V_back =np.zeros(T)
    F_ML_front=np.zeros(T); F_ML_back=np.zeros(T)
    for t in range(T):
        fF, fB = stance_front[t], stance_back[t]
        if fF and not fB:
            F_AP_front[t]=F_AP_net[t]; F_V_front[t]=F_V_net[t]; F_ML_front[t]=F_ML_net[t]
        elif fB and not fF:
            F_AP_back[t] =F_AP_net[t];  F_V_back[t] =F_V_net[t];  F_ML_back[t] =F_ML_net[t]
        elif fF and fB:
            xCOM=COM_side[t,0]; xf=COP_f[t,0]; xb=COP_b[t,0]
            df=abs(xCOM-xf); db=abs(xCOM-xb); denom=df+db
            wF = 0.5 if (not np.isfinite(denom) or denom<1e-4) else db/denom
            wF = float(min(1.0, max(0.0, wF)))
            F_AP_front[t]=wF*F_AP_net[t];  F_V_front[t]=wF*F_V_net[t];  F_ML_front[t]=wF*F_ML_net[t]
            F_AP_back[t] =(1-wF)*F_AP_net[t]; F_V_back[t] =(1-wF)*F_V_net[t]; F_ML_back[t] =(1-wF)*F_ML_net[t]

    # Per-foot friction guard (pre-cap)
    F_AP_front, F_ML_front = enforce_friction(F_AP_front, F_ML_front, F_V_front, MU_DEFAULT)
    F_AP_back,  F_ML_back  = enforce_friction(F_AP_back,  F_ML_back,  F_V_back,  MU_DEFAULT)

    # CAPPING (report-safe)
    capAP = CAP_AP_XBW * bw
    capML = CAP_ML_XBW * bw
    APf_c = np.clip(F_AP_front, -capAP, capAP)
    APb_c = np.clip(F_AP_back,  -capAP, capAP)
    MLf_c = np.clip(F_ML_front, -capML, capML)
    MLb_c = np.clip(F_ML_back,  -capML, capML)
    Vf_c  = F_V_front.copy()
    Vb_c  = F_V_back.copy()

    # Inverse dynamics on capped AP + Vertical
    stresses_front_cap = inv_chain_leg(front_tag, stance_front, APf_c, Vf_c,
                                       ank_f, knee_f, hip_mid, heel_f, toe_f, mass, fps,
                                       front_tag, ffc_local, BFO_idx)
    stresses_back_cap  = inv_chain_leg(back_tag,  stance_back,  APb_c, Vb_c,
                                       ank_b, knee_b, hip_mid, heel_b, toe_b, mass, fps,
                                       front_tag, ffc_local, BFO_idx)

    # Build capped JSON (ONLY)
    capped = {
        "meta": {
            "fps": float(fps), "mass_kg": mass,
            "window_frames": {"BFC": int(bfc), "FFC": int(ffc), "BFO": int(BFO_idx + bfc), "Release": int(rel)},
            "scale_side_m_per_px": float(scale_side), "scale_front_m_per_px": float(scale_front),
            "front_leg": front_tag, "back_leg": back_tag,
            "split_method": "COM_distance_weighting", "mu_friction": MU_DEFAULT,
            "caps": {"AP": "±3×BW per foot", "ML": "≤1×BW per foot", "Vertical": "uncapped"},
            "indices_origin": "global"
        },
        "stance_masks": {"front_leg": stance_front.astype(int).tolist(),
                         "back_leg":  stance_back.astype(int).tolist()},
        "grf_split": {
            "front": {"AP_N": APf_c.tolist(), "Vertical_N": Vf_c.tolist(), "ML_N": MLf_c.tolist()},
            "back":  {"AP_N": APb_c.tolist(), "Vertical_N": Vb_c.tolist(), "ML_N": MLb_c.tolist()},
            "net":   {"AP_N": F_AP_net.tolist(), "Vertical_N": F_V_net.tolist(), "ML_N": F_ML_net.tolist()}
        },
        "stresses": {"front_leg": stresses_front_cap, "back_leg": stresses_back_cap}
    }

    # Validations (on capped)
    capped["meta"]["validation"] = validate_payload(capped, bw, MU_DEFAULT)
    return capped

# ------------------------ CLI (your main) ------------------------

def main():
    ap = argparse.ArgumentParser(description="Delivery-stride stress estimation (2-D).")
    ap.add_argument("--anthro", required=True, help="Path to anthropometrics JSON (e.g., Aashish).")
    ap.add_argument("--phased", help="Single phased JSON (contains frames_side/front or frames).")
    ap.add_argument("--phased_side", help="Side-view phased JSON (contains frames or frames_side).")
    ap.add_argument("--phased_front", help="Front-view phased JSON (contains frames or frames_front).")
    ap.add_argument("--fps", type=float, default=None, help="Override frames-per-second (e.g., 90).")
    ap.add_argument("--out", default="stresses_out.json", help="Output JSON path.")
    ap.add_argument("--timing_sidecar", help="Optional annotate_video timing sidecar JSON to embed BFC→Release repeats mapping for sync.")
    args = ap.parse_args()

    with open(args.anthro, "r", encoding="utf-8") as f:
        anthro = json.load(f)

    # Load phased data (auto-read fps & events, allow override)
    if args.phased:
        fps, bfc, ffc, rel, frames_side, frames_front = load_combined(args.phased, fps_override=args.fps)
    elif args.phased_side and args.phased_front:
        fps, bfc, ffc, rel, frames_side, frames_front = load_split(args.phased_side, args.phased_front, fps_override=args.fps)
    else:
        raise SystemExit("Provide either --phased OR both --phased_side and --phased_front.")

    capped = run_capped_only(anthro, fps, bfc, ffc, rel, frames_side, frames_front)

    # If a timing sidecar is provided (or can be inferred), embed a sync mapping for the BFC→Release window
    sidecar_path = args.timing_sidecar
    if not sidecar_path:
        # Auto-detect: if phased_side provided, look for timing.json in same folder
        try:
            probe_base = args.phased_side or args.phased_front or args.phased
            if probe_base:
                folder = os.path.dirname(os.path.abspath(probe_base))
                candidate = os.path.join(folder, "timing.json")
                if os.path.exists(candidate):
                    sidecar_path = candidate
        except Exception:
            pass

    if sidecar_path:
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                timing = json.load(f)
            repeats = timing.get("repeats_per_frame")
            output_fps = timing.get("fps")
            if isinstance(repeats, list) and (rel is not None) and len(repeats) >= (rel+1):
                # Slice repeats for the window [bfc, rel]
                repeats_window = [int(r) for r in repeats[bfc:rel+1]]
                # Cumulative within the window
                cumulative_window = []
                run = 0
                for r in repeats_window:
                    run += int(r)
                    cumulative_window.append(run)
                # Output offset up to frame (bfc-1)
                output_offset = 0
                if bfc > 0:
                    pref = 0
                    for r in repeats[:bfc]:
                        pref += int(r)
                    output_offset = pref
                # Optional: explicit start/end indices and timestamps per source frame in window
                start_indices = []
                end_indices = []
                start_times = []
                end_times = []
                for i, cum in enumerate(cumulative_window):
                    start = output_offset + (cumulative_window[i-1] if i>0 else 0)
                    end = output_offset + cum - 1
                    start_indices.append(int(start))
                    end_indices.append(int(end))
                    if isinstance(output_fps, (int, float)) and output_fps and output_fps>0:
                        start_times.append(float(start)/float(output_fps))
                        end_times.append(float(end)/float(output_fps))
                capped.setdefault("meta", {})["timing_sync"] = {
                    "timing_sidecar": sidecar_path,
                    "output_video": timing.get("output_video"),
                    "output_fps": output_fps,
                    "window_frames": {"BFC": int(bfc), "FFC": int(ffc), "Release": int(rel)},
                    "repeats_window": repeats_window,
                    "cumulative_output_frames_window": cumulative_window,
                    "output_offset_before_window": int(output_offset),
                    "output_frame_start_indices_window": start_indices,
                    "output_frame_end_indices_window": end_indices,
                    "output_frame_start_times_s_window": start_times,
                    "output_frame_end_times_s_window": end_times
                }
        except Exception as e:
            # Non-fatal; proceed without timing sync
            capped.setdefault("meta", {})["timing_sync_error"] = str(e)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(capped, f, ensure_ascii=False, indent=2)
    print("[stress_estimation] wrote (capped only):", args.out)

if __name__ == "__main__":
    main()
