#!/usr/bin/env python3
"""
mocap_qc.py — Batch QC for BVH motion capture files.

Checks per file:
  FJ  - Frame Jump      : sudden pops in root position / any joint rotation
  SE  - Static Error    : dead/frozen takes (no root travel AND no rotation activity)
  Jit - Jitter          : high-frequency noise (angular acceleration per joint)
  Occ - Occlusion       : active joints frozen for N+ consecutive frames (held/gap-filled markers)
  GP  - Ground Penetration : FK world positions dipping below estimated ground plane
  Sym - Symmetry        : Left/Right joint pairs with mismatched motion energy

All rotation metrics are computed in rotation-matrix space (geodesic angles),
NOT raw Euler channels, so gimbal/euler flips (±180 wraps) don't produce false
positives. In the report, "channel" counts for Jitter/Occlusion refer to
rotation-bearing joints.

Output: CSV report (one row per file) with all metrics + pass/fail per check.

Usage:
  python3 mocap_qc.py <folder_or_file> [-o report.csv] [options]

Options (defaults tuned for 100-120fps human mocap, units = cm):
  --fj-pos-thresh   cm/frame root position jump threshold        [5.0]
  --fj-rot-thresh   deg/frame rotation jump threshold            [15.0]
  --fj-max-pct      max % flagged frames to pass                 [1.0]
  --se-min-disp     min root path length (cm) for non-static     [10.0]
  --se-min-rotstd   min max-channel rotation std (deg)           [2.0]
  --jit-thresh      max per-channel mean |accel| (deg/frame^2)   [2.0]
  --occ-run         consecutive frozen frames to count occlusion [5]
  --occ-max-pct     max % occluded frames to pass                [5.0]
  --gp-tol          penetration depth tolerance (cm)             [3.0]
  --gp-max-pct      max % penetrating frames to pass             [5.0]
  --sym-thresh      max L/R motion-energy asymmetry % to pass    [40.0]
"""
import argparse
import csv
import math
import os
import re
import sys

import numpy as np

# ---------------------------------------------------------------- BVH parsing

class Joint:
    __slots__ = ("name", "parent", "offset", "channels", "chan_idx", "children",
                 "end_offset")
    def __init__(self, name, parent):
        self.name = name
        self.parent = parent
        self.offset = np.zeros(3)
        self.channels = []
        self.chan_idx = []          # indices into the motion columns
        self.children = []
        self.end_offset = None      # End Site offset if leaf


class BVH:
    def __init__(self, path):
        self.path = path
        self.joints = []            # depth-first order, joints[0] = root
        self.frames = 0
        self.frame_time = 1 / 30
        self.motion = None          # (frames, channels)
        self.channel_names = []     # "Joint:Xposition" per column
        self._parse(path)

    def _parse(self, path):
        with open(path, "r") as f:
            text = f.read()
        tokens = text.split()
        i = 0
        n = len(tokens)
        stack = []
        cur = None
        chan_count = 0
        while i < n:
            t = tokens[i]
            if t in ("ROOT", "JOINT"):
                j = Joint(tokens[i + 1], cur)
                if cur is not None:
                    cur.children.append(j)
                self.joints.append(j)
                stack.append(j)
                cur = j
                i += 2
            elif t == "End":            # End Site
                i += 2                  # skip "Site"
                # read { OFFSET x y z }
                while tokens[i] != "OFFSET":
                    i += 1
                cur.end_offset = np.array(
                    [float(tokens[i + 1]), float(tokens[i + 2]), float(tokens[i + 3])])
                i += 4
                while tokens[i] != "}":
                    i += 1
                i += 1
            elif t == "OFFSET":
                cur.offset = np.array(
                    [float(tokens[i + 1]), float(tokens[i + 2]), float(tokens[i + 3])])
                i += 4
            elif t == "CHANNELS":
                c = int(tokens[i + 1])
                cur.channels = tokens[i + 2:i + 2 + c]
                cur.chan_idx = list(range(chan_count, chan_count + c))
                for ch in cur.channels:
                    self.channel_names.append(f"{cur.name}:{ch}")
                chan_count += c
                i += 2 + c
            elif t == "{":
                i += 1
            elif t == "}":
                stack.pop()
                cur = stack[-1] if stack else None
                i += 1
            elif t == "MOTION":
                i += 1
                assert tokens[i] == "Frames:"
                self.frames = int(tokens[i + 1])
                i += 2
                assert tokens[i] == "Frame" and tokens[i + 1] == "Time:"
                self.frame_time = float(tokens[i + 2])
                i += 3
                vals = np.array(tokens[i:], dtype=np.float64)
                self.motion = vals.reshape(self.frames, chan_count)
                break
            else:
                i += 1

    # -------- channel helpers
    def pos_columns(self, joint):
        return [joint.chan_idx[k] for k, ch in enumerate(joint.channels)
                if ch.endswith("position")]

    def rot_columns_all(self):
        return [c for c, name in enumerate(self.channel_names)
                if name.endswith("rotation")]

    def _axis_rot(self, angles_deg, axis):
        F = len(angles_deg)
        a = np.radians(angles_deg)
        c, s = np.cos(a), np.sin(a)
        R = np.zeros((F, 3, 3))
        if axis == "X":
            R[:, 0, 0] = 1
            R[:, 1, 1], R[:, 1, 2] = c, -s
            R[:, 2, 1], R[:, 2, 2] = s, c
        elif axis == "Y":
            R[:, 1, 1] = 1
            R[:, 0, 0], R[:, 0, 2] = c, s
            R[:, 2, 0], R[:, 2, 2] = -s, c
        else:
            R[:, 2, 2] = 1
            R[:, 0, 0], R[:, 0, 1] = c, -s
            R[:, 1, 0], R[:, 1, 1] = s, c
        return R

    def local_rotations(self):
        """Per-joint local rotation matrices for all frames.
        Returns (joint_names, R) with R shape (J, F, 3, 3). Cached."""
        if getattr(self, "_locrot", None) is not None:
            return self._locrot
        names, mats = [], []
        for j in self.joints:
            rchans = [(k, ch) for k, ch in enumerate(j.channels)
                      if ch.endswith("rotation")]
            if not rchans:
                continue
            R = np.tile(np.eye(3), (self.frames, 1, 1))
            for k, ch in rchans:
                R = np.einsum("fij,fjk->fik", R,
                              self._axis_rot(self.motion[:, j.chan_idx[k]], ch[0]))
            names.append(j.name)
            mats.append(R)
        self._locrot = (names, np.stack(mats))
        return self._locrot

    # -------- forward kinematics -> world positions (frames, joints(+ends), 3)
    def fk(self):
        F = self.frames
        axis_rot = self._axis_rot
        world_R = {}
        world_p = {}
        names = []
        positions = []
        for j in self.joints:
            R = np.tile(np.eye(3), (F, 1, 1))
            offset_world = None
            pos = np.zeros((F, 3))
            for k, ch in enumerate(j.channels):
                col = self.motion[:, j.chan_idx[k]]
                if ch.endswith("rotation"):
                    R = np.einsum("fij,fjk->fik", R, axis_rot(col, ch[0]))
                elif ch == "Xposition":
                    pos[:, 0] = col
                elif ch == "Yposition":
                    pos[:, 1] = col
                elif ch == "Zposition":
                    pos[:, 2] = col
            if j.parent is None:
                world_p[j.name] = pos + j.offset
                world_R[j.name] = R
            else:
                pR = world_R[j.parent.name]
                world_p[j.name] = world_p[j.parent.name] + \
                    np.einsum("fij,j->fi", pR, j.offset)
                world_R[j.name] = np.einsum("fij,fjk->fik", pR, R)
            names.append(j.name)
            positions.append(world_p[j.name])
            if j.end_offset is not None:
                names.append(j.name + "_End")
                positions.append(world_p[j.name] +
                                 np.einsum("fij,j->fi", world_R[j.name], j.end_offset))
        return names, np.stack(positions, axis=1)   # (F, J, 3)


# ---------------------------------------------------------------- QC checks

def wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


def geodesic_velocity(bvh):
    """Angular speed per joint between consecutive frames, in degrees.
    Returns (joint_names, vel) with vel shape (F-1, J). Gimbal-flip safe."""
    names, R = bvh.local_rotations()                    # (J, F, 3, 3)
    rel = np.einsum("jfba,jfbc->jfac", R[:, :-1], R[:, 1:])   # R_t^T R_{t+1}
    tr = np.clip((np.trace(rel, axis1=2, axis2=3) - 1.0) / 2.0, -1.0, 1.0)
    return names, np.degrees(np.arccos(tr)).T           # (F-1, J)


def check_frame_jump(bvh, pos_thresh, rot_thresh, max_pct):
    root = bvh.joints[0]
    pcols = bvh.pos_columns(root)
    flagged = np.zeros(max(bvh.frames - 1, 1), dtype=bool)
    max_pos_v = 0.0
    if pcols:
        pv = np.linalg.norm(np.diff(bvh.motion[:, pcols], axis=0), axis=1)
        max_pos_v = float(pv.max()) if len(pv) else 0.0
        flagged |= pv > pos_thresh
    _, rv = geodesic_velocity(bvh)                      # (F-1, J), deg/frame
    max_rot_v = float(rv.max()) if rv.size else 0.0
    flagged |= (rv > rot_thresh).any(axis=1)
    n_flag = int(flagged.sum())
    pct = 100.0 * n_flag / max(bvh.frames - 1, 1)
    return {
        "FJ Max Pos Velocity (cm/frame)": round(max_pos_v, 3),
        "FJ Max Rot Velocity (deg/frame)": round(max_rot_v, 3),
        "FJ Pos Threshold (cm)": pos_thresh,
        "FJ Rot Threshold (deg)": rot_thresh,
        "FJ Flagged Frames": n_flag,
        "FJ Flagged (%)": round(pct, 3),
        "FJ Passed": pct <= max_pct,
    }


def joint_rotation_activity(bvh):
    """Per-joint std over time of geodesic angle from the first frame (deg).
    Representation-independent measure of how much each joint rotates."""
    names, R = bvh.local_rotations()                    # (J, F, 3, 3)
    rel = np.einsum("jba,jfbc->jfac", R[:, 0], R)       # R_0^T R_t
    tr = np.clip((np.trace(rel, axis1=2, axis2=3) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.degrees(np.arccos(tr))                     # (J, F)
    return names, ang.std(axis=1)                       # (J,)


def check_static(bvh, min_disp, min_rotstd):
    root = bvh.joints[0]
    pcols = bvh.pos_columns(root)
    path = 0.0
    if pcols:
        path = float(np.linalg.norm(
            np.diff(bvh.motion[:, pcols], axis=0), axis=1).sum())
    _, act = joint_rotation_activity(bvh)
    rot_std = float(act.max()) if act.size else 0.0
    passed = (path >= min_disp) or (rot_std >= min_rotstd)
    return {
        "SE Root Path (cm)": round(path, 2),
        "SE Max Rot Std (deg)": round(rot_std, 3),
        "SE Min Root Disp (cm)": min_disp,
        "SE Min Rot Std (deg)": min_rotstd,
        "SE Passed": passed,
    }


def check_jitter(bvh, thresh):
    """Jitter = mean |angular acceleration| per joint (deg/frame^2),
    computed as |v_t+1 - v_t| on geodesic angular speed. Gimbal-safe."""
    names, vel = geodesic_velocity(bvh)                 # (F-1, J)
    total = len(names)
    _, act = joint_rotation_activity(bvh)
    active = np.where(act > 0.01)[0]
    if bvh.frames < 3 or len(active) == 0:
        return {"Jitter Score": 0.0, "Jitter Max Channel Jitter": 0.0,
                "Jitter Active Channels": 0, "Jitter Total Channels": total,
                "Jitter Threshold": thresh, "Jitter Passed": True}
    accel = np.abs(np.diff(vel[:, active], axis=0))     # (F-2, active)
    per_joint = accel.mean(axis=0)
    return {
        "Jitter Score": round(float(per_joint.mean()), 4),
        "Jitter Max Channel Jitter": round(float(per_joint.max()), 4),
        "Jitter Active Channels": int(len(active)),
        "Jitter Total Channels": total,
        "Jitter Threshold": thresh,
        "Jitter Passed": bool(per_joint.max() <= thresh),
    }


def check_occlusion(bvh, run_len, max_pct):
    """Occlusion/held markers: active joints whose rotation is exactly frozen
    for run_len+ consecutive frames."""
    names, vel = geodesic_velocity(bvh)                 # (F-1, J)
    _, act = joint_rotation_activity(bvh)
    active = np.where(act > 0.01)[0]
    if len(active) == 0 or bvh.frames < run_len + 1:
        return {"Occlusion Occluded Frames": 0, "Occlusion (%)": 0.0,
                "Occlusion Active Channels Checked": int(len(active)),
                "Occlusion Threshold (%)": max_pct, "Occlusion Passed": True}
    frozen = vel[:, active] < 1e-6                      # (F-1, active)
    occluded = np.zeros(bvh.frames, dtype=bool)
    for c in range(frozen.shape[1]):
        col = frozen[:, c]
        # find runs of True with length >= run_len
        idx = np.flatnonzero(np.diff(np.concatenate(([0], col.view(np.int8), [0]))))
        for s, e in zip(idx[::2], idx[1::2]):
            if e - s >= run_len:
                occluded[s:e + 1] = True
    n = int(occluded.sum())
    pct = 100.0 * n / bvh.frames
    return {
        "Occlusion Occluded Frames": n,
        "Occlusion (%)": round(pct, 3),
        "Occlusion Active Channels Checked": int(len(active)),
        "Occlusion Threshold (%)": max_pct,
        "Occlusion Passed": pct <= max_pct,
    }


def check_ground_penetration(bvh, tol, max_pct):
    names, P = bvh.fk()                                # (F, J, 3)
    ys = P[:, :, 1]
    per_frame_min = ys.min(axis=1)
    ground_y = float(np.percentile(per_frame_min, 5))  # robust ground estimate
    depth = ground_y - ys                              # >0 => below ground
    pen = depth > tol
    pen_frames = pen.any(axis=1)
    n = int(pen_frames.sum())
    pct = 100.0 * n / bvh.frames
    worst_joint, worst_depth = "", 0.0
    if depth.max() > tol:
        f, j = np.unravel_index(np.argmax(depth), depth.shape)
        worst_joint = names[j]
        worst_depth = float(depth[f, j])
    return {
        "GP Penetrating Frames": n,
        "GP Penetration (%)": round(pct, 3),
        "GP Worst Joint": worst_joint,
        "GP Worst Depth (cm)": round(worst_depth, 3),
        "GP Ground Plane Y": round(ground_y, 3),
        "GP Depth Tolerance (cm)": tol,
        "GP Threshold (%)": max_pct,
        "GP Passed": pct <= max_pct,
    }


def check_symmetry(bvh, thresh, min_energy=1.0):
    # motion energy = std of geodesic angle from first frame; compare L/R pairs.
    # Pairs where both sides move < min_energy deg are skipped (idle fingers
    # etc. would otherwise produce meaningless huge ratios).
    names, act = joint_rotation_activity(bvh)
    energy = dict(zip(names, act.astype(float)))
    pairs, asyms = [], []
    for name, e_l in energy.items():
        if "Left" in name:
            rname = name.replace("Left", "Right")
            if rname in energy:
                e_r = energy[rname]
                base = max(e_l, e_r)
                if base < min_energy:
                    continue
                asym = 100.0 * abs(e_l - e_r) / base
                pairs.append((name, rname))
                asyms.append(asym)
    if not pairs:
        return {"Symmetry Passed": True, "Sym Pairs Checked": 0,
                "Sym Max Asymmetry (%)": 0.0, "Sym Asymmetric Pairs": 0,
                "Sym Threshold (%)": thresh}
    asyms = np.array(asyms)
    n_bad = int((asyms > thresh).sum())
    return {
        "Symmetry Passed": n_bad == 0,
        "Sym Pairs Checked": len(pairs),
        "Sym Max Asymmetry (%)": round(float(asyms.max()), 2),
        "Sym Asymmetric Pairs": n_bad,
        "Sym Threshold (%)": thresh,
    }


# ---------------------------------------------------------------- driver

COLUMNS = [
    "File", "Action (Shot Log)", "Actor", "Overall Passed",
    "Joints", "Frames", "FPS", "Duration (sec)", "Channels",
    "FJ Max Pos Velocity (cm/frame)", "FJ Max Rot Velocity (deg/frame)",
    "FJ Pos Threshold (cm)", "FJ Rot Threshold (deg)",
    "FJ Flagged Frames", "FJ Flagged (%)", "FJ Passed",
    "SE Root Path (cm)", "SE Max Rot Std (deg)",
    "SE Min Root Disp (cm)", "SE Min Rot Std (deg)", "SE Passed",
    "Jitter Score", "Jitter Max Channel Jitter", "Jitter Active Channels",
    "Jitter Total Channels", "Jitter Threshold", "Jitter Passed",
    "Occlusion Occluded Frames", "Occlusion (%)",
    "Occlusion Active Channels Checked", "Occlusion Threshold (%)",
    "Occlusion Passed",
    "GP Penetrating Frames", "GP Penetration (%)", "GP Worst Joint",
    "GP Worst Depth (cm)", "GP Ground Plane Y", "GP Depth Tolerance (cm)",
    "GP Threshold (%)", "GP Passed",
    "Symmetry Passed", "Sym Pairs Checked", "Sym Max Asymmetry (%)",
    "Sym Asymmetric Pairs", "Sym Threshold (%)",
]


def parse_shot_info(path):
    """Action = parent folder name; Actor = trailing token of filename."""
    action = os.path.basename(os.path.dirname(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"_([A-Za-z]+)$", stem)
    actor = m.group(1) if m else ""
    return action, actor


def qc_file(path, args):
    bvh = BVH(path)
    fps = round(1.0 / bvh.frame_time, 2)
    action, actor = parse_shot_info(path)
    row = {
        "File": os.path.basename(path),
        "Action (Shot Log)": action,
        "Actor": actor,
        "Joints": len(bvh.joints),
        "Frames": bvh.frames,
        "FPS": fps,
        "Duration (sec)": round(bvh.frames * bvh.frame_time, 2),
        "Channels": bvh.motion.shape[1],
    }
    row.update(check_frame_jump(bvh, args.fj_pos_thresh, args.fj_rot_thresh,
                                args.fj_max_pct))
    row.update(check_static(bvh, args.se_min_disp, args.se_min_rotstd))
    row.update(check_jitter(bvh, args.jit_thresh))
    row.update(check_occlusion(bvh, args.occ_run, args.occ_max_pct))
    row.update(check_ground_penetration(bvh, args.gp_tol, args.gp_max_pct))
    row.update(check_symmetry(bvh, args.sym_thresh, args.sym_min_energy))
    row["Overall Passed"] = all(
        row[k] for k in ("FJ Passed", "SE Passed", "Jitter Passed",
                         "Occlusion Passed", "GP Passed", "Symmetry Passed"))
    return row


def main():
    ap = argparse.ArgumentParser(description="BVH mocap QC")
    ap.add_argument("input", help="BVH file or folder (recursive)")
    ap.add_argument("-o", "--output", default="qc_report.csv")
    ap.add_argument("--fj-pos-thresh", type=float, default=5.0)
    ap.add_argument("--fj-rot-thresh", type=float, default=15.0)
    ap.add_argument("--fj-max-pct", type=float, default=1.0)
    ap.add_argument("--se-min-disp", type=float, default=10.0)
    ap.add_argument("--se-min-rotstd", type=float, default=2.0)
    ap.add_argument("--jit-thresh", type=float, default=2.0)
    ap.add_argument("--occ-run", type=int, default=5)
    ap.add_argument("--occ-max-pct", type=float, default=5.0)
    ap.add_argument("--gp-tol", type=float, default=3.0)
    ap.add_argument("--gp-max-pct", type=float, default=5.0)
    ap.add_argument("--sym-thresh", type=float, default=40.0)
    ap.add_argument("--sym-min-energy", type=float, default=1.0,
                    help="skip L/R pairs where both sides move < this (deg)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(args.input) for f in fs
            if f.lower().endswith(".bvh"))
    else:
        files = [args.input]
    if not files:
        sys.exit("No BVH files found.")

    rows = []
    for p in files:
        try:
            row = qc_file(p, args)
        except Exception as e:
            row = {c: "" for c in COLUMNS}
            row.update({"File": os.path.basename(p),
                        "Overall Passed": False,
                        "Action (Shot Log)": f"ERROR: {e}"})
        rows.append(row)
        status = "PASS" if row.get("Overall Passed") else "FAIL"
        print(f"[{status}] {row['File']}")

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(1 for r in rows if r.get("Overall Passed") is True)
    print(f"\n{n_pass}/{len(rows)} passed. Report: {args.output}")


if __name__ == "__main__":
    main()
