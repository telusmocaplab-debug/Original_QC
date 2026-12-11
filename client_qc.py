#!/usr/bin/env python3
"""
client_qc.py — reproduces the client's QC sheet, column for column.

Emits exactly the columns in the client's workbook, in the same order, with the
same two-row group header, so the output pastes straight into their sheet:

  File Info | Metadata | Frame Jump | Static Episode | Jitter | Occlusion
            | Ground Penetration | Left-Right Symmetry Check

    python3 client_qc.py /path/to/clips -o qc_sheet.csv
    python3 client_qc.py /path/to/clips --motion-map motions.csv --xlsx qc_sheet.xlsx
    python3 client_qc.py clip049.bvh --gp-threshold-pct 5 --fj-rot-threshold 15

Every threshold is a CLI flag (see --help) and every threshold is echoed into the
output row, exactly as the client does, so a reviewer can see what it was graded
against.

PASS/FAIL logic, as inferred from the client's sample rows:

  Frame Jump   frame is flagged if max |pos delta| > FJ pos threshold (cm/frame)
               OR max wrapped |rot delta| > FJ rot threshold (deg/frame).
               PASS if flagged% <= FJ threshold%.
  Static Ep.   PASS if root path length > min root displacement
               AND max per-channel rotation std > min rot std.
               (Catches a clip that never moves at all.)
  Jitter       per active channel, mean |2nd difference|; score = mean across
               active channels. PASS if score <= jitter threshold.
               Max channel jitter is reported but does not gate.
  Occlusion    frame is occluded if >= occl fraction of ACTIVE channels are
               frozen vs the previous frame. PASS if occluded% <= threshold%.
  Ground Pen.  frame penetrates if any joint's world Y < ground plane - depth
               tolerance. PASS if penetrating% <= threshold%.
  Symmetry     bone length (|offset|) of each Left*/Right* pair, fingers
               excluded. asymmetry% = |L-R| / mean * 100.
               PASS if max asymmetry% <= threshold%.
  Overall      PASS only if every block above passes.

Note on the rotation delta: differences are wrapped into [0, 180], which is why
the client's sheet tops out at exactly 180.0000 rather than 360.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import OrderedDict

import numpy as np

# --------------------------------------------------------------- defaults ---
D = {
    "fj_pos_threshold_cm": 10.0,
    "fj_rot_threshold_deg": 15.0,
    "fj_threshold_pct": 2.0,       # not in the client sheet; their rows top out at 1.32
    "se_min_root_disp_cm": 5.0,
    "se_min_rot_std_deg": 1.0,
    "jitter_threshold": 2.0,
    "occl_threshold_pct": 5.0,
    "occl_frozen_fraction": 1.0,   # share of active channels frozen -> occluded frame
    "occl_eps": 1e-6,
    "gp_ground_plane_y": 0.0,
    "gp_depth_tolerance_cm": 1.5,
    "gp_threshold_pct": 5.0,
    "sym_threshold_pct": 3.0,
    "active_channel_eps": 1e-6,    # std above this = active channel
    "jitter_mode": "wrapped",      # "wrapped" (seam-safe) or "raw" (naive 2nd diff)
    "wrap_threshold_pct": 2.0,     # extended: % of transitions that may wrap
    "deadair_threshold_pct": 10.0, # extended: % of clip allowed as static head+tail
}

EXTRA_GROUPS = [("Wrap Chatter (extended)", 5), ("Dead Air (extended)", 4)]
EXTRA_COLS = [
    "Wrap Total", "Wrap Worst Channel", "Wrap Worst (%)", "Wrap Threshold (%)",
    "Wrap Passed",
    "Dead Air Head (sec)", "Dead Air Tail (sec)", "Dead Air (%)", "Dead Air Passed",
]

FINGER_TOKENS = ("thumb", "index", "middle", "ring", "pinky", "finger")

GROUPS = [
    ("File Info", 4), ("Metadata", 5), ("Frame Jump", 7), ("Static Episode", 5),
    ("Jitter", 6), ("Occlusion", 5), ("Ground Penetration", 8),
    ("Left-Right Symmetry Check", 5),
]
COLS = [
    "File", "Motion", "Actor", "Overall Passed",
    "Joints", "Frames", "FPS", "Duration (sec)", "Channels",
    "FJ Max Pos Velocity (cm/frame)", "FJ Max Rot Velocity (deg/frame)",
    "FJ Pos Threshold (cm)", "FJ Rot Threshold (deg)", "FJ Flagged Frames",
    "FJ Flagged (%)", "FJ Passed",
    "SE Root Path (cm)", "SE Max Rot Std (deg)", "SE Min Root Disp (cm)",
    "SE Min Rot Std (deg)", "SE Passed",
    "Jitter Score", "Jitter Max Channel Jitter", "Jitter Active Channels",
    "Jitter Total Channels", "Jitter Threshold", "Jitter Passed",
    "Occlusion Occluded Frames", "Occlusion (%)", "Occlusion Active Channels Checked",
    "Occlusion Threshold (%)", "Occlusion Passed",
    "GP Penetrating Frames", "GP Penetration (%)", "GP Worst Joint",
    "GP Worst Depth (cm)", "GP Ground Plane Y", "GP Depth Tolerance (cm)",
    "GP Threshold (%)", "GP Passed",
    "Symmetry Passed", "Sym Pairs Checked", "Sym Max Asymmetry (%)",
    "Sym Asymmetric Pairs", "Sym Threshold (%)",
]


# ---------------------------------------------------------------- parsing ---
class Joint:
    __slots__ = ("name", "offset", "channels", "parent", "end")

    def __init__(self, name, parent=None):
        self.name = name
        self.offset = np.zeros(3)
        self.channels = []
        self.parent = parent
        self.end = None


def parse_bvh(path):
    text = open(path, "r", errors="replace").read()
    mi = text.upper().find("\nMOTION")
    if mi < 0:
        raise ValueError("no MOTION section")
    header, motion = text[:mi], text[mi:]
    tokens = header.replace("{", " { ").replace("}", " } ").split()
    joints, order, state = OrderedDict(), [], {"ci": 0}

    def parse_joint(i, parent):
        name, n = tokens[i + 1], 2
        base = name
        while name in joints:
            name = "%s#%d" % (base, n)
            n += 1
        j = Joint(name, parent)
        joints[name] = j
        order.append(j)
        i += 2
        if i < len(tokens) and tokens[i] == "{":
            i += 1
        while i < len(tokens) and tokens[i] != "}":
            t = tokens[i].upper()
            if t == "OFFSET":
                j.offset = np.array([float(x) for x in tokens[i + 1:i + 4]])
                i += 4
            elif t == "CHANNELS":
                k = int(tokens[i + 1])
                j.channels = [(c, state["ci"] + m)
                              for m, c in enumerate(tokens[i + 2:i + 2 + k])]
                state["ci"] += k
                i += 2 + k
            elif t in ("ROOT", "JOINT"):
                i = parse_joint(i, j)
            elif t == "END":
                i += 2
                if i < len(tokens) and tokens[i] == "{":
                    i += 1
                while i < len(tokens) and tokens[i] != "}":
                    if tokens[i].upper() == "OFFSET":
                        j.end = np.array([float(x) for x in tokens[i + 1:i + 4]])
                        i += 4
                    else:
                        i += 1
                i += 1
            else:
                i += 1
        return i + 1

    i = 0
    while i < len(tokens):
        if tokens[i].upper() == "ROOT":
            i = parse_joint(i, None)
        else:
            i += 1

    n_declared, frame_time, rows = None, None, []
    for line in motion.splitlines():
        s = line.strip()
        if not s or s.upper().startswith("MOTION"):
            continue
        su = s.upper()
        if su.startswith("FRAMES:"):
            n_declared = int(float(s.split(":", 1)[1]))
        elif su.startswith("FRAME TIME:"):
            frame_time = float(s.split(":", 1)[1])
        elif frame_time is not None:
            rows.append(s.split())

    width = max((len(r) for r in rows), default=0)
    data = np.full((len(rows), width), np.nan)
    for k, r in enumerate(rows):
        for m, v in enumerate(r[:width]):
            try:
                data[k, m] = float(v)
            except ValueError:
                pass
    return {"order": order, "data": data, "frame_time": frame_time,
            "n_declared": n_declared, "n_frames": len(rows), "n_channels": state["ci"]}


def _rot(axis, deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    M = np.zeros((len(deg), 3, 3))
    if axis == "X":
        M[:, 0, 0] = 1; M[:, 1, 1] = c; M[:, 1, 2] = -s; M[:, 2, 1] = s; M[:, 2, 2] = c
    elif axis == "Y":
        M[:, 1, 1] = 1; M[:, 0, 0] = c; M[:, 0, 2] = s; M[:, 2, 0] = -s; M[:, 2, 2] = c
    else:
        M[:, 2, 2] = 1; M[:, 0, 0] = c; M[:, 0, 1] = -s; M[:, 1, 0] = s; M[:, 1, 1] = c
    return M


def forward_kinematics(b):
    data, F = b["data"], b["n_frames"]
    pos, rot = OrderedDict(), {}
    for j in b["order"]:
        rots = [(c[0][0].upper(), data[:, c[1]]) for c in j.channels
                if c[0].lower().endswith("rotation")]
        trans = {c[0][0].upper(): data[:, c[1]] for c in j.channels
                 if c[0].lower().endswith("position")}
        R = np.repeat(np.eye(3)[None], F, axis=0)
        for axis, vals in rots:
            R = R @ _rot(axis, np.nan_to_num(vals))
        t = np.tile(j.offset, (F, 1)).astype(float)
        if trans:
            t = t + np.stack([np.nan_to_num(trans.get(a, np.zeros(F)))
                              for a in "XYZ"], axis=1)
        if j.parent is None:
            rot[j.name], pos[j.name] = R, t
        else:
            PR, PP = rot[j.parent.name], pos[j.parent.name]
            rot[j.name] = PR @ R
            pos[j.name] = PP + np.einsum("fij,fj->fi", PR, t)
        if j.end is not None:
            pos[j.name + "_End"] = pos[j.name] + np.einsum(
                "fij,fj->fi", rot[j.name], np.tile(j.end, (F, 1)).astype(float))
    return pos


def wrapped_delta(a):
    """|difference| wrapped into [0, 180] — matches the client's 180.0000 ceiling."""
    d = np.abs(np.diff(a, axis=0)) % 360.0
    return np.minimum(d, 360.0 - d)


# ------------------------------------------------------------------ checks --
def evaluate(path, cfg, motion="", actor=""):
    b = parse_bvh(path)
    data, F = b["data"], b["n_frames"]
    order = b["order"]
    joints = [j.name for j in order]
    fps = (1.0 / b["frame_time"]) if b["frame_time"] else float("nan")
    dur = F / fps if fps and not math.isnan(fps) else 0.0

    ch_name, pos_idx, rot_idx = {}, [], []
    for j in order:
        for c, idx in j.channels:
            ch_name[idx] = "%s.%s" % (j.name, c)
            (pos_idx if c.lower().endswith("position") else rot_idx).append(idx)

    stds = np.nanstd(data, axis=0)
    active = [i for i in range(b["n_channels"]) if stds[i] > cfg["active_channel_eps"]]

    # ---- Frame Jump
    pos_d = np.abs(np.diff(data[:, pos_idx], axis=0)) if pos_idx else np.zeros((max(F - 1, 0), 1))
    rot_d = wrapped_delta(data[:, rot_idx]) if rot_idx else np.zeros((max(F - 1, 0), 1))
    fj_max_pos = float(np.nanmax(pos_d)) if pos_d.size else 0.0
    fj_max_rot = float(np.nanmax(rot_d)) if rot_d.size else 0.0
    flagged = ((pos_d.max(axis=1) > cfg["fj_pos_threshold_cm"]) |
               (rot_d.max(axis=1) > cfg["fj_rot_threshold_deg"]))
    fj_frames = int(flagged.sum())
    fj_pct = 100.0 * fj_frames / F if F else 0.0
    fj_pass = fj_pct <= cfg["fj_threshold_pct"]

    # ---- Static Episode
    if pos_idx:
        rootp = data[:, pos_idx[:3]]
        se_path = float(np.nansum(np.linalg.norm(np.diff(rootp, axis=0), axis=1)))
    else:
        se_path = 0.0
    se_max_rot_std = float(np.nanmax(stds[rot_idx])) if rot_idx else 0.0
    se_pass = (se_path > cfg["se_min_root_disp_cm"]) and \
              (se_max_rot_std > cfg["se_min_rot_std_deg"])

    # ---- Jitter (mean |2nd difference| per active channel)
    # "wrapped" unwraps the +/-180 seam first, so a gimbal flip is not scored as
    # jitter; "raw" is the naive 2nd difference. See --jitter-mode in --help.
    jit_cols = active
    if jit_cols and F > 2:
        if cfg["jitter_mode"] == "raw":
            per_ch = np.nanmean(np.abs(np.diff(data[:, jit_cols], n=2, axis=0)), axis=0)
        else:
            signed = ((np.diff(data[:, jit_cols], axis=0) + 180.0) % 360.0) - 180.0
            per_ch = np.nanmean(np.abs(np.diff(signed, axis=0)), axis=0)
        jit_score = float(np.nanmean(per_ch))
        jit_max = float(np.nanmax(per_ch))
    else:
        jit_score = jit_max = 0.0
    jit_pass = jit_score <= cfg["jitter_threshold"]

    # ---- Occlusion (frozen active channels = gap-fill hold)
    if active and F > 1:
        frozen = np.abs(np.diff(data[:, active], axis=0)) <= cfg["occl_eps"]
        frac = frozen.mean(axis=1)
        occ_mask = frac >= cfg["occl_frozen_fraction"]
        occ_frames = int(occ_mask.sum())
    else:
        occ_frames = 0
    occ_pct = 100.0 * occ_frames / F if F else 0.0
    occ_pass = occ_pct <= cfg["occl_threshold_pct"]

    # ---- Ground Penetration (world space, frame counted once)
    pos_w = forward_kinematics(b)
    keys = list(pos_w.keys())
    Y = np.stack([pos_w[k][:, 1] for k in keys], axis=1)            # (F, J)
    limit = cfg["gp_ground_plane_y"] - cfg["gp_depth_tolerance_cm"]
    pen = Y < limit
    gp_frames = int(pen.any(axis=1).sum())
    gp_pct = 100.0 * gp_frames / F if F else 0.0
    if pen.any():
        jmin = int(np.nanargmin(Y.min(axis=0)))
        gp_joint = keys[jmin]
        gp_depth = float(Y[:, jmin].min() - cfg["gp_ground_plane_y"])
    else:
        gp_joint, gp_depth = "", 0.0
    gp_pass = gp_pct <= cfg["gp_threshold_pct"]

    # ---- Left-Right symmetry on bone lengths (fingers excluded)
    byname = {j.name: j for j in order}
    pairs, asym, bad = 0, 0.0, []
    for name, j in byname.items():
        if not name.lower().startswith("left"):
            continue
        if any(t in name.lower() for t in FINGER_TOKENS):
            continue
        mate = byname.get("Right" + name[4:])
        if mate is None:
            continue
        pairs += 1
        l, r = float(np.linalg.norm(j.offset)), float(np.linalg.norm(mate.offset))
        m = (l + r) / 2.0
        if m <= 0:
            continue
        a = abs(l - r) / m * 100.0
        asym = max(asym, a)
        if a > cfg["sym_threshold_pct"]:
            bad.append("%s/%s %.2f%%" % (name, mate.name, a))
    sym_pass = asym <= cfg["sym_threshold_pct"]

    # ---- extended: wrap chatter (invisible to the client's format — a 360 wrap
    # collapses to ~0 under the wrapped delta FJ and jitter both use)
    if rot_idx and F > 1:
        wraps = (np.abs(np.diff(data[:, rot_idx], axis=0)) > 300.0)
        per_ch_w = wraps.sum(axis=0)
        wrap_total = int(per_ch_w.sum())
        wi = int(np.argmax(per_ch_w))
        wrap_worst_ch = ch_name.get(rot_idx[wi], "") if wrap_total else ""
        wrap_worst_pct = 100.0 * per_ch_w[wi] / max(1, F - 1) if wrap_total else 0.0
    else:
        wrap_total, wrap_worst_ch, wrap_worst_pct = 0, "", 0.0
    wrap_pass = wrap_worst_pct <= cfg["wrap_threshold_pct"]

    # ---- extended: dead air at head/tail
    if pos_idx and F > 1 and fps:
        stepv = np.linalg.norm(np.diff(data[:, pos_idx[:3]], axis=0), axis=1)
        moving = stepv >= 0.02
        head = int(np.argmax(moving)) if moving.any() else len(stepv)
        tail = int(np.argmax(moving[::-1])) if moving.any() else 0
        head_s, tail_s = head / fps, tail / fps
        dead_pct = 100.0 * (head + tail) / F
    else:
        head_s = tail_s = dead_pct = 0.0
    dead_pass = dead_pct <= cfg["deadair_threshold_pct"]

    overall = all([fj_pass, se_pass, jit_pass, occ_pass, gp_pass, sym_pass])
    P = lambda ok: "PASS" if ok else "FAIL"

    row = OrderedDict(zip(COLS, [
        os.path.basename(path), motion, actor, P(overall),
        len(joints), F, round(fps, 4), round(dur, 2), b["n_channels"],
        round(fj_max_pos, 4), round(fj_max_rot, 4),
        cfg["fj_pos_threshold_cm"], cfg["fj_rot_threshold_deg"], fj_frames,
        round(fj_pct, 2), P(fj_pass),
        round(se_path, 4), round(se_max_rot_std, 4), cfg["se_min_root_disp_cm"],
        cfg["se_min_rot_std_deg"], P(se_pass),
        round(jit_score, 4), round(jit_max, 4), len(jit_cols),
        b["n_channels"], cfg["jitter_threshold"], P(jit_pass),
        occ_frames, round(occ_pct, 2), len(active),
        cfg["occl_threshold_pct"], P(occ_pass),
        gp_frames, round(gp_pct, 2), gp_joint, round(gp_depth, 4),
        cfg["gp_ground_plane_y"], cfg["gp_depth_tolerance_cm"],
        cfg["gp_threshold_pct"], P(gp_pass),
        P(sym_pass), pairs, round(asym, 2), "; ".join(bad), cfg["sym_threshold_pct"],
    ]))
    row.update(OrderedDict(zip(EXTRA_COLS, [
        wrap_total, wrap_worst_ch, round(wrap_worst_pct, 2),
        cfg["wrap_threshold_pct"], P(wrap_pass),
        round(head_s, 2), round(tail_s, 2), round(dead_pct, 2), P(dead_pass),
    ])))
    return row


# -------------------------------------------------------------------- io ----
def load_motion_map(path):
    m = {}
    with open(path, newline="", errors="replace") as f:
        for r in csv.DictReader(f):
            low = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}

            def pick(*names):
                for n in names:
                    for k, v in low.items():
                        if n in k and v:
                            return v
                return ""
            key = os.path.basename(pick("file", "clip", "name"))
            if key:
                m[key] = (pick("motion", "shot", "action", "description"),
                          pick("actor", "performer"))
    return m


def guess_actor(name):
    m = re.search(r"actor[_ ]?(\d+)", name, re.I)
    return "Actor_%02d" % int(m.group(1)) if m else ""


def main():
    ap = argparse.ArgumentParser(description="Client-format BVH QC sheet")
    ap.add_argument("inputs", nargs="+", help="BVH files, or folders to scan")
    ap.add_argument("-o", "--out", default="qc_sheet.csv")
    ap.add_argument("--xlsx", help="also write an .xlsx with the group header row")
    ap.add_argument("--motion-map", help="CSV mapping file -> motion, actor")
    ap.add_argument("--extended", action="store_true",
                    help="append wrap-chatter and dead-air columns beyond the client format")
    for k, v in D.items():
        if k == "jitter_mode":
            ap.add_argument("--jitter-mode", choices=["wrapped", "raw"], default=v,
                            help="wrapped (default) ignores +/-180 seam crossings; "
                                 "raw scores them as jitter")
        else:
            ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in D}
    cols = COLS + (EXTRA_COLS if args.extended else [])
    groups = GROUPS + (EXTRA_GROUPS if args.extended else [])

    files = []
    for p in args.inputs:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "**", "*.bvh"), recursive=True))
        else:
            files.append(p)
    if not files:
        sys.exit("no BVH files found")

    mmap = load_motion_map(args.motion_map) if args.motion_map else {}
    rows = []
    for f in files:
        display_name = os.path.abspath(f)
        base = os.path.basename(display_name)
        motion, actor = mmap.get(base, ("", guess_actor(base)))
        try:
            rows.append(evaluate(f, cfg, motion, actor or guess_actor(base)))
        except Exception as e:
            print("  !! %s — %s" % (display_name, e), file=sys.stderr)
        print("  %s %s" % (display_name, rows[-1]["Overall Passed"] if rows else "ERROR"))

    group_row = []
    for name, span in groups:
        group_row += [name] + [""] * (span - 1)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(group_row)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])

    if args.xlsx:
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
            wb = Workbook()
            ws = wb.active
            ws.title = "QC"
            ws.append(group_row)
            ws.append(cols)
            for r in rows:
                ws.append([r[c] for c in cols])
            col = 1
            for name, span in groups:
                if span > 1:
                    ws.merge_cells(start_row=1, start_column=col, end_row=1,
                                   end_column=col + span - 1)
                c = ws.cell(row=1, column=col)
                c.font = Font(bold=True)
                c.alignment = Alignment(horizontal="center")
                c.fill = PatternFill("solid", fgColor="E8EDF4")
                col += span
            for c in ws[2]:
                c.font = Font(bold=True)
                c.alignment = Alignment(wrap_text=True, vertical="bottom")
            red = PatternFill("solid", fgColor="FFC7CE")
            green = PatternFill("solid", fgColor="C6EFCE")
            for row in ws.iter_rows(min_row=3):
                for c in row:
                    if c.value == "FAIL":
                        c.fill = red
                    elif c.value == "PASS":
                        c.fill = green
            ws.freeze_panes = "E3"
            for i, name in enumerate(cols, start=1):
                ws.column_dimensions[ws.cell(row=2, column=i).column_letter].width = \
                    min(34, max(10, len(name) * 0.85))
            wb.save(args.xlsx)
        except ImportError:
            print("openpyxl not installed — skipped xlsx", file=sys.stderr)

    n_fail = sum(1 for r in rows if r["Overall Passed"] == "FAIL")
    print("\n%d clips — %d PASS, %d FAIL" % (len(rows), len(rows) - n_fail, n_fail))
    blocks = [("Frame Jump", "FJ Passed"), ("Static Episode", "SE Passed"),
              ("Jitter", "Jitter Passed"), ("Occlusion", "Occlusion Passed"),
              ("Ground Penetration", "GP Passed"), ("Symmetry", "Symmetry Passed")]
    if args.extended:
        blocks += [("Wrap chatter*", "Wrap Passed"), ("Dead air*", "Dead Air Passed")]
    for block, col in blocks:
        f = sum(1 for r in rows if r[col] == "FAIL")
        if f:
            print("  %-20s %d clip(s) FAIL" % (block, f))
    print("\nsheet: %s" % args.out)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
