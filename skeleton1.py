#!/usr/bin/env python3
"""
skeleton_qc.py - QC for the "short shin" / misplaced lower-leg marker problem
in TELUS mocap deliveries (FieldAI programme).

WHAT IT CHECKS
  bvh  Delivered BVH files (the skeleton Motive built, plus the motion):
         - shin vs thigh bone length         (normal ~0.9-1.1, bad Batch E 0.44-0.85)
         - knee joint height in the skeleton (normal ~26-28 % of skeleton height)
         - floating feet: lowest ankle height during the clip (WARN only)
                                            (normal ~8-10 cm on a flat floor, bad Batch E 15-21 cm)
         - optional: skeleton height vs the actor's real height
  tak  Raw Motive takes (.tak), before export. Reads the actual marker positions:
         - knee-to-ankle marker distance vs the expected shin (~24.6 % of height)
         - ankle marker height above the foot markers (ankle bone sits ~2-4 cm above them)
         - knee marker height
         - skeleton shin vs thigh as defined in Motive
         - marker gaps

USAGE
  python skeleton_qc.py bvh  <folder-or-files...> [--heights heights.csv] [--out report.csv]
  python skeleton_qc.py tak  <folder-or-files...> [--heights heights.csv] [--out report.csv]

  --heights  optional CSV with columns: actor,height_cm   (e.g. "1,177" or "Actor_01,177")
             For BVH, an actor height in the JSON sidecar (actor.height) is used if present.
             For TAK, height is estimated from the head-top and foot markers if not given.
  --stride   BVH only: analyse every Nth frame for the floating-feet check (default 4)
  --no-motion  BVH only: skip the floating-feet check (much faster)

  Exit code: 0 = all PASS/WARN, 1 = at least one FAIL, 2 = nothing analysed.

REQUIREMENTS
  Python 3.8+. The tak mode also needs:  pip install olefile

NOTES
  * Thresholds come from comparing Batch E / Batch D (affected) with the earlier AAS drops
    (clean) and typical body proportions. Tune them in THRESHOLDS below if needed.
  * PASS/WARN/FAIL: FAIL = the skeleton itself is wrong (shin far too short / knee too low).
    WARN = borderline values worth a look (the earlier clean AAS drops have a few WARNs too).
  * The floating-feet check is WARN-only: clips on stairs, ramps or boxes keep the feet off
    the floor legitimately. Judge those by the value in the report.
  * The .tak format is not publicly documented. The reader here was worked out from Motive
    3.x takes recorded in the TELUS studio (Baseline 41 marker set). It verifies its own
    marker mapping (head-top must be the highest marker, feet the lowest) and reports
    "UNREADABLE" rather than guessing if that check fails.
"""

import argparse, csv, glob, json, math, os, re, statistics, struct, sys

THRESHOLDS = {
    # BVH (skeleton as delivered)
    "shin_thigh_fail": 0.75, "shin_thigh_warn": 0.85,
    "knee_pct_skel_fail": 22.5, "knee_pct_skel_warn": 24.5,
    "ankle_low_warn_cm": 13.0,         # normal 8-10 cm on a flat floor; WARN only (see notes)
    "skel_vs_actor_warn": 0.95,
    "knee_pct_actor_fail": 24.0,
    # TAK (raw markers)
    "knee_ankle_ratio_fail": 0.80, "knee_ankle_ratio_warn": 0.90,   # measured / (0.246 * height)
    "ankle_above_foot_fail_cm": 8.0, "ankle_above_foot_warn_cm": 6.0,
    "knee_above_foot_pct_fail": 23.0, "knee_above_foot_pct_warn": 24.5,
    "gap_pct_warn": 5.0,
}
SHIN_FRACTION = 0.246          # typical knee-to-ankle length / stature
RANK = {"PASS": 0, "WARN": 1, "FAIL": 2, "UNREADABLE": 3}

# ----------------------------------------------------------------------------- helpers
def actor_key(s):
    """'actor1', 'Actor_01', 'Actor 1', 'Actor01' -> '1'"""
    if s is None: return None
    m = re.search(r'(\d+)', str(s))
    return str(int(m.group(1))) if m else str(s).strip().lower()

def load_heights(path):
    if not path: return {}
    out = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            k = actor_key(row.get('actor')); h = row.get('height_cm') or row.get('height')
            if k and h:
                out[k] = float(re.sub(r'[^0-9.]', '', h))
    return out

def gather(paths, ext):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, '**', '*' + ext), recursive=True)
        elif p.lower().endswith(ext):
            files.append(p)
    return sorted(set(files))

def status_of(flags):
    worst = "PASS"
    for level, _ in flags:
        if RANK[level] > RANK[worst]: worst = level
    return worst

def pctile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(len(v) * q)))] if v else float('nan')

# ----------------------------------------------------------------------------- BVH
ALIASES = {
    "knee":  ["LeftLeg", "LShin", "LeftShin", "LeftKnee", "L_Knee", "LKnee"],
    "ankle": ["LeftFoot", "LFoot", "LeftAnkle", "L_Ankle", "LAnkle"],
    "rknee": ["RightLeg", "RShin", "RightShin", "RightKnee", "R_Knee", "RKnee"],
    "rankle": ["RightFoot", "RFoot", "RightAnkle", "R_Ankle", "RAnkle"],
}

def parse_bvh(path):
    with open(path, encoding='latin1') as f:
        text = f.read()
    head, _, motion = text.partition('MOTION')
    parent, offset, chans, idx = {}, {}, {}, {}
    stack, pend, c = [], None, 0
    for line in head.split('\n'):
        t = line.split()
        if not t: continue
        if t[0] in ('ROOT', 'JOINT'): pend = t[1]
        elif t[0] == 'End': pend = stack[-1] + '_End'
        elif t[0] == '{':
            parent[pend] = stack[-1] if stack else None; stack.append(pend)
        elif t[0] == '}': stack.pop()
        elif t[0] == 'OFFSET': offset[stack[-1]] = [float(x) for x in t[1:4]]
        elif t[0] == 'CHANNELS':
            chans[stack[-1]] = t[2:]; idx[stack[-1]] = c; c += int(t[1])
    lines = motion.strip().split('\n')
    frames = []
    for ln in lines[2:]:
        if ln.strip(): frames.append(ln)
    return parent, offset, chans, idx, frames

def find(joints, key):
    for n in ALIASES[key]:
        if n in joints: return n
    return None

def rot(order, vals):
    m = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for ch, v in zip(order, vals):
        a = math.radians(v); c, s = math.cos(a), math.sin(a)
        r = {'X': [[1, 0, 0], [0, c, -s], [0, s, c]],
             'Y': [[c, 0, s], [0, 1, 0], [-s, 0, c]],
             'Z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ch[0].upper()]
        m = [[sum(m[i][k] * r[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return m

def chain(parent, j):
    out = []
    while j: out.append(j); j = parent[j]
    return out[::-1]

def bvh_qc(path, heights, stride=4, motion=True, up=1):
    parent, off, chans, idx, frames = parse_bvh(path)
    joints = set(parent)
    kL, aL, kR, aR = (find(joints, k) for k in ("knee", "ankle", "rknee", "rankle"))
    if not (kL and aL):
        return dict(file=path, status="UNREADABLE", issues="leg joints not found")
    L = lambda j: math.sqrt(sum(x * x for x in off[j]))
    thigh = statistics.mean([L(kL)] + ([L(kR)] if kR else []))
    shin = statistics.mean([L(aL)] + ([L(aR)] if aR else []))
    rest = {}
    for j in parent:
        p = [0.0, 0.0, 0.0]; x = j
        while x: p = [p[i] + off[x][i] for i in range(3)]; x = parent[x]
        rest[j] = p
    ys = [p[up] for p in rest.values()]; lo = min(ys); H = max(ys) - lo
    unit = 100.0 if H < 5 else 1.0          # metres -> cm
    H *= unit; thigh *= unit; shin *= unit
    knee_h = (rest[kL][up] - lo) * unit

    # actor + height (JSON sidecar, else folder name, else heights.csv)
    actor, real = None, None
    sidecar = os.path.splitext(path)[0] + '.json'
    if os.path.exists(sidecar):
        try:
            a = json.load(open(sidecar)).get('actor', {})
            actor = actor_key(a.get('name'))
            if a.get('height'): real = float(re.sub(r'[^0-9.]', '', str(a['height'])))
        except Exception:
            pass
    if actor is None:
        m = re.search(r'actor[ _]?(\d+)', path, re.I)
        actor = str(int(m.group(1))) if m else None
    if real is None and actor in heights: real = heights[actor]

    ankle_low = float('nan')
    if motion and frames:
        lows = []
        for side_ankle in [aL, aR]:
            if not side_ankle: continue
            ch = chain(parent, side_ankle)
            for ln in frames[::max(1, stride)]:
                v = [float(x) for x in ln.split()]
                P, M = None, None
                for j in ch:
                    c = chans.get(j, []); k = idx.get(j, 0)
                    rc = [x for x in c if 'rotation' in x.lower()]
                    rv = [v[k + c.index(x)] for x in rc]
                    R = rot(rc, rv)
                    if P is None:
                        if all(a in c for a in ('Xposition', 'Yposition', 'Zposition')):
                            P = [v[k + c.index(a)] for a in ('Xposition', 'Yposition', 'Zposition')]
                        else:
                            P = list(off[j])
                        M = R
                    else:
                        o = off[j]
                        P = [P[i] + sum(M[i][q] * o[q] for q in range(3)) for i in range(3)]
                        M = [[sum(M[i][q] * R[q][jj] for q in range(3)) for jj in range(3)] for i in range(3)]
                lows.append(P[up] * unit)
        ankle_low = pctile(lows, 0.05)

    T = THRESHOLDS; flags = []
    r = shin / thigh
    if r < T["shin_thigh_fail"]: flags.append(("FAIL", f"shin/thigh {r:.2f}"))
    elif r < T["shin_thigh_warn"]: flags.append(("WARN", f"shin/thigh {r:.2f}"))
    kp = 100 * knee_h / H
    if kp < T["knee_pct_skel_fail"]: flags.append(("FAIL", f"knee at {kp:.1f}% of skeleton height"))
    elif kp < T["knee_pct_skel_warn"]: flags.append(("WARN", f"knee at {kp:.1f}% of skeleton height"))
    if ankle_low == ankle_low and ankle_low > T["ankle_low_warn_cm"]:
        # never a FAIL on its own: stairs / ramp / box clips legitimately keep the feet off the floor
        flags.append(("WARN", f"feet never reach the floor: lowest ankle {ankle_low:.1f} cm (ignore if the clip is on stairs, a ramp or boxes)"))
    kpa = sva = float('nan')
    if real:
        sva = H / real; kpa = 100 * knee_h / real
        if sva < T["skel_vs_actor_warn"]: flags.append(("WARN", f"skeleton {H:.0f} cm vs actor {real:.0f} cm"))
        if kpa < T["knee_pct_actor_fail"]: flags.append(("FAIL", f"knee at {kpa:.1f}% of actor height"))
    return dict(file=path, actor=actor or "", status=status_of(flags), issues="; ".join(m for _, m in flags),
                thigh_cm=round(thigh, 1), shin_cm=round(shin, 1), shin_thigh=round(r, 2),
                skeleton_height_cm=round(H, 1), actor_height_cm=real or "",
                knee_pct_skeleton=round(kp, 1), knee_pct_actor=round(kpa, 1) if kpa == kpa else "",
                lowest_ankle_cm=round(ankle_low, 1) if ankle_low == ankle_low else "")

# ----------------------------------------------------------------------------- TAK
NODE_NAME = re.compile(rb'N\x00o\x00d\x00e\x00N\x00a\x00m\x00e\x00"\x00,\x00[\s\x00]*?"\x00v\x00a\x00l\x00u\x00e\x00"\x00:\x00 \x00"\x00((?:[^"\x00]\x00)+)"\x00', re.S)
CHANNEL_TYPE = re.compile(rb'(?:F\x00l\x00o\x00a\x00t|V\x00e\x00c\x00t\x00o\x00r\x003\x00f|Q\x00u\x00a\x00t\x00e\x00r\x00n\x00i\x00o\x00n)\x00C\x00h\x00a\x00n\x00n\x00e\x00l\x00')

def tak_nodes(n):
    """JSON property blocks in Nodes.dat -> list of (type, props) in file order."""
    out, typ = [], None
    for m in re.finditer(rb'(?:[\x09\x0a\x0d\x20-\x7e]\x00){2,}', n):
        s = m.group().decode('utf-16-le').strip()
        if re.fullmatch(r'[A-Za-z]+', s): typ = s; continue
        if s.startswith('{') and typ:
            try:
                j = json.loads(s); out.append((typ, {p['name']: p['value'] for p in j.get('properties', [])}))
            except Exception:
                pass
            typ = None
    return out

def tak_guid_names(n):
    """Each node's 16-byte ID is written after the marker bytes 4b 7d 05 at the END of its block."""
    import bisect
    names = [(m.start(), m.group(1).decode('utf-16-le')) for m in NODE_NAME.finditer(n)]
    starts = [p for p, _ in names]; out = {}
    for m in re.finditer(rb'\x4b\x7d\x05', n):
        i = bisect.bisect_left(starts, m.start()) - 1
        if i >= 0: out[n[m.end():m.end() + 16]] = names[i][1]
    return out

def tak_tracks(d):
    starts = [m.start() for m in CHANNEL_TYPE.finditer(d)]
    for k, s in enumerate(starts):
        L = struct.unpack('<H', d[s - 2:s])[0]; typ = d[s:s + 2 * L].decode('utf-16-le'); p = s + 2 * L
        nl = struct.unpack('<H', d[p + 1:p + 3])[0]; q = p + 3 + 2 * nl
        end = (starts[k + 1] - 2) if k + 1 < len(starts) else len(d)
        guid, pl = d[q:q + 16], d[q + 16:end]
        if typ != 'Vector3fChannel' or len(pl) < 16: continue
        cnt = struct.unpack('<I', pl[12:16])[0]
        if cnt == 0 or len(pl) < 16 + 16 * cnt: continue
        rows = {}
        for i in range(cnt):
            fr, x, y, z = struct.unpack('<I3f', pl[16 + 16 * i:32 + 16 * i])
            rows[fr] = (x, y, z)                  # frames where the marker was not seen are absent
        yield guid, rows

def tak_qc(path, heights):
    try:
        import olefile
    except ImportError:
        sys.exit("tak mode needs olefile:  pip install olefile")
    res = []
    try:
        o = olefile.OleFileIO(path)
        n = o.openstream('Nodes.dat').read(); d = o.openstream('Channels.dat').read()
    except Exception as e:
        return [dict(file=path, status="UNREADABLE", issues=f"cannot open take: {e}")]
    nodes = tak_nodes(n)
    # skeleton definitions (bones listed per skeleton; LThigh's parent is the skeleton name)
    skels, cur = [], None
    for typ, p in nodes:
        if typ != 'Bone': continue
        if p.get('NodeName') == 'LThigh':
            cur = {'name': p.get('ParentInfo')}; skels.append(cur)
        if cur is not None and p.get('NodeName') in ('LShin', 'LFoot'):
            cur[p['NodeName']] = abs(float(p['TranslationOffset'].split(',')[1]))
    G = tak_guid_names(n)
    markers, bones = [], []
    for guid, rows in tak_tracks(d):
        vals = list(rows.values())
        spread = max(max(r[i] for r in vals) - min(r[i] for r in vals) for i in range(3))
        (markers if spread > 0.02 else bones).append((G.get(guid, '?'), rows))
    nTotal = max((max(r) + 1 for _, r in markers + bones if r), default=0)
    # active skeletons: their thigh length appears as a constant local bone offset
    const = [abs(next(iter(rows.values()))[1]) for _, rows in bones]
    active = [s for s in skels if 'LShin' in s and any(abs(c - s['LShin']) < 1e-3 for c in const)] or skels[:1]
    # split marker tracks into one set per actor (names repeat when several actors are tracked)
    sets = [{}]
    for name, rows in markers:
        if name in sets[-1]: sets.append({})      # a repeated name starts the next actor's set
        sets[-1][name] = rows
    for si, M in enumerate(sets):
        need = ['HeadTop', 'LKneeOut', 'RKneeOut', 'LAnkleOut', 'RAnkleOut', 'LHeel', 'RHeel', 'LToeOut', 'RToeOut']
        if not all(k in M for k in need):
            continue          # not a skeleton marker set (e.g. a prop)
        sk = active[si] if si < len(active) else (active[-1] if active else {'name': '?'})
        nF = nTotal
        has = lambda k, i: i in M[k] and all(x == x for x in M[k][i])
        foot = lambda i: [M[k][i][1] for k in ('LHeel', 'RHeel', 'LToeOut', 'RToeOut') if has(k, i)]
        stat = [M['HeadTop'][i][1] - min(foot(i)) for i in range(nF) if has('HeadTop', i) and foot(i)]
        top = pctile(stat, 0.95)
        upright = [i for i in range(nF) if has('HeadTop', i) and foot(i) and M['HeadTop'][i][1] - min(foot(i)) > 0.97 * top]
        # self-check of the reverse-engineered marker mapping (on a frame where every marker is seen)
        full = [i for i in upright if all(has(k, i) for k in need)]
        i0 = full[len(full) // 2] if full else (upright[0] if upright else 0)
        ys = {k: M[k][i0][1] for k in M if has(k, i0) and not k.startswith(('Marker', 'Unlabeled', 'Actor'))}
        if not ys or max(ys, key=ys.get) != 'HeadTop' or min(ys, key=ys.get) not in ('LToeOut', 'RToeOut', 'LToeIn', 'RToeIn', 'LHeel', 'RHeel', 'LToeTip', 'RToeTip'):
            res.append(dict(file=path, actor=sk['name'], status="UNREADABLE", issues="marker mapping self-check failed"))
            continue
        med = lambda v: statistics.median(v) if v else float('nan')
        key = actor_key(sk['name'])
        real = heights.get(key)
        est = 100 * top + 1.5            # head-top marker to lowest foot marker, + ~1.5 cm
        Hh = real or est
        flags, T, row = [], THRESHOLDS, {}
        for side in 'LR':
            K, A, He, To = M[side + 'KneeOut'], M[side + 'AnkleOut'], M[side + 'Heel'], M[side + 'ToeOut']
            ka = 100 * med([math.dist(K[i], A[i]) for i in K if i in A])
            fy = lambda i: (He[i][1] + To[i][1]) / 2
            aa = 100 * med([A[i][1] - fy(i) for i in upright if i in A and i in He and i in To])
            kf = 100 * med([K[i][1] - fy(i) for i in upright if i in K and i in He and i in To])
            ratio = ka / (SHIN_FRACTION * Hh)
            kpct = 100 * kf / Hh
            row.update({f'knee_ankle_{side}_cm': round(ka, 1), f'knee_ankle_vs_expected_{side}': round(ratio, 2),
                        f'ankle_above_foot_{side}_cm': round(aa, 1), f'knee_above_foot_{side}_pct': round(kpct, 1)})
            if ratio < T['knee_ankle_ratio_fail']: flags.append(("FAIL", f"{side} knee-ankle markers {ka:.0f} cm apart (expected ~{SHIN_FRACTION*Hh:.0f})"))
            elif ratio < T['knee_ankle_ratio_warn']: flags.append(("WARN", f"{side} knee-ankle markers {ka:.0f} cm apart (expected ~{SHIN_FRACTION*Hh:.0f})"))
            if aa > T['ankle_above_foot_fail_cm']: flags.append(("FAIL", f"{side} ankle marker {aa:.0f} cm above foot markers - placed too high"))
            elif aa > T['ankle_above_foot_warn_cm']: flags.append(("WARN", f"{side} ankle marker {aa:.0f} cm above foot markers"))
            if kpct < T['knee_above_foot_pct_fail']: flags.append(("FAIL", f"{side} knee marker low ({kpct:.1f}% of height above foot)"))
            elif kpct < T['knee_above_foot_pct_warn']: flags.append(("WARN", f"{side} knee marker low ({kpct:.1f}% of height above foot)"))
        st_ratio = sk.get('LFoot', float('nan')) / sk.get('LShin', float('nan')) if sk.get('LShin') else float('nan')
        if st_ratio == st_ratio:
            if st_ratio < T['shin_thigh_fail']: flags.append(("FAIL", f"Motive skeleton shin/thigh {st_ratio:.2f}"))
            elif st_ratio < T['shin_thigh_warn']: flags.append(("WARN", f"Motive skeleton shin/thigh {st_ratio:.2f}"))
        gapd = {k: 100 * (1 - len(M[k]) / nF) for k in M if not k.startswith(('Marker', 'Unlabeled', 'Actor'))}
        worst = max(gapd, key=gapd.get); gaps = gapd[worst]
        if gaps > T['gap_pct_warn']: flags.append(("WARN", f"marker gaps: {worst} missing in {gaps:.0f}% of frames"))
        res.append(dict(file=path, actor=sk['name'], status=status_of(flags), issues="; ".join(m for _, m in flags),
                        height_used_cm=round(Hh, 1), height_source="heights.csv" if real else "estimated from markers",
                        skel_thigh_cm=round(100 * sk.get('LShin', float('nan')), 1), skel_shin_cm=round(100 * sk.get('LFoot', float('nan')), 1),
                        skel_shin_thigh=round(st_ratio, 2), frames=nF, upright_frames=len(upright), worst_gap_marker=worst, worst_gap_pct=round(gaps, 1), **row))
    if not res:
        res.append(dict(file=path, status="UNREADABLE", issues="no skeleton marker set found"))
    return res

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['bvh', 'tak'])
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--heights'); ap.add_argument('--out')
    ap.add_argument('--stride', type=int, default=4); ap.add_argument('--no-motion', action='store_true')
    a = ap.parse_args()
    heights = load_heights(a.heights)
    files = gather(a.paths, '.' + a.mode)
    if not files: print("no files found"); sys.exit(2)
    rows = []
    for i, f in enumerate(files, 1):
        try:
            got = bvh_qc(f, heights, a.stride, not a.no_motion) if a.mode == 'bvh' else tak_qc(f, heights)
        except Exception as e:
            got = dict(file=f, status="UNREADABLE", issues=f"error: {e}")
        for r in (got if isinstance(got, list) else [got]):
            rows.append(r)
            print(f"[{i}/{len(files)}] {r['status']:10} {os.path.basename(f)} {('(' + r.get('actor', '') + ')') if r.get('actor') else ''} {r.get('issues', '')}")
    out = a.out or f"skeleton_qc_{a.mode}_report.csv"
    cols = []
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    counts = {s: sum(1 for r in rows if r['status'] == s) for s in RANK}
    print("\nSUMMARY:", ", ".join(f"{k} {v}" for k, v in counts.items() if v), f"| report: {out}")
    by_actor = {}
    for r in rows:
        k = r.get('actor') or '?'; by_actor.setdefault(k, []).append(r['status'])
    for k in sorted(by_actor, key=lambda x: (len(x), x)):
        v = by_actor[k]
        print(f"  actor {k:10} " + ", ".join(f"{s} {v.count(s)}" for s in RANK if v.count(s)))
    sys.exit(1 if counts['FAIL'] else 0)

if __name__ == '__main__':
    main()
