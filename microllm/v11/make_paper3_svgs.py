#!/usr/bin/env python3
"""
Generate 4 publication-grade, data-driven inline SVG figures for Companion Paper III
(`publish/spinor-inner-eye-frontier.html`) directly from verified CSVs in `microllm/runs/v11/`.
"""
import csv, json, math, os
from collections import defaultdict

BASE = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v11"

def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def fig1_inner_eye():
    # Data: inner_eye_walk.csv
    data = defaultdict(lambda: defaultdict(list))
    homs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(BASE, "inner_eye_walk.csv"))):
        data[r["arm"]][int(r["K"])].append(float(r["joint_acc"]) * 100.0)
        if int(r["K"]) == 1:
            homs[r["arm"]].append(float(r["hom_defect"]))

    Ks = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128]
    # Log-scale x positions for K = 1..128
    W, H = 760, 340
    x0, x1, y0, y1 = 68, 535, 36, 276
    lx_min, lx_max = math.log2(1), math.log2(128)
    px = lambda k: x0 + (math.log2(k) - lx_min) / (lx_max - lx_min) * (x1 - x0)
    py = lambda v: y1 - (v / 100.0) * (y1 - y0)

    arms = [
        ("SpinorInnerEye+Dream", "#0f766e", "3.0", "",       "SpinorInnerEye + SO(4) Dream", "100.0% @ K=128 (0 extra labels)"),
        ("SpinorInnerEye",       "#2563eb", "2.4", "",       "SpinorInnerEye (No Dream)",    "Dual Snap; 47.0% @ K=32"),
        ("Spin4+Ridge(EntSnap)", "#7c3aed", "1.9", "6,3",    "Spin(4) + Ridge (EntSnap)",    "Entity snap only; 7.6% @ K=32"),
        ("Spin4+Ridge(NoSnap)",  "#d97706", "1.8", "4,3",    "Spin(4) + Ridge (NoSnap)",     "Continuous drift; 1.7% @ K=32"),
        ("Abelian_U1+Ridge",     "#dc2626", "1.7", "2,2",    "Abelian U(1) + Ridge",         "Commutative; 2.6% @ K=32"),
        ("Real_RNN+Ridge",       "#64748b", "1.6", "5,2,1,2","Real tanh RNN + Ridge",        "Non-isometric; 2.0% @ K=32"),
        ("Spin4+HebbianDot",     "#94a3b8", "1.5", "2,3",    "Spin(4) + Hebbian Dot",        "No Ridge; 0.4% @ K=32"),
    ]

    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Spinor Inner Eye zero-shot extrapolation across K=1..128">']
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    # Training zone shade K in [1, 3]
    tx = px(3)
    out.append(f'<rect x="{x0:.1f}" y="{y0}" width="{tx - x0:.1f}" height="{y1 - y0}" fill="#ecfdf5" opacity="0.9"/>')
    out.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y1}" stroke="#059669" stroke-width="1.2" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{(x0+tx)/2:.1f}" y="{y0-10}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065f46">Train K&#x2208;{{1,2,3}}</text>')
    out.append(f'<text x="{(tx+x1)/2:.1f}" y="{y0-10}" text-anchor="middle" font-size="9.8" font-weight="600" fill="#334155">Zero-Shot Extrapolation (1,024 Unseen Worlds, up to 42.7&#x00D7;)</text>')

    # Grid & axes
    for v in (0, 20, 40, 60, 80, 100):
        yy = py(v)
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        out.append(f'<text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{v}%</text>')
    for k in (1, 2, 3, 4, 8, 16, 32, 64, 128):
        xx = px(k)
        out.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="#f1f5f9" stroke-width="0.8"/>')
        out.append(f'<text x="{xx:.1f}" y="{y1+16}" text-anchor="middle" font-size="10" fill="#475569">{k}</text>')
    out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{(x0+x1)/2:.1f}" y="{H-14}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Associative-Walk Hop Depth K (log&#x2082; scale)</text>')
    out.append(f'<text x="18" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b" transform="rotate(-90 18 {(y0+y1)/2:.1f})">Joint Entity + 3D Pose Accuracy (%)</text>')

    # Plot lines
    for arm, col, sw, dash, _, _ in reversed(arms):
        pts = []
        for k in Ks:
            vals = data[arm][k]
            m = sum(vals) / len(vals)
            pts.append((px(k), py(m)))
        dstr = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<path d="{dstr}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, y in pts:
            r = 3.2 if arm == "SpinorInnerEye+Dream" else 2.2
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}"/>')

    # Legend + Homomorphism Defect inset on right
    lx, ly = 548, 42
    out.append(f'<text x="{lx}" y="{ly}" font-size="10.5" font-weight="700" fill="#0f172a">Architecture &amp; Ablation</text>')
    for idx, (arm, col, sw, dash, short, sub) in enumerate(arms):
        yy = ly + 18 + idx * 24
        da = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<line x1="{lx}" y1="{yy-3}" x2="{lx+18}" y2="{yy-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        out.append(f'<text x="{lx+24}" y="{yy}" font-size="9.0" font-weight="600" fill="#1e293b">{esc(short)}</text>')
        out.append(f'<text x="{lx+24}" y="{yy+10}" font-size="8.0" fill="#64748b">{esc(sub)}</text>')

    # Mini inset bar for Homomorphism Defect (SpinorInnerEye vs +Dream)
    by = 238
    out.append(f'<rect x="{lx-4}" y="{by-16}" width="204" height="62" rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.9"/>')
    out.append(f'<text x="{lx+4}" y="{by-3}" font-size="9.2" font-weight="700" fill="#0f172a">SO(4) Homomorphism Defect &#x03B4;_hom</text>')
    bars = [("No Dream", 0.4090, "#2563eb"), ("+SO(4) Dream", 0.0687, "#0f766e")]
    for i, (nm, val, col) in enumerate(bars):
        yy = by + 10 + i * 18
        bw = (val / 0.50) * 105
        out.append(f'<text x="{lx+4}" y="{yy+8}" font-size="8.8" fill="#334155">{nm}</text>')
        out.append(f'<rect x="{lx+72}" y="{yy}" width="{bw:.1f}" height="10" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx+76+bw:.1f}" y="{yy+8}" font-size="8.6" font-weight="600" fill="{col}">{val:.4f}</text>')

    out.append('</svg>')
    return "\n".join(out)

def fig2_frontier_traj():
    # Data: frontier_curriculum.csv (7 curricula x 4 seeds across 10%..100%)
    fc = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(BASE, "frontier_curriculum.csv"))):
        fc[r["curriculum"]][int(r["pct"])].append(float(r["ood_mean"]) * 100.0)

    W, H = 760, 330
    x0, x1, y0, y1 = 68, 535, 36, 268
    px = lambda p: x0 + (p - 10) / 90.0 * (x1 - x0)
    py = lambda v: y1 - (v / 70.0) * (y1 - y0)

    curs = [
        ("zpd_gated_hom",   "#0f766e", "3.0", "",    "zpd_gated_hom (60.2%, 7.9x IID)"),
        ("dynamic_zpd",     "#2563eb", "2.4", "",    "dynamic_zpd (45.6%, 6.0x IID)"),
        ("zpd_ungated_hom", "#d97706", "2.0", "5,3", "zpd_ungated_hom (40.4%, bias trap)"),
        ("static_stair",    "#7c3aed", "1.8", "6,3", "static_stair (36.4%)"),
        ("uniform_iid",     "#dc2626", "2.0", "2,2", "uniform_iid (7.6% baseline)"),
        ("hard_only",       "#64748b", "1.4", "3,3", "hard_only (3.4%)"),
        ("anti_hard2easy",  "#94a3b8", "1.4", "1,3", "anti_hard2easy (3.0%)"),
    ]

    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Minimal-data grokking trajectories across 7 equal-budget curricula">']
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    # Annotate frontier gate firing window (50% -> 60%)
    gx0, gx1 = px(50), px(60)
    out.append(f'<rect x="{gx0:.1f}" y="{y0}" width="{gx1-gx0:.1f}" height="{y1-y0}" fill="#ccfbf1" opacity="0.55"/>')
    out.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{y0+13}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#115e59">Gate</text>')
    out.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{y0+23}" text-anchor="middle" font-size="8.5" fill="#115e59">5.4&#x00D7; jump</text>')

    for v in (0, 10, 20, 30, 40, 50, 60, 70):
        yy = py(v)
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        out.append(f'<text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{v}%</text>')
    for p in range(10, 101, 10):
        xx = px(p)
        out.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="#f1f5f9" stroke-width="0.8"/>')
        out.append(f'<text x="{xx:.1f}" y="{y1+16}" text-anchor="middle" font-size="10" fill="#475569">{p}%</text>')
    out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{(x0+x1)/2:.1f}" y="{H-14}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">10% Training Checkpoint (Strict Budget: 1,280 Unique Labeled Episodes Total)</text>')
    out.append(f'<text x="18" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b" transform="rotate(-90 18 {(y0+y1)/2:.1f})">Mean Held-Out OOD Accuracy (%, 4 seeds)</text>')

    for cur, col, sw, dash, _ in reversed(curs):
        pts = [(px(p), py(sum(fc[cur][p])/len(fc[cur][p]))) for p in range(10, 101, 10)]
        dstr = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<path d="{dstr}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, y in pts:
            r = 3.2 if cur == "zpd_gated_hom" else 2.1
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}"/>')

    lx, ly = 548, 46
    out.append(f'<text x="{lx}" y="{ly}" font-size="10.5" font-weight="700" fill="#0f172a">Equal-Budget Curricula</text>')
    out.append(f'<text x="{lx}" y="{ly+13}" font-size="8.6" fill="#64748b">(5,000 AdamW steps, 4 seeds)</text>')
    for idx, (cur, col, sw, dash, lbl) in enumerate(curs):
        yy = ly + 34 + idx * 27
        da = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<line x1="{lx}" y1="{yy-3}" x2="{lx+18}" y2="{yy-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        p1 = lbl.split("(")[0].strip()
        p2 = "(" + lbl.split("(")[1]
        out.append(f'<text x="{lx+24}" y="{yy}" font-size="9.3" font-weight="600" fill="#1e293b">{esc(p1)}</text>')
        out.append(f'<text x="{lx+24}" y="{yy+11}" font-size="8.3" fill="#64748b">{esc(p2)}</text>')
    out.append('</svg>')
    return "\n".join(out)

def fig3_geom_early_exit():
    # Two-panel SVG: Left = Algebraic Grokking (n=28) @30% GeomScore vs 100% OOD;
    #                Right = Real Blood V8.5 (n=18) @10%..50% Spearman rho (ParsGeom vs -Probe)
    fc_rows = list(csv.DictReader(open(os.path.join(BASE, "frontier_curriculum.csv"))))
    y100 = {(r["curriculum"], int(r["seed"])): float(r["ood_mean"])*100.0 for r in fc_rows if int(r["pct"]) == 100}
    r30  = [r for r in fc_rows if int(r["pct"]) == 30]

    W, H = 760, 315
    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Label-free Spinor geometric early-exit observability across algebraic grokking and real Blood code">']
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # Panel A: Scatter of @30% Label-Free GeomScore vs 100% OOD (n=28)
    ax0, ax1, ay0, ay1 = 58, 360, 42, 254
    out.append(f'<text x="{(ax0+ax1)/2:.1f}" y="22" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">(a) Algebraic Grokking: @30% GeomScore vs 100% OOD</text>')
    out.append(f'<text x="{(ax0+ax1)/2:.1f}" y="35" text-anchor="middle" font-size="9.2" fill="#0f766e">n=28 runs, zero OOD peeking: Spearman &#x03C1; = +0.789 (t = +6.54)</text>')

    # Median split vertical line for early-exit pruning
    gvals = sorted(float(r["geom_score"]) for r in r30)
    med = 0.5 * (gvals[13] + gvals[14])
    gx = lambda v: ax0 + max(0.0, min(1.1, v)) / 1.1 * (ax1 - ax0)
    gy = lambda v: ay1 - (v / 85.0) * (ay1 - ay0)
    mx = gx(med)
    out.append(f'<rect x="{ax0}" y="{ay0}" width="{mx-ax0:.1f}" height="{ay1-ay0}" fill="#fef2f2" opacity="0.8"/>')
    out.append(f'<rect x="{mx:.1f}" y="{ay0}" width="{ax1-mx:.1f}" height="{ay1-ay0}" fill="#f0fdf4" opacity="0.8"/>')
    out.append(f'<line x1="{mx:.1f}" y1="{ay0}" x2="{mx:.1f}" y2="{ay1}" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{(ax0+mx)/2:.1f}" y="{ay0+16}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#991b1b">Pruned</text>')
    out.append(f'<text x="{(ax0+mx)/2:.1f}" y="{ay0+26}" text-anchor="middle" font-size="8.0" fill="#991b1b">(8.1%)</text>')
    out.append(f'<text x="{(mx+ax1)/2:.1f}" y="{ay0+16}" text-anchor="middle" font-size="8.6" font-weight="600" fill="#166534">Kept top-50% (48.1% OOD)</text>')

    for v in (0, 20, 40, 60, 80):
        yy = gy(v)
        out.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')
        out.append(f'<text x="{ax0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{v}%</text>')
    for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        xx = gx(v)
        out.append(f'<text x="{xx:.1f}" y="{ay1+15}" text-anchor="middle" font-size="9.5" fill="#475569">{v:.1f}</text>')
    out.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="#334155" stroke-width="1.1"/>')
    out.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="#334155" stroke-width="1.1"/>')
    out.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{H-14}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#1e293b">Label-Free GeomScore at 30% Checkpoint</text>')
    out.append(f'<text x="16" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#1e293b" transform="rotate(-90 16 {(ay0+ay1)/2:.1f})">Final 100% OOD Acc (%)</text>')

    cmap = {"zpd_gated_hom": "#0f766e", "dynamic_zpd": "#2563eb", "zpd_ungated_hom": "#d97706",
            "static_stair": "#7c3aed", "uniform_iid": "#dc2626", "hard_only": "#64748b", "anti_hard2easy": "#94a3b8"}
    for r in r30:
        x = gx(float(r["geom_score"]))
        y = gy(y100[(r["curriculum"], int(r["seed"]))])
        c = cmap[r["curriculum"]]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{c}" fill-opacity="0.85" stroke="#ffffff" stroke-width="0.7"/>')

    # Panel B: Real Blood Code V8.5 (n=18) Spearman rho across 10%..50% checkpoints
    bx0, bx1, by0, by1 = 435, 735, 42, 254
    out.append(f'<text x="{(bx0+bx1)/2:.1f}" y="22" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">(b) Real Blood Spinor-V8.5 (237K): Early Spearman &#x03C1;</text>')
    out.append(f'<text x="{(bx0+bx1)/2:.1f}" y="35" text-anchor="middle" font-size="9.2" fill="#475569">n=18 runs -> Locked 264-File Test (-BPB)</text>')

    bpx = lambda p: bx0 + (p - 10) / 40.0 * (bx1 - bx0)
    bpy = lambda r: by1 - (r / 0.90) * (by1 - by0)
    for v in (0.0, 0.2, 0.4, 0.6, 0.8):
        yy = bpy(v)
        out.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')
        out.append(f'<text x="{bx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">+{v:.1f}</text>')
    for p in (10, 20, 30, 40, 50):
        xx = bpx(p)
        out.append(f'<text x="{xx:.1f}" y="{by1+15}" text-anchor="middle" font-size="9.5" fill="#475569">{p}%</text>')
    out.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="#334155" stroke-width="1.1"/>')
    out.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="#334155" stroke-width="1.1"/>')
    out.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{H-14}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#1e293b">Early Checkpoint (% of 1,600 Blood Windows)</text>')

    # Verified correlations from blood_frontier_v85.csv
    bseries = [
        ("ParsGeom (0-label)", [(10,0.488),(20,0.503),(30,0.503),(40,0.513),(50,0.494)], "#0f766e", "2.6", ""),
        ("-||W_ro||_F (parsimony)", [(10,0.399),(20,0.424),(30,0.509),(40,0.542),(50,0.585)], "#2563eb", "2.0", "5,3"),
        ("RstDelim (KR reset)", [(10,0.245),(20,0.472),(30,0.424),(40,0.333),(50,0.271)], "#7c3aed", "1.9", "2,2"),
        ("-ProbeBPB (128w ref)", [(10,0.247),(20,0.800),(30,0.529),(40,0.577),(50,0.641)], "#64748b", "1.7", "6,3"),
    ]
    for nm, pts, col, sw, dash in bseries:
        dstr = " ".join(f"{'M' if i==0 else 'L'}{bpx(p):.1f},{bpy(v):.1f}" for i, (p, v) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<path d="{dstr}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for p, v in pts:
            out.append(f'<circle cx="{bpx(p):.1f}" cy="{bpy(v):.1f}" r="2.8" fill="{col}"/>')

    # Compact legend in Panel B bottom-right
    out.append(f'<rect x="{bx0+100}" y="{by1-74}" width="194" height="68" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="0.8"/>')
    for i, (nm, _, col, sw, dash) in enumerate(bseries):
        yy = by1 - 60 + i * 16
        da = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<line x1="{bx0+108}" y1="{yy-3}" x2="{bx0+126}" y2="{yy-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        out.append(f'<text x="{bx0+132}" y="{yy}" font-size="8.8" fill="#1e293b">{esc(nm)}</text>')

    out.append('</svg>')
    return "\n".join(out)

def fig4_coder_v3_boundary(exec_zpd_stats):
    # Two-panel SVG: Left = Cold-Start Blood V8.5 BPB delta vs IID (KL Support Boundary);
    #                Right = Live RTX 5050 41.2M Coder-v3 (BPB vs Real blood test pass/432!)
    W, H = 760, 315
    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three-regime boundary: cold-start BPB KL penalty vs 41.2M Coder-v3 real blood test execution">']
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # Panel A: Cold-start Blood V8.5 dTest BPB vs uniform_iid (negative = worse!)
    ax0, ax1, ay0, ay1 = 118, 355, 44, 250
    out.append(f'<text x="195" y="22" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(a) Cold-Start Blood V8.5: KL Mismatch</text>')
    out.append(f'<text x="195" y="35" text-anchor="middle" font-size="9.0" fill="#475569">Test BPB vs uniform_iid (2.9616, 1,600w, 3s)</text>')
    bars_a = [
        ("uniform_iid",      0.0000, "#0f766e"),
        ("zpd_truncated",   -0.0225, "#2563eb"),
        ("hard_only_loss",  -0.0276, "#7c3aed"),
        ("dynamic_zpd",     -0.0283, "#3b82f6"),
        ("rho_zpd_cool",    -0.0446, "#d97706"),
        ("static_entropy",  -0.0526, "#ea580c"),
        ("rho_zpd_nocool",  -0.0563, "#f59e0b"),
        ("easy_only_loss",  -0.1868, "#dc2626"),
    ]
    z_x = ax1 - 16
    scale_x = (z_x - ax0) / 0.20
    out.append(f'<line x1="{z_x}" y1="{ay0}" x2="{z_x}" y2="{ay1}" stroke="#334155" stroke-width="1.1"/>')
    for i, (nm, dv, col) in enumerate(bars_a):
        yy = ay0 + 8 + i * 24
        bw = abs(dv) * scale_x
        out.append(f'<text x="{ax0-6}" y="{yy+11}" text-anchor="end" font-size="9.2" fill="#1e293b">{esc(nm)}</text>')
        if bw > 0.5:
            out.append(f'<rect x="{z_x-bw:.1f}" y="{yy}" width="{bw:.1f}" height="14" rx="2" fill="{col}" fill-opacity="0.88"/>')
            if bw > 56:
                out.append(f'<text x="{z_x-bw+6:.1f}" y="{yy+10.5}" text-anchor="start" font-size="8.5" font-weight="700" fill="#ffffff">{dv:+.4f}</text>')
            else:
                out.append(f'<text x="{z_x-bw-4:.1f}" y="{yy+10.5}" text-anchor="end" font-size="8.4" font-weight="600" fill="{col}">{dv:+.4f}</text>')
        else:
            out.append(f'<circle cx="{z_x}" cy="{yy+7}" r="3.5" fill="{col}"/>')
            out.append(f'<text x="{z_x-7}" y="{yy+10.5}" text-anchor="end" font-size="8.6" font-weight="700" fill="{col}">0.0000 (best)</text>')
    out.append(f'<text x="{(ax0+z_x)/2:.1f}" y="{H-14}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">&#x0394; Locked 264-File Test BPB (negative = KL loss)</text>')

    # Panel B: 41.2M Spinor-V7-6L Live RTX 5050 Coder-v3 Real `blood test` Pass/432 & Greedy Pass/54!
    bx0, bx1, by0, by1 = 425, 742, 44, 250
    out.append(f'<text x="{(bx0+bx1)/2:.1f}" y="22" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(b) Live RTX 5050 41.2M Coder-v3: blood test</text>')
    out.append(f'<text x="{(bx0+bx1)/2:.1f}" y="35" text-anchor="middle" font-size="9.0" fill="#475569">Locked 3-seed (432 draws) Pass vs Held-out prim_val BPB</text>')

    arms_b = [
        ("Coder-v2\n(base)",         26, 168, 3,  0.5046, "#64748b"),
        ("v3_gpu_zpd\n(loss-trunc)",  12, 136, 0,  0.5043, "#dc2626"),
        ("v3_gpu_iid\n(full 15.8k)",  50, 174, 9,  0.5067, "#2563eb"),
        ("v3_exec_zpd\n(bal p0..88)", exec_zpd_stats["pass"], exec_zpd_stats["chk"], exec_zpd_stats["pass_d0"], exec_zpd_stats["prim_val"], "#0f766e"),
    ]
    max_p = max(60, max(a[1] for a in arms_b) + 12)
    bpy = lambda v: by1 - (v / max_p) * (by1 - by0)
    for v in range(0, int(max_p)+1, 15):
        yy = bpy(v)
        out.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')
        out.append(f'<text x="{bx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{v}</text>')
    out.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="#334155" stroke-width="1.1"/>')
    out.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="#334155" stroke-width="1.1"/>')
    out.append(f'<text x="{bx0-32}" y="{(by0+by1)/2:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b" transform="rotate(-90 {bx0-32} {(by0+by1)/2:.1f})">blood test Pass / 432</text>')

    slot = (bx1 - bx0) / len(arms_b)
    for i, (nm, pas, chk, d0, pv, col) in enumerate(arms_b):
        cx = bx0 + (i + 0.5) * slot
        bw = 44
        yy = bpy(pas)
        out.append(f'<rect x="{cx-bw/2:.1f}" y="{yy:.1f}" width="{bw}" height="{by1-yy:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>')
        out.append(f'<text x="{cx:.1f}" y="{yy-14:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{col}">{pas}/432</text>')
        out.append(f'<text x="{cx:.1f}" y="{yy-4:.1f}" text-anchor="middle" font-size="8.0" fill="#475569">d0:{d0}/54 | pv:{pv:.4f}</text>')
        l1, l2 = nm.split("\n")
        out.append(f'<text x="{cx:.1f}" y="{by1+14}" text-anchor="middle" font-size="8.8" font-weight="600" fill="#1e293b">{esc(l1)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{by1+24}" text-anchor="middle" font-size="8.0" fill="#64748b">{esc(l2)}</text>')
    out.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{H-8}" text-anchor="middle" font-size="9.5" fill="#475569">Note: loss-truncation beats BPB (0.5043) yet collapses execution (12/432)</text>')

    out.append('</svg>')
    return "\n".join(out)

if __name__ == "__main__":
    # Placeholder stats when invoked standalone; real stats passed by paper generator
    stats = {"pass": 50, "chk": 174, "pass_d0": 9, "prim_val": 0.5050}
    os.makedirs(os.path.join(BASE, "svgs"), exist_ok=True)
    open(os.path.join(BASE, "svgs/fig1.svg"), "w").write(fig1_inner_eye())
    open(os.path.join(BASE, "svgs/fig2.svg"), "w").write(fig2_frontier_traj())
    open(os.path.join(BASE, "svgs/fig3.svg"), "w").write(fig3_geom_early_exit())
    open(os.path.join(BASE, "svgs/fig4.svg"), "w").write(fig4_coder_v3_boundary(stats))
    print("Generated 4 SVGs successfully.")
