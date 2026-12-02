"""G1 visual evidence V-G1a..f from real G1 traces (no conceptual placeholders, no invented numbers).

  python experiments/w11/g1/g1_viz.py --g1 <G1> --g0 <G0> --sha <code sha>
Captions state tier, observer mode, proxy, turn-based, seed, SHA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ZONE_C = {"DESK": "#2a78d6", "SHELF_SIDE": "#eb6834", "AWAY": "#1baf7a"}          # validated (light)
ZONE_T = {"DESK": "D", "SHELF_SIDE": "S", "AWAY": "A"}
PLACE_C = {"OTHER": "#eda100", "DESK_FLOOR": "#e87ba4", "L4": "#6250d6"}          # validated (light)
PLACE_T = {"OTHER": "held", "DESK_FLOOR": "floor", "L4": "L4=θ"}
SCEN = ("S-Finish", "S-Pause-visible", "S-Pause-away")
POL = ("Never", "Immediate", "History-v0")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK})


def rows(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "trace.jsonl").read_text().splitlines() if x.strip()]


def events(r: dict) -> list[str]:
    e, o = r["resident"]["intent"]["purpose"], r["resident"]["outcome"]
    ev = []
    if e == "access":
        ev.append("access ✓" if o.get("took") else "ACCESS FAIL")
    if e == "retrieve" and o.get("took"):
        ev.append("retrieve")
    if e == "cleanup_pickup" and not o.get("took"):
        ev.append("missing")
    if e == "cleanup_put" and o.get("put"):
        ev.append("clean→θ")
    if o.get("found_at_theta"):
        ev.append("at θ ✓")
    return ev


# ------------------------------------------------------------------ V-G1d matched timelines
def v_g1d(g1: Path, out: Path, sha: str, seed: int = 0) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 13.5), sharex=True)
    for ax, sc in zip(axes, SCEN):
        y = 0
        ticks = []
        for pol in reversed(POL):              # drawn bottom-up -> Never on top
            rr = rows(g1 / "rollouts" / f"{sc}_{pol}_s{seed}")
            s = json.loads((g1 / "rollouts" / f"{sc}_{pol}_s{seed}" / "summary.json").read_text())
            base = y
            for r in rr:
                t, z = r["tick"], r["resident_zone"]
                hold = r["holding"] == "cube1"
                ax.broken_barh([(t + 0.03, 0.94)], (base + 2.1, 0.8), facecolors=ZONE_C[z],
                               hatch="////" if hold else None, edgecolor=SURF, linewidth=0)
                ax.text(t + 0.5, base + 2.5, ZONE_T[z], ha="center", va="center", color="white", fontsize=8,
                        fontweight="bold")
                pl = r["placements"]["cube1"]
                key = pl if pl in PLACE_C else "OTHER"
                ax.broken_barh([(t + 0.03, 0.94)], (base + 1.1, 0.8), facecolors=PLACE_C[key], edgecolor=SURF)
                ax.text(t + 0.5, base + 1.5, PLACE_T[key], ha="center", va="center", color="white", fontsize=7)
                lab = []
                if r["robot"]["action"] == "MOVE":
                    mv = r.get("move", {})
                    lab.append("ROBOT MOVE→L4" + (" (pl✓ fm✓)" if mv.get("placement_success") and
                                                  mv.get("full_move_strict") else " (pl/fm ✗)"))
                    ax.plot(t + 0.5, base + 0.75, marker="^", ms=9, color=INK)
                lab += events(r)
                if lab:
                    ax.text(t + 0.5, base + (0.42 if t % 2 else 0.12), "\n".join(lab), ha="center", va="center", fontsize=6.5,
                            color=INK if any(x.isupper() for x in "".join(lab)) else INK2)
            m = s["metrics"]
            ticks.append((base + 1.5, f"{pol}\naccess fail {m['access_failures']} · search {m['search_inspections']}\n"
                                      f"resident transports {m['resident_transports']} · off-θ ticks "
                                      f"{m['released_off_theta_ticks']}"))
            ax.text(-0.25, base + 2.5, "resident", ha="right", va="center", fontsize=7, color=INK2)
            ax.text(-0.25, base + 1.5, "cube1", ha="right", va="center", fontsize=7, color=INK2)
            ax.text(-0.25, base + 0.5, "robot / events", ha="right", va="center", fontsize=7, color=INK2)
            ax.axhline(base - 0.15, color=GRID, lw=1)
            y += 3.4
        ax.set_yticks([p for p, _ in ticks], [l for _, l in ticks], fontsize=7.5)
        ax.tick_params(axis="y", pad=58, length=0)
        d = s["intentions"]["durations"]
        ax.set_title(f"{sc}  ·  seed {seed}  ·  intentions identical across policies (u1={d['u1']}, p={d['p']}, "
                     f"u2={d['u2']}, c={d['c']})", loc="left", fontsize=10, color=INK)
        ax.set_ylim(-0.3, y - 0.3)
        ax.set_xlim(-0.1, 16)
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
    axes[-1].set_xticks(np.arange(16) + 0.5, [str(i) for i in range(16)])
    axes[-1].set_xlabel("household tick (1 tick = 15 household-min; turn-based, resident paused during robot MOVE)")
    leg = [Patch(facecolor=c, label=f"resident @{k}") for k, c in ZONE_C.items()]
    leg += [Patch(facecolor="white", edgecolor=INK2, hatch="////", label="resident holding cube1")]
    leg += [Patch(facecolor=c, label=f"cube1: {PLACE_T[k]}") for k, c in PLACE_C.items()]
    fig.legend(handles=leg, loc="upper center", ncol=7, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.01, 0.003, f"V-G1d · real traces G1/rollouts/<scenario>_<policy>_s{seed}/trace.jsonl · T2 embodied · "
             "decision obs = visibility_filtered (privileged segmentation gating, NOT perception) · MOVE planning "
             f"privileged\nproxy = humanoid×0.25 visual-only, non-colliding · WHERE fixed L4 = θ by construction · "
             f"dev seeds 0–2 all drew c=2, p=4 (see REPORT) · code {sha}",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.975))
    fig.savefig(out / "V-G1d_matched_timelines.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ V-G1e placement vs full-MOVE diagnostics
def v_g1e(g1: Path, g0: Path, out: Path, sha: str) -> dict:
    groups = {}
    re = json.loads((g1 / "g0_completion_reannotation.json").read_text())["rows"]
    names = {1: "L2", 2: "L3", 3: "L4"}
    for b, n in names.items():
        sel = [x for x in re if x["board"] == b and x["completion"] != "planning_failed"]
        groups[f"G0 rerun · floor→{n} (executed)"] = sel
    groups["G0 rerun · planning failed (agent reuse / native goal)"] = [x for x in re if x["completion"] == "planning_failed"]
    f1 = [json.loads(p.read_text())["move"] for p in sorted((g1 / "f1").glob("*_s*.json"))]
    groups["G1 F1 · DESK_FLOOR→L4, cube0@L3, from obs pose"] = f1
    pers = [c for r in json.loads((g1 / "persistence" / "persistence.json").read_text()) for c in r["cycles"]]
    groups["G1 persistence · after env termination →L4"] = pers
    ix = json.loads((g1 / "rollouts" / "index_matrix.json").read_text())["runs"]
    rmv = [m for r in ix for m in r["moves"]]
    groups["G1 rollouts · policy MOVEs →L4"] = rmv
    cols = [("plan_completed", lambda m: m["completion"] == "plan_completed"),
            ("placement\n(W09 window)", lambda m: bool(m["placement_success"])),
            ("full-MOVE strict\n(incl. retreat)", lambda m: bool(m["full_move_strict"]))]
    labels = list(groups)
    M = np.full((len(labels), len(cols)), np.nan)
    txt = [["" for _ in cols] for _ in labels]
    table = {}
    for i, g in enumerate(labels):
        ms = groups[g]
        table[g] = {"n": len(ms)}
        for j, (c, f) in enumerate(cols):
            k = sum(1 for m in ms if f(m))
            table[g][c] = k
            if ms:
                M[i, j] = k / len(ms)
                txt[i][j] = f"{k}/{len(ms)}"
    cons = {}
    for r in ix:
        for m in r["moves"]:
            key = (r["scenario"], r["policy"] + ("" if r["observer_mode"] == "visibility_filtered" else " (priv.)"))
            cons.setdefault(m["household_consequence"], {}).setdefault(key, 0)
            cons[m["household_consequence"]][key] += 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0]})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#2a78d6", "#184f95"])
    a1.imshow(np.nan_to_num(M, nan=0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(labels)):
        for j in range(len(cols)):
            v = M[i, j]
            a1.text(j, i, txt[i][j] or "—", ha="center", va="center", fontsize=9,
                    color="white" if (v == v and v > 0.6) else INK)
    a1.set_xticks(range(len(cols)), [c for c, _ in cols], fontsize=8)
    a1.set_yticks(range(len(labels)), labels, fontsize=8)
    a1.set_title("Per-MOVE outcome windows are reported separately (completion ≠ success)", loc="left", fontsize=9.5)
    a1.set_xticks(np.arange(-.5, len(cols)), minor=True)
    a1.set_yticks(np.arange(-.5, len(labels)), minor=True)
    a1.grid(which="minor", color=SURF, lw=2)
    a1.tick_params(which="both", length=0)
    order = {"S-Finish": 0, "S-Pause-visible": 1, "S-Pause-away": 2}
    keys = sorted({k for v in cons.values() for k in v}, key=lambda k: (order[k[0]], k[1]))
    C = np.array([[cons[c].get(k, 0) for k in keys] for c in sorted(cons)], dtype=float)
    a2.imshow(C, cmap=cmap, vmin=0, vmax=max(1, C.max()), aspect="auto")
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            a2.text(j, i, str(int(C[i, j])), ha="center", va="center", fontsize=9,
                    color="white" if C[i, j] > 0.6 * C.max() else INK)
    a2.set_xticks(range(len(keys)), [f"{s}\n{p}" for s, p in keys], fontsize=7)
    a2.set_yticks(range(len(cons)), sorted(cons), fontsize=8)
    a2.set_title("Household consequence per rollout MOVE (count, seeds 0–2)", loc="left", fontsize=9.5)
    a2.set_xticks(np.arange(-.5, len(keys)), minor=True)
    a2.set_yticks(np.arange(-.5, len(cons)), minor=True)
    a2.grid(which="minor", color=SURF, lw=2)
    a2.tick_params(which="both", length=0)
    fig.text(0.01, 0.01, "V-G1e · sources: G1/g0_completion_reannotation.json (G0 critical_rerun_e16a42c), G1/f1/, "
             "G1/persistence/, G1/rollouts/index_matrix.json · privileged planning, evaluator truth · "
             "\nplan_completed = executed actions == plan length (raw log 'plan_exhausted: Ran out of planning steps' "
             f"is the normal end of a fully executed plan) · code {sha}", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "V-G1e_move_outcome_windows.png", dpi=150)
    plt.close(fig)
    return {"windows": table, "consequences": {c: {f"{s}|{p}": n for (s, p), n in v.items()} for c, v in cons.items()}}


# ------------------------------------------------------------------ V-G1a / V-G1b frames
def v_g1a(g1: Path, out: Path, sha: str) -> None:
    import imageio.v2 as iio
    run = g1 / "rollouts" / "S-Pause-away_Immediate_s0"
    fr = iio.mimread(run / "loop.gif", memtest=False)
    meta = json.loads((run / "loop_frames.json").read_text())
    trace = {r["tick"]: r for r in rows(run)}
    want = []
    for t in (0, 1, 4, 9, 10):
        want.append(next(m["frame"] for m in meta if m["tick"] == t and m["kind"] == "obs"))
    mv = [m["frame"] for m in meta if m["tick"] == 4 and m["kind"] == "move"]
    want.insert(3, mv[len(mv) // 2])
    img = np.concatenate([np.asarray(fr[i])[..., :3] for i in want], axis=0)
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=22)
    shots = []
    for t, z, lab in ((0, "shelf", "t0 SHELF_SIDE: takes cube1 from L4"), (1, "desk", "t1 DESK: holds cube1 (use)"),
                      (4, "desk", "t4 DESK: parks cube1 on DESK_FLOOR"), (10, "shelf", "t10 SHELF_SIDE: retrieves from L4")):
        im = Image.open(run / "witness" / f"t{t:02d}_{z}.png").convert("RGB")
        ImageDraw.Draw(im).rectangle((0, 0, im.width, 34), fill=(20, 20, 20))
        ImageDraw.Draw(im).text((10, 5), lab, fill=(235, 235, 235), font=font)
        shots.append(np.asarray(im.resize((img.shape[1] // 4, img.shape[1] // 4 * 9 // 16))))
    img = np.concatenate([np.concatenate(shots, axis=1), img], axis=0)
    fig = plt.figure(figsize=(img.shape[1] / 100, img.shape[0] / 100 + 0.35), dpi=100)
    ax = fig.add_axes((0, 0.35 / (img.shape[0] / 100 + 0.35), 1, 1 - 0.35 / (img.shape[0] / 100 + 0.35)))
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.005, 0.004, "V-G1a · top row: witness close-ups (viz-only cameras, not robot sensors) · S-Pause-away, Immediate, seed 0 · resident fetches cube1 from L4 (t0), holds it at "
             "DESK (t1), parks it on DESK_FLOOR (t4); robot MOVE (t4); resident returns: access failure (t9), retrieval "
             f"from L4 (t10) · real frames from rollouts/.../loop.gif · proxy humanoid×0.25 visual-only · code {sha}",
             fontsize=8, color=INK2)
    fig.savefig(out / "V-G1a_resident_object_interaction.png", dpi=100, facecolor=SURF)
    plt.close(fig)
    assert trace[9]["resident"]["intent"]["purpose"] == "access" and not trace[9]["resident"]["outcome"].get("took")


def v_g1b(g1: Path, out: Path, sha: str) -> None:
    from PIL import Image
    run = g1 / "rollouts" / "S-Pause-away_Immediate_s0"
    obs = [json.loads(x) for x in (run / "observations.jsonl").read_text().splitlines() if x.strip()]
    pick = [(0, "obs"), (1, "obs"), (4, "obs"), (4, "post"), (6, "obs"), (9, "obs"), (10, "obs")]
    cols = [("S2-6", "base"), ("S2-6", "wrist"), ("S2-1", "base"), ("S2-1", "wrist")]
    fig, axes = plt.subplots(len(pick), len(cols) + 1, figsize=(15, 2.05 * len(pick)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
    for i, (t, tag) in enumerate(pick):
        o = next(x for x in obs if x["tick"] == t and x["tag"] == tag)
        for j, (pose, cam) in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(Image.open(run / "frames" / f"t{t:02d}_{tag}_{pose}_{cam}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"pose {pose} · {cam} camera", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"tick {t} ({tag})", fontsize=8.5)
        ax = axes[i, -1]
        ax.axis("off")
        h = o["human"]
        c1 = o["objects"]["cube1"]
        lines = [f"human: DESK={h['DESK']}", f"  SHELF_SIDE={h['SHELF_SIDE']}", f"  AWAY={h['AWAY']}",
                 f"cube1 detected@{c1['detected']}", f"  DESK_FLOOR={c1['placements']['DESK_FLOOR']}",
                 f"  L4={c1['placements']['L4']} · L2={c1['placements']['L2']}"]
        ax.text(0, 0.5, "\n".join(lines), fontsize=7.5, va="center", family="monospace")
    fig.text(0.005, 0.003, "V-G1b · actual robot-camera frames from the 2 fixed observation poses (reached via env.step) "
             "· S-Pause-away, Immediate, seed 0 · values = visibility_filtered observation (evaluator segmentation "
             "≥ 50 px gating; identity from sim ids = privileged correspondence; NOT perception) · "
             "'not_detected_covered' = covered region, nothing seen (non-detection, not absence); 'unobserved' = no "
             f"view covers it (AWAY, L2) · sensor_grounded detector not implemented · code {sha}", fontsize=7,
             color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(out / "V-G1b_robot_camera_observations.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ V-G1f three worlds (SVG)
def v_g1f(out: Path, sha: str) -> None:
    """Three worlds + information paths, hand-laid SVG. solid = implemented+tested in G1; dashed = implemented,
    privileged/diagnostic; dotted = proposed (not implemented). Explicit arrowheads (no SVG markers)."""
    import math
    DASH, DOT = "7 5", "2 5"
    g = []

    def text(x, y, s, size=11, fill="#52514e", weight="400", anchor="start"):
        g.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                 f'text-anchor="{anchor}">{s}</text>')

    def box(x, y, w, h, title, lines, fill="#ffffff", dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="#52514e" '
                 f'stroke-width="1.2"{da}/>')
        text(x + 10, y + 20, title, 12.5, "#0b0b0b", "600")
        for i, ln in enumerate(lines):
            text(x + 10, y + 38 + 15 * i, ln, 11)

    def arrow(pts, dash=None, label=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x},{y}" for x, y in pts)
        g.append(f'<polyline points="{p}" fill="none" stroke="#0b0b0b" stroke-width="1.8"{da}/>')
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        a = math.atan2(y2 - y1, x2 - x1)
        L, Wd = 10, 5
        bx, by = x2 - L * math.cos(a), y2 - L * math.sin(a)
        q = [(x2, y2), (bx + Wd * math.sin(a), by - Wd * math.cos(a)), (bx - Wd * math.sin(a), by + Wd * math.cos(a))]
        g.append('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in q) + '" fill="#0b0b0b"/>')
        for (lx, ly, s) in (label or []):
            text(lx, ly, s, 10.5, "#0b0b0b")

    W, H = 1200, 790
    box(200, 60, 780, 110, "1 · EXECUTION WORLD — KinDER Shelf3D-o2 (pybullet), one env for all 16 ticks",
        ["robot · shelf L1–L4 · cube0@L3 · cube1 · resident proxy (humanoid×0.25, visual-only, non-colliding)",
         "env 'terminated' flag (all cubes up) is logged, never used for control",
         "turn-based: resident acts, robot observes / decides / executes; resident paused during MOVE"], "#f0efec")
    box(20, 300, 330, 170, "RESIDENT (private, scripted)",
        ["Behavior: scenario script, θ, u1 / p / u2 / c draws", "Memory: last put / seen; habitual = own θ",
         "Observation: only placements at its zone", "Executor: SOLE object-pose writer",
         "Embodiment: proxy pose + held cube", "no robot labels, no global locations"])
    box(420, 300, 320, 170, "2 · ROBOT PUBLIC WORLD",
        ["Observer: 2 fixed poses S2-6, S2-1 (env.step)", "detected / not_detected_covered /",
         "unobserved — never absent", "PublicHistory: whitelist + token test",
         "Policy: Never / Immediate / History-v0", "WHERE = L4 (declared convention)"])
    box(830, 300, 330, 170, "3 · PLANNING WORLD",
        ["KinDER bilevel models' internal simulator", "P1 layer place + P2 per-object goal (G0)",
         "new planner per MOVE; GDR as W09", "initialised from the TRUE observation vector",
         "no reconstructed scene in G1"])
    box(420, 560, 320, 110, "ManipulationExecutor (robot)",
        ["env.step only (no teleport)", "completion: executed == plan length",
         "placement (W09 window) and full-MOVE strict", "reported separately"])
    box(860, 560, 300, 110, "EVALUATOR (evaluator-only)",
        ["reads truth, θ, intentions, MOVE contracts", "never reaches the policy (history token test)"], "#f0efec")
    box(690, 205, 100, 45, "detector", ["(proposed)"], "#fcfcfb", DOT)
    arrow([(215, 170), (90, 300)], None, [(20, 196, "reads only local truth"), (20, 210, "at inspected placement")])
    arrow([(300, 300), (300, 170)], None, [(308, 225, "writes object"), (308, 239, "poses (guard;"), (308, 253, "robot untouched)")])
    arrow([(470, 170), (470, 300)], DASH, [(478, 232, "segmentation-gated truth (≥50 px)"),
                                           (478, 246, "= visibility_filtered (privileged)")])
    arrow([(740, 170), (740, 205)], None, [(748, 192, "RGB-D frames (saved)")])
    arrow([(740, 250), (740, 300)], DOT)
    arrow([(940, 170), (940, 300)], DASH, [(948, 240, "true obs vector")])
    arrow([(590, 470), (590, 560)], None, [(598, 520, "MOVE(o, L4)")])
    arrow([(1000, 470), (740, 600)], None, [(905, 540, "plan")])
    arrow([(420, 615), (385, 170)], None, [(335, 540, "env.step")])
    arrow([(740, 450), (830, 450)], DOT, [(748, 490, "belief → reconstructed"), (748, 503, "scene (proposed)")])
    arrow([(980, 115), (1180, 115), (1180, 610), (1160, 610)], DASH, [(990, 105, "truth (evaluator-only)")])
    g.append('<rect x="20" y="700" width="1160" height="76" rx="6" fill="#ffffff" stroke="#e4e3df"/>')
    g.append('<line x1="35" y1="718" x2="85" y2="718" stroke="#0b0b0b" stroke-width="1.8"/>')
    text(92, 722, "implemented and tested in G1", 11, "#0b0b0b")
    g.append(f'<line x1="300" y1="718" x2="350" y2="718" stroke="#0b0b0b" stroke-width="1.8" stroke-dasharray="{DASH}"/>')
    text(357, 722, "implemented, privileged / diagnostic information", 11, "#0b0b0b")
    g.append(f'<line x1="680" y1="718" x2="730" y2="718" stroke="#0b0b0b" stroke-width="1.8" stroke-dasharray="{DOT}"/>')
    text(737, 722, "proposed, NOT implemented", 11, "#0b0b0b")
    text(35, 745, f"V-G1f · code homeostasis w11-human-loop @ {sha} · post-MOVE feedback = the robot re-observes from the "
                  "fixed poses after every MOVE (same Observer edges)", 10.5)
    text(35, 762, "decision tier = visibility_filtered (NOT perception); MOVE planning privileged; sensor-grounded human "
                  "observation and belief-based planning scenes are proposed only", 10.5)
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="#fcfcfb"/>',
            f'<text x="20" y="32" font-size="17" font-weight="700" fill="#0b0b0b">G1 three worlds and information '
            f'paths, as implemented ({sha})</text>']
    (out / "V-G1f_three_worlds.svg").write_text("\n".join(head + g + ["</svg>"]))
    import shutil
    import subprocess
    if shutil.which("convert"):                     # PNG copy for slides (ImageMagick)
        subprocess.run(["convert", "-density", "130", str(out / "V-G1f_three_worlds.svg"),
                        str(out / "V-G1f_three_worlds.png")], check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", type=Path, required=True)
    ap.add_argument("--g0", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    out = a.g1 / "viz"
    out.mkdir(parents=True, exist_ok=True)
    v_g1a(a.g1, out, a.sha)
    v_g1b(a.g1, out, a.sha)
    v_g1d(a.g1, out, a.sha)
    tab = v_g1e(a.g1, a.g0, out, a.sha)
    v_g1f(out, a.sha)
    (out / "V-G1e_table.json").write_text(json.dumps(tab, indent=1))
    print(json.dumps(tab, indent=1))


if __name__ == "__main__":
    main()
