"""W11 Phase IV static media cards (1920x1080 PNG): V4 human search, V5 human mechanism, V7 sparse feedback.
Every text excerpt is read from the actual source files / run outputs at render time (no retyped code).
  python experiments/w11/p4/cards_p4.py --runs experiments/w11/p4/runs --out <media dir>
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figures_p4 import CAT, GRID, INK, INK2, SURF  # noqa: E402

CATCOL = {"activity": "#b9b8b3", "find": CAT[1], "retrieve": CAT[0], "clear": CAT[2], "recover": CAT[4], "tidy": "#d8d7d2",
          "idle": SURF}


def _records(hid, seed, probe, aware, react):
    from wp3_examples import arm  # noqa: F401
    from hh2.episode import run_episode
    from hh2.policy import POLICIES
    from hh2.profile import HouseholdProfile, draw_intentions, rng_streams
    from hh2.world import SymbolicWorld
    from probes import Probe
    from wp6_metrics import B, CFG
    p = HouseholdProfile.from_config(CFG, hid)
    it = draw_intentions(p, rng_streams(hid, seed)["intentions"], program="cooking")
    pol = POLICIES["Never"](B.robot["destinations"], B.robot["default_where"]) if probe is None else \
        Probe(*probe, "spice", B.robot["destinations"], B.roles["workspace"], B.roles["workspace_zone"])
    r = run_episode(p, B, SymbolicWorld(B, p.objects), pol, None, seed=seed, intentions=it, awareness=aware,
                    cleanup_reaction=react, resident_kw={"search_model": "context_v1", "trace_chains": True})
    return r, r["_objects"]["resident"]


def v4(runs: Path, out: Path):
    ex = {e["name"]: e for e in json.loads((runs / "wp3" / "wp3_examples.json").read_text())["examples"]}
    panels = [("wrong_WHEN", "Wrong WHEN: spice moved to its habitual place while the cooking was only suspended; "
                             "the resident RESUMES and expects it where they left it", ("premature", "habitual"), "search"),
              ("shared_knowledge", "Shared knowledge: the same place, after release; the resident's own cleanup "
                                   "expects it on the prep counter and verifies by searching", ("timely", "habitual"),
               "search")]
    fig, axs = plt.subplots(len(panels), 1, figsize=(19, 9.5))
    for ax, (name, title, probe, react) in zip(axs, panels):
        e = ex[name]
        rn, resn = _records(e["household"], e["seed"], None, e["awareness"], react)
        rm, resm = _records(e["household"], e["seed"], probe, e["awareness"], react)
        mt = rm["moves"][0]["t"]
        acc = [x for x in resm.records if x["t_start"] >= mt and x["category"] in ("find", "retrieve", "recover", "clear")]
        t_lo = (acc[0]["t_start"] if acc else mt) - 25
        t_hi = (acc[-1]["t_end"] if acc else mt) + 15
        for row, (lab, res) in enumerate((("Never", resn), (f"MOVE at t={mt:.0f}s", resm))):
            for x in res.records:
                if x["t_end"] < t_lo or x["t_start"] > t_hi or x["prim"] in ("wait", "use"):
                    continue
                c = CATCOL.get(x["category"], "#cccccc")
                ax.barh(row, x["t_end"] - x["t_start"], left=x["t_start"], color=c, edgecolor=SURF, linewidth=2,
                        height=0.55)
                ob = (x.get("obj") or "")[:5]
                txt = {"navigate": f"walk→{x['zone_to'][:7]}", "inspect": f"look {ob}@{(x.get('placement') or '')[:9]}",
                       "take": f"take {ob}", "put_down": f"put {ob}@{(x.get('placement') or '')[:9]}"}.get(x["prim"], x["prim"])
                if x["t_end"] - x["t_start"] >= 2.5:
                    ax.text((x["t_start"] + x["t_end"]) / 2, row + 0.42, txt, ha="center", fontsize=10, color=INK)
        ax.set_yticks([0, 1], ["Never", "same scenario,\nprobe MOVE"])
        ax.set_xlim(t_lo, t_hi)
        ax.set_ylim(-0.5, 1.8)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}\n{e['household']} seed {e['seed']} · resident {e['awareness']} · "
                     f"ΔE_H (frozen p2-v1) = {e['dE_p2v1']:+.1f} s · ΔE_H (candidate attr_v2) = {e['dE_attr_v2']:+.1f} s · "
                     f"ΔM_h = {e['dM_h']:+.3f}", loc="left", fontsize=12.5, color=INK)
    axs[-1].set_xlabel("household time [s] (simulated, declared TimeModel)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=CATCOL[k], label=k) for k in ("activity", "find", "retrieve", "recover", "tidy")],
               ncol=5, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.965), fontsize=12)
    fig.suptitle("V4 · Human search after a MOVE: complete action chains (T1 symbolic; resident memory is EVALUATOR-ONLY; "
                 "grey 'activity' = nominal access, not counted in eq. 1)", x=0.01, ha="left", fontsize=14, color=INK2)
    fig.tight_layout(rect=(0, 0.0, 1, 0.93))
    fig.savefig(out / "V4_human_search_chains.png", dpi=101, facecolor=SURF)
    plt.close(fig)


def _card(title, cols, path, sub=""):
    from PIL import Image, ImageDraw, ImageFont
    cv = Image.new("RGB", (1920, 1080), (18, 22, 30))
    d = ImageDraw.Draw(cv)
    d.text((24, 14), title, font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28),
           fill=(240, 239, 236))
    if sub:
        d.text((24, 52), sub, font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17),
               fill=(170, 175, 185))
    mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    x = 24
    for (head, body, wdt) in cols:
        d.rectangle([x - 8, 88, x + wdt - 16, 1066], fill=(28, 33, 44))
        d.text((x, 96), head, font=bold, fill=(255, 196, 64))
        for k, ln in enumerate(body.splitlines()[:52]):
            d.text((x, 128 + 18 * k), ln[: int(wdt / 8.6)], font=mono, fill=(220, 224, 230))
        x += wdt
    cv.save(path)


def v5(runs: Path, out: Path):
    from hh2 import activity, resident
    toml = (HERE.parents[0] / "p2" / "configs" / "households_kitchen_p4.toml").read_text().splitlines()
    i_tb, i_pa = toml.index(next(x for x in toml if x.startswith("[timing.B]"))), \
        toml.index(next(x for x in toml if x.startswith("[placement.A]")))
    prof = [x.split("#")[0].rstrip() if x.startswith(("[", "theta")) else x for x in toml[i_tb:] if x.strip()]
    prof = [x if len(x) < 70 else x[:67] + "…" for x in prof]           # verbatim contiguous blocks, comments cut
    tea = inspect.getsource(activity.tea).split('"""')
    tea_src = tea[0] + '"""…"""' + tea[2]
    eo = inspect.getsource(resident.Resident.expected_order)
    _card("V5 · Human mechanism: authored profile + activity program + search-context logic (actual source)",
          [("Profile (households_kitchen_p4 v1.1, verbatim)", "\n".join(prof[:50]), 600),
           ("ActivityProgram tea (hh2/activity.py)", tea_src, 690),
           ("Search context (hh2/resident.py)", eo, 630)],
          out / "V5_human_mechanism_card.png",
          "Profiles are authored configurations, not a learned human database. Adding `tea` needed: one program function, "
          "one registry + REQUIREMENTS entry, one [timing.*.programs.tea] block (generic draw); no engine change.")


def v7(runs: Path, out: Path):
    d = json.loads((runs / "wp45" / "wp4_feedback.json").read_text())["example_trace"]
    opp = next(o for o in d["opportunity_log"] if o["sent"])
    msg = d["delivered"][0]
    pub = next(e for e in d["public_events_around"] if e["type"] == "resident_feedback")
    near = [e for e in d["public_events_around"] if e["type"] != "resident_feedback"][:6]
    rec = d["evidence_records"][0]
    j = lambda x: json.dumps(x, indent=1, default=str)  # noqa: E731
    _card("V7 · Sparse feedback: resident experience → explicit message → public history → reference evidence",
          [("1 resident side (PRIVATE): opportunity", j(opp) + "\n\nmessage (outbox):\n" + j({k: msg[k] for k in
                                                                                             ("t_said", "obj", "says", "placement", "source", "basis")}), 470),
           ("2 delivered into PublicHistory (typed)", j(pub), 470),
           ("   implicit observation events nearby", j(near), 470),
           ("3 robot side: FeedbackEvidence record", j(rec) + "\n\nsummary:\n" + j(d["evidence_summary"]), 470)],
          out / "V7_sparse_feedback_trace.png",
          f"{d['hid']} seed {d['seed']} · robot {d['robot']} · resident {d['awareness']} · mode {d['mode']} (fb-v1). "
          "Explicit (basis=explicit) is kept apart from implicit events (observed/inferred). Silence updates nothing.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for f in (v4, v5, v7):
        f(a.runs, a.out)
        print("ok", f.__name__)
