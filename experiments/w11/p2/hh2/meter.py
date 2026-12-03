"""EffortBurdenMeter (component 13): the W07 measurement design (Notion "From Tidying to Helping", archived
CONTEXT/sources/2026-11-09_notion_from-tidying-to-helping.md), implemented ALONGSIDE the frozen A4 evaluator.

  (1) C_H(pi; w) = sum_k (t_find + t_retrieve + t_clear + t_recover)   non-overlapping executed human action intervals
  (2) Delta E_H(pi) = E_w[C_H(pi0; w) - C_H(pi; w)]                     pi0 = Never (passive robot), same w, same T
  (3) D_h(X_t, c_t) in [0, 1], 0 if acceptable
  (5) D_h = 1/|O| sum_o g_t(o) 1[l_t(o) not in Theta_h(o, c_t)]          set-valued, context-dependent Theta_h
  (4) M_h(pi) = E_w[1/T int_0^T D_h dt]                                exact piecewise-constant integral
g_t(o) = 1 iff o is not held by the resident and not required by an unfinished activity (private activity state; robot
actions never set it). c_t = program of the live (active or suspended) activity, else "default".
Not in eq. (1) and reported separately: t_tidy (habitual put-back). Diagnostics alongside: per-category seconds and
counts, activity completion/abandonment, A4-analogue (Mess seconds, access failures, SR at T, MOVEs). No scalar.
"""

from __future__ import annotations

from .resident import EFFORT_CATS


class BurdenRecorder:
    """Snapshots (t, placement per object, g per object, context) at every state change; D is piecewise constant."""

    def __init__(self, profile, world, resident) -> None:
        self.p, self.w, self.r = profile, world, resident
        self.snaps: list[dict] = []

    def snap(self, t: float) -> None:
        s = {"t": round(float(t), 3), "pl": self.w.snapshot(), "g": {o: self.r.g(o) for o in self.w.objects},
             "ctx": self.r.context()}
        if self.snaps and self.snaps[-1]["t"] == s["t"]:
            self.snaps[-1] = s
        else:
            self.snaps.append(s)

    def d_of(self, s: dict) -> tuple[float, dict]:
        per = {o: int(s["g"][o] and not self.p.acceptable(o, s["pl"][o], s["ctx"])) for o in self.w.objects}
        return sum(per.values()) / len(per), per


def burden(rec: BurdenRecorder, T: float) -> dict:
    snaps = [s for s in rec.snaps if s["t"] <= T]
    area, per_obj_s, segs = 0.0, {o: 0.0 for o in rec.w.objects}, []
    for i, s in enumerate(snaps):
        t1 = snaps[i + 1]["t"] if i + 1 < len(snaps) else T
        dt = max(0.0, t1 - s["t"])
        d, per = rec.d_of(s)
        area += d * dt
        for o, v in per.items():
            per_obj_s[o] += v * dt
        segs.append({"t0": s["t"], "t1": round(t1, 3), "D": round(d, 4), "off": [o for o, v in per.items() if v]})
    return {"M_h": round(area / T, 6), "integral_D_s": round(area, 3), "T_s": T,
            "off_theta_released_s": {o: round(v, 3) for o, v in per_obj_s.items()}, "segments": segs}


def effort(records: list[dict], T: float | None = None) -> dict:
    recs = [r for r in records if T is None or r["t_end"] <= T + 1e-9]
    by = {}
    cnt = {}
    for r in recs:
        by[r["category"]] = by.get(r["category"], 0.0) + r["duration_s"]
        cnt[r["category"]] = cnt.get(r["category"], 0) + 1
    ivs = sorted((r["t_start"], r["t_end"]) for r in recs if r["category"] in EFFORT_CATS)
    overlap = sum(max(0.0, a[1] - b[0]) for a, b in zip(ivs, ivs[1:]))
    c_h = sum(by.get(c, 0.0) for c in EFFORT_CATS)
    return {"C_H_s": round(c_h, 3), "by_category_s": {k: round(v, 3) for k, v in sorted(by.items())},
            "counts": dict(sorted(cnt.items())), "tidy_s_not_in_eq1": round(by.get("tidy", 0.0), 3),
            "C_H_plus_tidy_s_diagnostic": round(c_h + by.get("tidy", 0.0), 3),
            "overlap_s": round(overlap, 6),
            "distance_m": round(sum(r["distance_m"] for r in recs), 3)}


def completion(resident) -> dict:
    out = {}
    for a, st in resident.active.items():
        last = [e for e in resident.events if e["activity"] == a and e["kind"] in ("complete", "abandon")]
        out[a] = {"status": st if st in ("completed", "abandoned") else f"incomplete_at_T({st})",
                  "detail": last[-1]["detail"] if last else ""}
    return out


def a4_analogue(rec: BurdenRecorder, b: dict, resident, moves: list[dict], T: float) -> dict:
    """A4-like diagnostics on the new event schema (NOT the canonical A4 evaluator, which stays frozen)."""
    last = rec.snaps[-1] if rec.snaps else None
    at_T = {o: int(rec.p.acceptable(o, last["pl"][o], last["ctx"])) for o in rec.w.objects} if last else {}
    access_failures = sum(1 for r in resident.records if r["prim"] == "inspect" and r["category"] == "find")
    return {"mess_s": round(sum(b["off_theta_released_s"].values()), 3), "SR_at_T": at_T,
            "search_inspections": access_failures, "moves_attempted": len(moves),
            "moves_placed": sum(1 for m in moves if m.get("placed"))}


def paired(never: dict, pol: dict) -> dict:
    """Delta E_H on one matched scenario (same intentions sha, same T) + burden difference; requires matching."""
    assert never["intentions_sha"] == pol["intentions_sha"] and never["T_s"] == pol["T_s"], "unmatched pair"
    assert never.get("cleanup_reaction", "search") == pol.get("cleanup_reaction", "search"), "unmatched resident model"
    return {"dE_H_s": round(never["effort"]["C_H_s"] - pol["effort"]["C_H_s"], 3),
            "dM_h": round(never["burden"]["M_h"] - pol["burden"]["M_h"], 6),
            "completion_never": never["completion"], "completion_policy": pol["completion"]}


def horizon_in_progress(resident, T: float) -> dict:
    """Horizon audit (Phase III WP4; reported, NOT in eq. 1 under p2-v1). Convention p2-v1: an action's effect and its
    record occur at its completion; C_H sums completed effort actions with t_end <= T, so the elapsed part of an
    effort action in progress at T is not charged. This reports that part so its size is visible. Proposed (not
    applied) convention p2-v1.1: C_H + elapsed in-progress effort, the effect still at completion."""
    a = resident.pending
    if a is None or a.t_start >= T - 1e-9:
        return {"in_progress": None, "elapsed_effort_uncharged_s": 0.0}
    el = round(max(0.0, min(T, a.t_end) - a.t_start), 3)
    return {"in_progress": {"prim": a.prim, "category": a.category, "obj": a.obj, "t_start": round(a.t_start, 3),
                            "t_end": round(a.t_end, 3), "elapsed_before_T_s": el},
            "elapsed_effort_uncharged_s": el if a.category in EFFORT_CATS else 0.0}

