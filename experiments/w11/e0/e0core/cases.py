"""E0 case enumeration (DESIGN §1, §3, §4): explicit durations, never drawn. Compat cases reuse the G1 draw.

Activity-relative timeline under Never (u = use ticks, start a0):
  fetch a0 · use a0+1..a0+u · put1 P = a0+u+1
  S-Finish / S-Finish-linger  release r = P
  S-Pause-*                   resume take P+p+1 · use u · put2 r = P+p+u+2
  S-Away-Release              silent release (end_in_place) r = P+s
  cleanup pickup r+c (r+1 if c <= 1) · cleanup put r+c+1
Horizon T = (cleanup put tick of the last activity under Never) + 7.
"""

from __future__ import annotations

FAMILIES = ("S-Finish", "S-Finish-linger", "S-Pause-visible", "S-Pause-away", "S-Away-Release")
G1_SCENARIOS = ("S-Finish", "S-Pause-visible", "S-Pause-away")
PARAM_ORDER = ("p", "s", "c", "l")


def case_name(family: str, params: dict) -> str:
    return ":".join([family] + [f"{k}{params[k]}" for k in PARAM_ORDER if k in params])


def parse_case_name(name: str) -> tuple[str, dict]:
    fam, *ps = name.split(":")
    return fam, {p[0]: int(p[1:]) for p in ps}


def timeline(family: str, params: dict, u: int, a0: int = 0, u2: int | None = None) -> dict:
    """Never-run tick schedule of one activity (resident script only; no robot). u2 defaults to u (E0: u1 = u2)."""
    u2 = u if u2 is None else u2
    P = a0 + u + 1
    c = max(int(params["c"]), 1)
    if family in ("S-Finish", "S-Finish-linger"):
        r, cause = P, "put_release"
    elif family in ("S-Pause-visible", "S-Pause-away"):
        r, cause = P + params["p"] + u2 + 2, "put_release"
    elif family == "S-Away-Release":
        r, cause = P + params["s"], "end_in_place"
    else:
        raise ValueError(family)
    tl = {"fetch": a0, "put1": P, "release": r, "release_cause": cause, "cleanup_pickup": r + c,
          "cleanup_put": r + c + 1}
    if family.startswith("S-Pause"):
        tl.update(pause=[P + 1, P + params["p"]], resume=P + params["p"] + 1)
    if family == "S-Finish-linger":
        tl["linger"] = [P + 1, P + params["l"]]
    if family == "S-Away-Release":
        tl["away"] = [P + 1, r + c - 1]
    return tl


def _activity(aid: str, family: str, params: dict, u: int, a0: int, observation: bool = False) -> dict:
    d = {"u1": u, "u2": u, "c": int(params["c"])}
    d.update({k: int(params[k]) for k in ("p", "s", "l") if k in params})
    return {"id": aid, "family": family, "params": dict(params), "durations": d, "start": a0,
            "observation_phase": observation, "timeline": timeline(family, params, u, a0)}


def grid_names(e0: dict) -> list[str]:
    out = []
    for fam in FAMILIES:
        g = e0["grid"][fam]
        keys = [k for k in PARAM_ORDER if k in g]
        combos = [{}]
        for k in keys:
            combos = [dict(c, **{k: v}) for c in combos for v in g[k]]
        out += [case_name(fam, c) for c in combos]
    return out


def make_case(e0: dict, hh: str, name: str) -> dict:
    fam, params = parse_case_name(name)
    h = e0["households"][hh]
    u = int(e0["resident_e0"]["use_ticks"])
    acts = []
    if int(h["activities"]) == 2:
        oa = h["observation_activity"]
        acts.append(_activity("cube1#1", oa["scenario"], {"c": int(oa["c"])}, u, 0, observation=True))
        start, aid = int(h["intervention_start"]), "cube1#2"
    else:
        start, aid = 0, "cube1#1"
    acts.append(_activity(aid, fam, params, u, start))
    T = acts[-1]["timeline"]["cleanup_put"] + 7
    return {"case_id": f"{hh}:{name}", "kind": "grid", "household": hh, "family": fam, "params": params,
            "activities": acts, "intervention_start": start, "T": T, "env_seed": int(e0["env_seed"]),
            "object": "cube1"}


def make_compat_case(e0: dict, scenario: str, seed: int, d: dict) -> dict:
    """G1 scenario with the g1_v1-drawn durations d = {u1, p, u2, c} (seed), T = 16, household H0 (= G1)."""
    params = {"c": d["c"], **({"p": d["p"]} if scenario.startswith("S-Pause") else {})}
    act = {"id": "cube1#1", "family": scenario, "params": params, "durations": dict(d), "start": 0,
           "observation_phase": False, "timeline": timeline(scenario, params, d["u1"], 0, d["u2"])}
    return {"case_id": f"H0:compat:{scenario}:s{seed}", "kind": "compat", "household": "H0", "family": scenario,
            "params": params, "activities": [act], "g1_seed": seed, "intervention_start": 0,
            "T": int(e0["time"]["compat_ticks"]), "env_seed": seed, "object": "cube1"}


def all_cases(e0: dict) -> list[dict]:
    cases = []
    for hh, h in e0["households"].items():
        names = grid_names(e0) if h["cases"] == "grid" else list(e0["subset8"]["cases"])
        cases += [make_case(e0, hh, n) for n in names]
    return cases
