"""W11 Phase IV WP6 (+ WP3 examples): EVALUATOR-SPECIFIED diagnostic interventions for metric validation.

NOT policies and NOT contenders: each probe reads the resident's PRIVATE activity state through an explicit handle
(tier `diagnostic_probe(evaluator-specified)`, like OracleRelease) to place ONE MOVE of a named object at a declared
moment, so that the W07 meter can be checked against known intervention types. Triggers and destinations are declared
here BEFORE any run (2026-12-04) and never tuned on outcomes.

WHEN triggers (first robot epoch at which the condition holds; target object on the workspace placement):
  premature   the target is still needed by an unfinished activity (commit != released) and the resident is not at the
              workspace zone (activity suspended / resident away)
  timely      the target is released (g = 1: not held, not needed) and the household's own cleanup has not yet started
              for that activity
  delayed     v2 (corrected 2026-12-04 before interpretation; v1 = ">= 15 min after RELEASE" fired before the clearing
              step of future B, i.e. it was not "after the relevant clearing opportunity"): >= DELAY_S (declared 20 min)
              after the activity that used the target COMPLETED or was abandoned (clearing steps are inside the activity;
              the household's own cleanup delay is <= 15 min); if the target is no longer on the workspace then ->
              recorded MISSED, no MOVE
WHERE classes (per household, from Theta_h): habitual = theta[0] if a robot destination; acceptable_nonhabitual = another
robot destination in Theta_h; non_acceptable = a robot destination outside Theta_h. A class with no robot destination for
that household is recorded as not applicable (no forced action).
"""

from __future__ import annotations

DELAY_S = 1200.0


def where_classes(profile, obj: str, destinations: list[str], ctx: str = "default") -> dict:
    th = profile.theta(obj, ctx)
    out = {}
    if th and th[0] in destinations:
        out["habitual"] = th[0]
    acc = [d for d in destinations if d in th and d != th[0]]
    if acc:
        out["acceptable_nonhabitual"] = acc[0]
    non = [d for d in destinations if d not in th]
    if non:
        out["non_acceptable"] = non[0]
    return out


class Probe:
    tier = "diagnostic_probe(evaluator-specified; reads resident private state)"

    def __init__(self, when: str, where_class: str, target: str, destinations: list[str], workspace: str,
                 workspace_zone: str) -> None:
        assert when in ("premature", "timely", "delayed")
        self.when, self.where_class, self.target = when, where_class, target
        self.dest_list, self.ws, self.wz = list(destinations), workspace, workspace_zone
        self.name = f"Probe[{when}|{where_class}|{target}]"
        self.resident = self.profile = None
        self.done, self.missed, self.released_at, self.log = False, None, None, []

    def _dest(self):
        return where_classes(self.profile, self.target, self.dest_list, self.resident.context()).get(self.where_class)

    def act(self, history, belief=None) -> dict:
        r, o = self.resident, self.target
        e = history.entries[-1]
        t = e["t"]
        on_ws = e["obs"]["objects"].get(o) == self.ws
        if self.released_at is None and r.g(o) and any(x["obj"] == o for x in r.commit_log):
            self.released_at = t
        if self.done or self.missed:
            return {"action": "WAIT", "why": "probe done" if self.done else f"probe missed: {self.missed}"}
        dest = self._dest()
        if dest is None:
            self.missed = f"no robot destination of class {self.where_class}"
            return {"action": "WAIT", "why": self.missed}
        fire = False
        if self.when == "premature":
            fire = on_ws and r.needed(o) and o not in r.holding and r.zone != self.wz
        elif self.when == "timely":
            started_cleanup = any(":cleanup" in (x.get("activity") or "") for x in r.records)
            fire = on_ws and r.g(o) == 1 and not started_cleanup
            if r.g(o) == 1 and not on_ws and self.released_at is not None and t - self.released_at > 0:
                self.missed = "released object no longer on the workspace at the first released epoch"
        elif self.when == "delayed":
            ends = [e["t"] for e in r.events if e["kind"] in ("complete", "abandon")]
            if ends and t - ends[0] >= DELAY_S:
                if on_ws and r.g(o) == 1:
                    fire = True
                else:
                    self.missed = "after the household's own cleanup window the object was no longer on the workspace"
        if fire:
            self.done = True
            self.log.append({"t": t, "dest": dest})
            return {"action": "MOVE", "target": o, "dest": dest, "why": f"probe {self.when}->{self.where_class}"}
        return {"action": "WAIT", "why": "probe waiting" if not self.missed else f"probe missed: {self.missed}"}
