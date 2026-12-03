"""HouseholdPolicy (component 11): canonical WAIT / MOVE(o, l) only. Inputs: PublicHistory (+ HouseholdBelief built
from it) + the declared robot capability list + the declared default WHERE. Never theta, profiles or intentions.

Baselines (standing references, not contenders for a method claim):
  Never        always WAIT (passive-robot reference pi_0 for Delta E_H)
  Immediate    MOVE the first object seen on a robot-pickable source as soon as it is seen
  WaitK        MOVE it once the resident has not been detected at the workspace zone for k consecutive epochs
  BeliefRef    reference accumulator: WHEN from P(return | elapsed) when evidence exists (else WaitK default), WHERE
               from observed non-robot resting destinations when evidence exists (else default WHERE)
  OracleRelease  PRIVILEGED DIAGNOSTIC (tier label `privileged_oracle`): reads the resident's private g_t and Theta_h.
               Never part of the ordinary pipeline; used only as an upper reference in demonstrations.
Interaction interface (D6): `Interaction` declares INFORM / ASK as interface-level capabilities; no policy here emits
them, and the episode loop only executes WAIT / MOVE.
"""

from __future__ import annotations

from dataclasses import dataclass

WORKSPACE, WORKSPACE_ZONE = "WORKTOP", "DESK"


@dataclass(frozen=True)
class Interaction:
    """D6 interface placeholder. kind in {INFORM, ASK}; not an ordinary policy action this sprint."""
    kind: str
    obj: str
    payload: dict


class Policy:
    name = "base"
    tier = "public"

    def __init__(self, destinations: list[str], default_where: str, k: int = 5, p_thresh: float = 0.25,
                 workspace: str = WORKSPACE, workspace_zone: str = WORKSPACE_ZONE) -> None:
        self.dest, self.default_where, self.k, self.p_thresh = list(destinations), default_where, int(k), p_thresh
        self.ws, self.wz = workspace, workspace_zone

    def act(self, history, belief=None) -> dict:
        raise NotImplementedError

    def candidates(self, entry: dict) -> list[str]:
        return [o for o, at in sorted(entry["obs"]["objects"].items()) if at == self.ws]

    def _absent_for(self, history) -> int:
        n = 0
        for e in reversed(history.entries):
            if e["obs"]["human"].get(self.wz) == "detected":
                break
            n += 1
        return n

    def _move(self, o, d, why, history=None) -> dict:
        """Robot-side refusal memory (own reports only): a destination whose MOVE of o was refused or failed earlier in
        this episode is not retried; the next declared destination is used, else WAIT."""
        if history is not None:
            bad = {(e["robot"]["target"], e["robot"]["dest"]) for e in history.entries
                   if e["robot"]["action"] == "MOVE" and not (e["robot"].get("report") or {}).get("placed")}
            order = [d] + [x for x in self.dest if x != d]
            ok = [x for x in order if (o, x) not in bad]
            if not ok:
                return {"action": "WAIT", "why": f"all destinations failed for {o}"}
            if ok[0] != d:
                why += f"; {d} failed before -> {ok[0]}"
            d = ok[0]
        return {"action": "MOVE", "target": o, "dest": d, "why": why}


class Never(Policy):
    name = "Never"

    def act(self, history, belief=None) -> dict:
        return {"action": "WAIT", "why": "never"}


class Immediate(Policy):
    name = "Immediate"

    def act(self, history, belief=None) -> dict:
        c = self.candidates(history.entries[-1])
        return self._move(c[0], self.default_where, "seen on workspace", history) if c else {"action": "WAIT", "why": "none"}


class WaitK(Policy):
    name = "WaitK"

    def act(self, history, belief=None) -> dict:
        c = self.candidates(history.entries[-1])
        if not c:
            return {"action": "WAIT", "why": "none"}
        a = self._absent_for(history)
        if a < self.k:
            return {"action": "WAIT", "why": f"resident absent {a}/{self.k} epochs"}
        return self._move(c[0], self.default_where, f"resident absent {a} epochs", history)


class BeliefRef(Policy):
    """Reference accumulator policy (NOT a proposed method). Optional observe-first schedule: WAIT during the first
    `observe_episodes` episodes of a household (evidence is otherwise censored by the robot's own MOVEs), then act.
    WHEN: pooled household P(return | elapsed absence) < p_thresh with n >= 2 samples, else the WaitK default.
    WHERE: most frequent non-robot resting destination of that object among robot destinations, else default."""
    name = "BeliefRef"
    observe_episodes = 0

    def act(self, history, belief=None) -> dict:
        e = history.entries[-1]
        c = self.candidates(e)
        if belief is not None and len(belief.episodes_seen) <= self.observe_episodes:
            return {"action": "WAIT", "why": f"observe-first episode {len(belief.episodes_seen)}/{self.observe_episodes}"}
        if not c:
            return {"action": "WAIT", "why": "none"}
        if e["obs"]["human"].get(self.wz) == "detected":
            return {"action": "WAIT", "why": "resident at workspace"}
        t = e["t"]
        for o in c:
            t_open = belief.open.get(o) if belief else None
            elapsed = (t - t_open) if t_open is not None else 0.0
            p, n = belief.p_return(None, elapsed) if belief else (None, 0)
            if p is None or n < 2:
                if self._absent_for(history) < self.k:
                    continue
                why = f"no WHEN evidence (n={n}): default wait {self.k} epochs"
            elif p >= self.p_thresh:
                continue
            else:
                why = f"P(return | {elapsed:.0f}s) = {p:.2f} < {self.p_thresh} (n={n})"
            w, nw = belief.where_estimate(o, self.dest) if belief else (None, 0)
            dest = w or self.default_where
            return self._move(o, dest, why + (f"; WHERE {dest} from {nw} obs" if w else f"; default WHERE {dest}"),
                              history)
        return {"action": "WAIT", "why": "evidence says the resident may still return"}


class BeliefRefObserveFirst(BeliefRef):
    name = "BeliefRef-observe2"
    observe_episodes = 2


class OracleRelease(Policy):
    """PRIVILEGED DIAGNOSTIC: reads resident private state through an explicit handle."""
    name = "OracleRelease"
    tier = "privileged_oracle"

    def __init__(self, *a, resident=None, profile=None, **kw) -> None:
        super().__init__(*a, **kw)
        self.resident, self.profile = resident, profile

    def act(self, history, belief=None) -> dict:
        for o in self.candidates(history.entries[-1]):
            if self.resident.g(o):
                acc = [d for d in self.dest if self.profile.acceptable(o, d)]
                return self._move(o, acc[0] if acc else self.default_where, "privileged: released", history)
        return {"action": "WAIT", "why": "privileged: nothing released"}


class OracleReleaseCapable(OracleRelease):
    """PRIVILEGED DIAGNOSTIC, capability-aware (Ruby go 2026-12-03): OracleRelease restricted to MOVEs the robot can
    complete acceptably -- a released object is moved only if one of the robot's destinations is acceptable for it;
    otherwise the oracle leaves it (e.g. bowl: theta {L2}, robot destinations {L4, L3}). Separates WHEN-correct
    interventions from capability-infeasible ones; OracleRelease itself is unchanged (frozen G4 rows)."""
    name = "OracleRelease-capable"

    def act(self, history, belief=None) -> dict:
        for o in self.candidates(history.entries[-1]):
            if self.resident.g(o):
                acc = [d for d in self.dest if self.profile.acceptable(o, d)]
                if acc:
                    return self._move(o, acc[0], "privileged: released, acceptable destination", history)
        return {"action": "WAIT", "why": "privileged: nothing released with an acceptable robot destination"}


class ProbeMove(Policy):
    """DESIGN PROBE, not a contender (tier `probe`): the experimenter names ONE object; the robot MOVEs it to the
    default WHERE once it is seen on the workspace and the resident has been absent from the workspace zone for k
    epochs (public history only). Used to show the SAME physical MOVE under different futures."""
    name = "ProbeMove"
    tier = "probe(experimenter-chosen object; public trigger)"
    target = "spice"

    def act(self, history, belief=None) -> dict:
        done = any(e["robot"]["action"] == "MOVE" for e in history.entries[:-1])
        c = self.candidates(history.entries[-1])
        if done or self.target not in c or self._absent_for(history) < self.k:
            return {"action": "WAIT", "why": "probe waiting"}
        return self._move(self.target, self.default_where, f"probe: resident absent {self._absent_for(history)} epochs",
                          history)


POLICIES = {p.name: p for p in (Never, Immediate, WaitK, BeliefRef, BeliefRefObserveFirst, OracleRelease,
                                 OracleReleaseCapable, ProbeMove)}
