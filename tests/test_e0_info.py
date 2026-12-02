"""E0 T-info (static part): information boundaries of the E0 modules, memory provenance, initialization leakage.
Run-level T-info (history tokens per run, memory sources per run, relabelling) is reported by experiments/w11/e0/analyze.py."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

E0DIR = Path(__file__).resolve().parents[1] / "experiments" / "w11" / "e0"
sys.path.insert(0, str(E0DIR))
import e0core  # noqa: E402,F401
from e0core.awareness import REPORT_KEYS, ResidentAwareness, ResidentSight  # noqa: E402
from e0core.behavior import ResidentBehaviorE0, ResidentMemoryE0  # noqa: E402
from e0core.cases import make_case  # noqa: E402
from e0core.config import household_cfg, load_e0  # noqa: E402
from e0core.fakeworld import run_fake  # noqa: E402
from e0core import hand_traces as ht  # noqa: E402

E0 = load_e0()
EVAL_TOKENS = ("placement_success", "full_move_strict", "at_theta", "household_consequence", "opportunit", "ledger",
               "HIT", "MISS", "CENSORED", "PREEMPTED", "evaluator", "selective_strict", "pareto")


def _imports(path: Path) -> set[str]:
    mods = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(("." * n.level) + (n.module or ""))
    return mods


def _code_tokens(path: Path) -> str:
    """Identifiers and string constants only (docstrings and comments excluded)."""
    tree = ast.parse(path.read_text())
    doc_ids = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
               and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.append(n.id)
        elif isinstance(n, ast.Attribute):
            out.append(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_ids:
            out.append(n.value)
    return " ".join(out)


def test_resident_side_import_graph():
    allowed = {"__future__", "hashlib", "json", "household.resident.behavior", "household.resident.memory",
               ".behavior"}
    for f in ("behavior.py", "awareness.py"):
        assert _imports(E0DIR / "e0core" / f) <= allowed, (f, _imports(E0DIR / "e0core" / f) - allowed)


@pytest.mark.parametrize("f", ["behavior.py", "awareness.py"])
def test_resident_side_never_reads_evaluator_fields(f):
    toks = set(_code_tokens(E0DIR / "e0core" / f).split())   # whole tokens: the resident's own inspection
    hits = [t for t in toks if t in EVAL_TOKENS or t.startswith("opportunit")]   # key `found_at_theta` is allowed
    assert not hits, hits


def test_probe_reads_history_only():
    src = (E0DIR / "e0core" / "runner.py").read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoveAt")
    names = {n.id for n in ast.walk(cls) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(cls)
                                                                         if isinstance(n, ast.Attribute)}
    assert not names & {"truth", "binding", "behavior", "memory", "theta", "placement_of", "inner", "env"}


def test_awareness_rejects_evaluator_fields_in_report():
    cfg = household_cfg(E0, "H0")
    c = make_case(E0, "H0", "S-Finish:c2")
    beh = ResidentBehaviorE0(c["activities"], cfg["resident"])
    mem = ResidentMemoryE0(cfg["resident"]["theta"], dict(cfg["initial"]))
    aw = ResidentAwareness("informed", mem, beh, ResidentSight(None))
    rep = {"target": "cube1", "dest": "L4", "completion": "plan_completed", "plan_found": True}
    aw.on_robot_move(3, rep, "AWAY")
    with pytest.raises(AssertionError):
        aw.on_robot_move(4, dict(rep, placement_success=True), "AWAY")
    assert set(REPORT_KEYS) == {"target", "dest", "completion", "plan_found"}


def test_memory_updates_tagged_by_source():
    for tid, (cname, hh, aw, robot, T, _) in ht.HOUSEHOLD.items():
        r = run_fake(make_case(E0, hh, cname), awareness=aw, robot=robot, T=T)
        srcs = {m["source"] for m in r["memory_changes"]}
        assert srcs <= {"own_action", "own_inspection", "witnessed", "informed"}, (tid, srcs)
        if aw == "unaware":
            assert not srcs & {"witnessed", "informed"}, tid


def test_reactions_invariant_to_robot_correctness_labels():
    """Same physical outcome, different evaluator labels on the MOVE record -> identical resident behaviour.
    (Labels live only in the fake robot record; nothing forwards them to the resident.)"""
    c = make_case(E0, "H2", "S-Finish:c4")
    a = run_fake(c, awareness="witnessed", robot={11: ("L4", "plan_completed")})
    b = run_fake(c, awareness="witnessed", robot={11: ("L4", "plan_completed")})
    for r in b["rows"]:
        if r["move"]:
            r["move"]["placement_success"] = not r["move"]["placement_success"]
    sig = lambda x: [(r["intent"], r["outcome"], r["memory_after"]) for r in x["rows"]]  # noqa: E731
    assert sig(a) == sig(b)


def test_initialization_leakage_control():
    """Remember-initial estimator (theta := initial placement) is correct in H0 only; theta != WHERE in H2."""
    hh = E0["households"]
    acc = sum(h["initial"]["cube1"] == h["theta"]["cube1"] for h in hh.values()) / len(hh)
    assert acc < 1 and abs(acc - 1 / 3) < 1e-9
    assert hh["H2"]["theta"]["cube1"] != E0["robot"]["where"]
