"""hh2 — W11 Phase II learner-ready household engine (protocol `p2-v1`).

Plan / architecture contract: weeks/W11_*/docs/2026-12-03_phase2_engineering_plan.md. Additive: the frozen G1 / E0 code
(experiments/w11/g1, experiments/w11/e0) is not imported for its behaviour and not edited.

Provenance tags carried by every record: private (household / resident), public (robot observation), robot_self (robot's
own action reports), prior (declared geometry / defaults), truth (simulator; evaluator + privileged diagnostics only).
Tiers: T1-symbolic (SymbolicWorld, declared coverage), T2-embodied (KinDER Shelf3D+, visibility-filtered observation,
privileged planning), T2-prpl (PrplLab3D slice). Time: household clock t [s]; simulated action intervals [s];
computational wall time (logged only).
"""

PROTOCOL = "p2-v1"
PRIVATE, PUBLIC, ROBOT_SELF, PRIOR, TRUTH = "private", "public", "robot_self", "prior", "truth"
RESERVED_EVAL_SEEDS = range(1000, 1100)   # future evaluation partition: never used in this sprint
DEV_SEEDS = range(100, 200)


def check_seed(seed: int) -> int:
    if seed in RESERVED_EVAL_SEEDS:
        raise ValueError(f"seed {seed} is in the reserved future-evaluation partition 1000-1099")
    return seed
