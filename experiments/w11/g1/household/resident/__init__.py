"""Scripted visible resident, five separate responsibilities:

  behavior.py     ResidentBehavior      private intentions (scenario script + duration draws) and decisions
  memory.py       ResidentMemory        last put/seen placement per object; habitual placement = own theta
  observation.py  ResidentObservation   inspects ONLY the placements at the resident's current zone
  executor.py     ResidentExecutor      feasibility + actual outcome; the SOLE object-pose writer
  embodiment.py   HumanEmbodiment       visible proxy pose + held-object attachment (rendering)

None of these modules imports the robot policy, observer, public history or evaluator (test_g1_boundaries).
`Resident` composes them; reactions follow from intentions + actual execution-world state, never from robot-action
correctness labels.
"""

from __future__ import annotations

from .behavior import ResidentBehavior
from .embodiment import HumanEmbodiment
from .executor import ResidentExecutor
from .memory import ResidentMemory
from .observation import ResidentObservation


class Resident:
    def __init__(self, behavior: ResidentBehavior, memory: ResidentMemory, observation: ResidentObservation,
                 executor: ResidentExecutor, embodiment: HumanEmbodiment) -> None:
        self.behavior, self.memory, self.observation = behavior, memory, observation
        self.executor, self.embodiment = executor, embodiment
        self.events: list[dict] = []

    def step(self, t: int) -> dict:
        """One household tick: decide (behavior, from memory + last outcomes) -> execute (executor) -> remember."""
        intent = self.behavior.decide(t, self.memory)
        outcome = self.executor.perform(t, intent)
        self.memory.update(outcome)
        self.behavior.update(outcome)
        rec = {"tick": t, "intent": intent, "outcome": outcome}
        self.events.append(rec)
        return rec
