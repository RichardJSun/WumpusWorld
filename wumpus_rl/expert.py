"""A conservative, percept-only expert for Wumpus World.

The DQN learns by trial and error. This expert instead applies explicit rules:

* a square next to a visited no-breeze square cannot contain a pit;
* a square next to a visited no-stench square cannot contain the Wumpus;
* every breeze/stench/glitter observation constrains where its source can be;
* a square is entered only when every remaining explanation says it is safe;
* the Wumpus is shot only when stench evidence identifies one exact square.

Crucially, this module never reads ``env.pits``, ``env.wumpus``, or
``env.gold``. It sees the same 74-value observation as the neural network.
That makes its actions suitable as supervised training examples.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env import Action

Point = tuple[int, int]


@dataclass(frozen=True)
class ExpertKnowledge:
    """Facts and remaining possibilities derived from percept history."""

    position: Point
    direction: int
    has_gold: bool
    has_arrow: bool
    visited: frozenset[Point]
    possible_pits: frozenset[Point]
    possible_wumpus: frozenset[Point]
    possible_gold: frozenset[Point]
    confirmed_pits: frozenset[Point]
    confirmed_wumpus: Point | None
    confirmed_gold: Point | None
    safe: frozenset[Point]


@dataclass(frozen=True)
class ExpertDecision:
    """One atomic expert choice plus information useful for diagnostics."""

    action: Action | None
    reason: str
    safe_actions: frozenset[Action]
    knowledge: ExpertKnowledge


class NoGuessExpert:
    """Choose safe actions by deduction and heading-aware shortest paths.

    ``decide`` recomputes knowledge and replans after every atomic action. It
    does not blindly finish a cached route, so a newly observed breeze, stench,
    or glitter can immediately change the next decision.
    """

    _DIRECTIONS: tuple[Point, ...] = (
        (0, -1),  # north
        (1, 0),   # east
        (0, 1),   # south
        (-1, 0),  # west
    )

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self.start = (0, size - 1)
        # The environment updates the current square's stench memory
        # immediately after a successful shot, so that old evidence disappears
        # from the next observation. Remembering the uniquely targeted square
        # preserves the valid deduction that it is now traversable.
        self.killed_wumpus: Point | None = None

    def decide(self, observation: np.ndarray) -> ExpertDecision:
        """Return one action, or ``None`` when no safe progress is provable."""

        knowledge = self.infer(observation)
        safe_actions = self._safe_actions(knowledge)

        if knowledge.has_gold:
            plan = self._plan_to_position(
                knowledge.position,
                knowledge.direction,
                self.start,
                set(knowledge.safe),
            )
            return self._decision_from_plan(
                plan,
                "shortest safe return to home",
                safe_actions,
                knowledge,
            )

        # If gold has been logically located and proven safe, collecting it is
        # more useful than exploring or hunting the Wumpus.
        if (
            knowledge.confirmed_gold is not None
            and knowledge.confirmed_gold in knowledge.safe
        ):
            plan = self._plan_to_position(
                knowledge.position,
                knowledge.direction,
                knowledge.confirmed_gold,
                set(knowledge.safe),
            )
            if plan is not None:
                return self._decision_from_plan(
                    plan,
                    "move to uniquely located safe gold",
                    safe_actions,
                    knowledge,
                )

        # Visit the closest provably safe, previously unseen square. The path
        # search counts turns as actions, so equal-length grid paths need not
        # be considered equally efficient.
        frontier = set(knowledge.safe) - set(knowledge.visited)
        frontier_plans: list[tuple[int, int, int, Point, tuple[Action, ...]]] = []
        for target in frontier:
            plan = self._plan_to_position(
                knowledge.position,
                knowledge.direction,
                target,
                set(knowledge.safe),
            )
            if plan is None:
                continue
            information = self._information_score(target, knowledge)
            # Deterministic tie-breaking prevents equivalent observations from
            # receiving contradictory demonstration labels across runs.
            frontier_plans.append(
                (len(plan), -information, target[1], target, plan)
            )

        if frontier_plans:
            _, _, _, target, plan = min(frontier_plans)
            return self._decision_from_plan(
                plan,
                f"explore safe frontier square {target}",
                safe_actions,
                knowledge,
            )

        # Killing a known Wumpus is a last resort used to unlock new territory,
        # not an automatic side quest whenever its location becomes known.
        if knowledge.has_arrow and knowledge.confirmed_wumpus is not None:
            plan = self._plan_to_shot(
                knowledge.position,
                knowledge.direction,
                knowledge.confirmed_wumpus,
                set(knowledge.safe),
            )
            if plan is not None:
                return self._decision_from_plan(
                    plan,
                    "no safe frontier remains; approach and shoot known Wumpus",
                    safe_actions,
                    knowledge,
                )

        return ExpertDecision(
            action=None,
            reason="no provably safe progress action",
            safe_actions=safe_actions,
            knowledge=knowledge,
        )

    def record_action(
        self,
        action: Action,
        decision: ExpertDecision,
    ) -> None:
        """Record state-changing knowledge after an action is actually chosen.

        Keeping this separate from ``decide`` lets the same expert act as a
        safety shield: the neural policy may select a different safe action
        than the expert's preferred one.
        """

        knowledge = decision.knowledge
        if (
            action is Action.SHOOT
            and knowledge.confirmed_wumpus is not None
            and self._forward(knowledge.position, knowledge.direction)
            == knowledge.confirmed_wumpus
        ):
            self.killed_wumpus = knowledge.confirmed_wumpus

    def infer(self, observation: np.ndarray) -> ExpertKnowledge:
        """Convert the observation memory into conservative logical knowledge."""

        expected = 4 * self.size * self.size + 10
        if observation.shape != (expected,):
            raise ValueError(
                f"expected observation shape {(expected,)}, got {observation.shape}"
            )

        cells = {
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
        }
        memory_size = self.size * self.size
        memory = observation[: 4 * memory_size].reshape(
            4, self.size, self.size
        )
        offset = 4 * memory_size
        has_gold = bool(observation[offset] > 0.5)
        has_arrow = bool(observation[offset + 1] > 0.5)
        x = int(round(float(observation[offset + 3]) * (self.size - 1)))
        y = int(round(float(observation[offset + 4]) * (self.size - 1)))
        direction = int(np.argmax(observation[offset + 5 : offset + 9]))

        visited = {
            (point_x, point_y)
            for point_y in range(self.size)
            for point_x in range(self.size)
            if memory[0, point_y, point_x] > 0.5
        }
        observations = {
            point: (
                bool(memory[1, point[1], point[0]] > 0.5),
                bool(memory[2, point[1], point[0]] > 0.5),
                bool(memory[3, point[1], point[0]] > 0.5),
            )
            for point in visited
        }

        known_not_pit = set(visited)
        if self.killed_wumpus is not None:
            known_not_pit.add(self.killed_wumpus)
        possible_pits = cells - known_not_pit
        for point, (has_breeze, _, _) in observations.items():
            if not has_breeze:
                possible_pits.difference_update(self._adjacent(point))

        stench_locations = {
            point for point, (_, has_stench, _) in observations.items()
            if has_stench
        }
        # Retain the historical location calculation after firing. The expert
        # only shoots a uniquely identified adjacent Wumpus, so that square is
        # known to be pit-free and traversable once the arrow is gone.
        possible_wumpus = cells - visited - {self.start}
        if self.killed_wumpus is not None:
            possible_wumpus.discard(self.killed_wumpus)
        for point, (_, has_stench, _) in observations.items():
            adjacent = set(self._adjacent(point))
            if has_stench:
                possible_wumpus.intersection_update(adjacent)
            else:
                possible_wumpus.difference_update(adjacent)

        possible_gold: set[Point] = set()
        if not has_gold:
            possible_gold = cells - visited - {self.start}
            for point, (_, _, has_glitter) in observations.items():
                adjacent = set(self._adjacent(point))
                if has_glitter:
                    possible_gold.intersection_update(adjacent)
                else:
                    possible_gold.difference_update(adjacent)

        confirmed_pits: set[Point] = set()
        confirmed_wumpus: Point | None = self.killed_wumpus
        confirmed_gold: Point | None = None
        if confirmed_wumpus is not None:
            possible_pits.discard(confirmed_wumpus)
            possible_gold.discard(confirmed_wumpus)

        # Cross-hazard deductions can unlock one another, so repeat to a fixed
        # point. A cell cannot simultaneously hold a pit, Wumpus, or gold.
        while True:
            before = (
                frozenset(possible_pits),
                frozenset(possible_wumpus),
                frozenset(possible_gold),
                frozenset(confirmed_pits),
                confirmed_wumpus,
                confirmed_gold,
            )

            possible_wumpus.difference_update(confirmed_pits)
            possible_gold.difference_update(confirmed_pits)

            # At least one actual stench is required before a sole remaining
            # candidate can be called the Wumpus. This supports zero-Wumpus
            # lesson boards without inventing a monster in the last unknown.
            if (
                confirmed_wumpus is None
                and stench_locations
                and len(possible_wumpus) == 1
            ):
                confirmed_wumpus = next(iter(possible_wumpus))
                possible_pits.discard(confirmed_wumpus)
                possible_gold.discard(confirmed_wumpus)

            if len(possible_gold) == 1:
                confirmed_gold = next(iter(possible_gold))
                possible_pits.discard(confirmed_gold)
                possible_wumpus.discard(confirmed_gold)

            for point, (has_breeze, _, _) in observations.items():
                if not has_breeze:
                    continue
                candidates = set(self._adjacent(point)) & possible_pits
                if len(candidates) == 1:
                    confirmed_pits.update(candidates)

            after = (
                frozenset(possible_pits),
                frozenset(possible_wumpus),
                frozenset(possible_gold),
                frozenset(confirmed_pits),
                confirmed_wumpus,
                confirmed_gold,
            )
            if after == before:
                break

        safe = cells - possible_pits
        # Spending the arrow does not prove the Wumpus died. Only a shot that
        # the expert had certified and recorded removes Wumpus danger. This is
        # important during DAgger because the neural policy may waste its arrow.
        if self.killed_wumpus is None:
            safe.difference_update(possible_wumpus)

        return ExpertKnowledge(
            position=(x, y),
            direction=direction,
            has_gold=has_gold,
            has_arrow=has_arrow,
            visited=frozenset(visited),
            possible_pits=frozenset(possible_pits),
            possible_wumpus=frozenset(possible_wumpus),
            possible_gold=frozenset(possible_gold),
            confirmed_pits=frozenset(confirmed_pits),
            confirmed_wumpus=confirmed_wumpus,
            confirmed_gold=confirmed_gold,
            safe=frozenset(safe),
        )

    def _decision_from_plan(
        self,
        plan: tuple[Action, ...] | None,
        reason: str,
        safe_actions: frozenset[Action],
        knowledge: ExpertKnowledge,
    ) -> ExpertDecision:
        if plan:
            action = plan[0]
            return ExpertDecision(action, reason, safe_actions, knowledge)
        return ExpertDecision(
            None,
            f"{reason}, but no action path exists",
            safe_actions,
            knowledge,
        )

    def _plan_to_position(
        self,
        position: Point,
        direction: int,
        target: Point,
        safe: set[Point],
    ) -> tuple[Action, ...] | None:
        return self._shortest_plan(
            position,
            direction,
            safe,
            lambda point, _: point == target,
        )

    def _plan_to_shot(
        self,
        position: Point,
        direction: int,
        target: Point,
        safe: set[Point],
    ) -> tuple[Action, ...] | None:
        approach = self._shortest_plan(
            position,
            direction,
            safe,
            lambda point, heading: self._forward(point, heading) == target,
        )
        if approach is None:
            return None
        return (*approach, Action.SHOOT)

    def _shortest_plan(
        self,
        position: Point,
        direction: int,
        safe: set[Point],
        is_goal: Callable[[Point, int], bool],
    ) -> tuple[Action, ...] | None:
        """BFS over ``(position, heading)`` to minimize primitive actions."""

        start_state = (position, direction)
        queue = deque([(start_state, tuple())])
        seen = {start_state}

        while queue:
            (point, heading), actions = queue.popleft()
            if is_goal(point, heading):
                return actions

            successors = (
                ((point, (heading - 1) % 4), Action.TURN_LEFT),
                ((point, (heading + 1) % 4), Action.TURN_RIGHT),
                ((self._forward(point, heading), heading), Action.FORWARD),
            )
            for next_state, action in successors:
                next_point, _ = next_state
                if action is Action.FORWARD and next_point not in safe:
                    continue
                if next_state not in seen:
                    seen.add(next_state)
                    queue.append((next_state, (*actions, action)))
        return None

    def _safe_actions(self, knowledge: ExpertKnowledge) -> frozenset[Action]:
        actions = {Action.TURN_LEFT, Action.TURN_RIGHT}
        if self._forward(knowledge.position, knowledge.direction) in knowledge.safe:
            actions.add(Action.FORWARD)
        if (
            knowledge.has_arrow
            and knowledge.confirmed_wumpus is not None
            and self._forward(knowledge.position, knowledge.direction)
            == knowledge.confirmed_wumpus
        ):
            actions.add(Action.SHOOT)
        return frozenset(actions)

    def _information_score(
        self,
        point: Point,
        knowledge: ExpertKnowledge,
    ) -> int:
        uncertain = (
            set(knowledge.possible_pits)
            | set(knowledge.possible_wumpus)
            | set(knowledge.possible_gold)
        )
        return len(set(self._adjacent(point)) & uncertain)

    def _forward(self, point: Point, direction: int) -> Point:
        dx, dy = self._DIRECTIONS[direction]
        return point[0] + dx, point[1] + dy

    def _adjacent(self, point: Point) -> tuple[Point, ...]:
        result: list[Point] = []
        for dx, dy in self._DIRECTIONS:
            neighbor = point[0] + dx, point[1] + dy
            if 0 <= neighbor[0] < self.size and 0 <= neighbor[1] < self.size:
                result.append(neighbor)
        return tuple(result)
