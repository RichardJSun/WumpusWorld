from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import Any, Iterable, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Action(IntEnum):
    """Action numbers intentionally match Action.Type in the Kotlin simulator."""

    TURN_LEFT = 0
    TURN_RIGHT = 1
    FORWARD = 2
    SHOOT = 3


class WumpusWorldEnv(gym.Env[np.ndarray, int]):
    """A fast, partially observable Wumpus World environment.

    The hidden board is never included in an observation. Position and heading
    are included because the Minecraft agent tracks them and the physical robot
    can estimate them from its encoders.

    In reinforcement-learning terms:

    * observation: what the agent knows now;
    * action: one of four choices made by the agent;
    * reward: the numeric feedback for that choice;
    * terminated: success or death ended the episode;
    * truncated: the time limit ended the episode.

    Gymnasium standardizes that interface; it does not train the network.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    _DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # N, E, S, W

    def __init__(
        self,
        *,
        size: int = 4,
        pit_probability: float = 0.15,
        max_steps: int = 100,
        death_reward: float = -100.0,
        turn_spam_penalty: float = 1.0,
        revisit_move_reward: float = 0.0,
        board: Sequence[str] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if size < 2:
            raise ValueError("size must be at least 2")
        if not 0.0 <= pit_probability < 1.0:
            raise ValueError("pit_probability must be in [0, 1)")
        if death_reward > 0.0:
            raise ValueError("death_reward must be non-positive")
        if turn_spam_penalty < 0.0:
            raise ValueError("turn_spam_penalty must be non-negative")
        if not -1.0 <= revisit_move_reward <= 0.0:
            raise ValueError("revisit_move_reward must be between -1 and 0")
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or 'ansi'")

        self.size = size
        self.pit_probability = pit_probability
        self.max_steps = max_steps
        self.death_reward = death_reward
        self.turn_spam_penalty = turn_spam_penalty
        self.revisit_move_reward = revisit_move_reward
        self.fixed_board = tuple(board) if board is not None else None
        self.render_mode = render_mode

        # The observation contains only information the agent could know:
        #
        #   4 x 4 x 4 = 64 values: visited/breeze/stench/glitter memory maps
        #               3 values: has_gold, has_arrow, bump
        #               2 values: normalized x/y position
        #               4 values: one-hot N/E/S/W heading
        #               1 value:  normalized consecutive-turn streak
        #              ------------------------------------
        #              74 total inputs to the neural network
        #
        # It deliberately excludes the true pit, Wumpus, and gold locations.
        observation_size = 4 * self.size * self.size + 10
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=(observation_size,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(Action))

        self.start = (0, self.size - 1)
        self.position = self.start
        self.direction = 0
        self.wumpus: tuple[int, int] | None = (0, 0)
        self.gold = (0, 0)
        self.pits: frozenset[tuple[int, int]] = frozenset()
        self.has_gold = False
        self.has_arrow = True
        self.wumpus_alive = self.wumpus is not None
        self.steps = 0
        self.bump = False
        self.turn_streak = 0
        self.memory = np.zeros((4, self.size, self.size), dtype=np.float32)

        if self.fixed_board is not None:
            self._validate_fixed_board(self.fixed_board)
            self._load_fixed_board(self.fixed_board)
            if not self.has_no_guess_solution():
                raise ValueError(
                    "fixed board has no certifiable no-guess solution"
                )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # Gymnasium's base reset creates self.np_random. Supplying the same seed
        # lets an experiment reproduce the same board.
        super().reset(seed=seed)
        self.action_space.seed(seed)

        # A fixed board is useful for checking whether the learner can overfit
        # one easy problem. Random boards test generalization.
        if self.fixed_board is None:
            self._generate_solvable_board()
        else:
            self._load_fixed_board(self.fixed_board)

        self.position = self.start
        self.direction = 0
        self.has_gold = False
        self.has_arrow = True
        self.wumpus_alive = self.wumpus is not None
        self.steps = 0
        self.bump = False
        self.turn_streak = 0
        self.memory.fill(0.0)
        self._record_percepts()
        return self._observation(), {"is_success": False}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one action and return Gymnasium's five step results."""

        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")

        # Every action costs one point, encouraging shorter solutions.
        self.steps += 1
        self.bump = False
        reward = -1.0
        terminated = False
        success = False

        chosen = Action(action)
        if chosen in (Action.TURN_LEFT, Action.TURN_RIGHT):
            self.turn_streak += 1
            # Any desired heading can be reached in at most two 90-degree
            # turns. A third consecutive turn is therefore redundant spinning.
            if self.turn_streak > 2:
                reward -= self.turn_spam_penalty

        if chosen is Action.TURN_LEFT:
            self.direction = (self.direction - 1) % 4
        elif chosen is Action.TURN_RIGHT:
            self.direction = (self.direction + 1) % 4
        elif chosen is Action.SHOOT:
            # The Minecraft simulator shoots only into the adjacent square, so
            # this environment uses the same rule rather than an infinite ray.
            reward -= 4.0
            if self.has_arrow:
                self.has_arrow = False
                target = self._forward_position()
                if self.wumpus_alive and target == self.wumpus:
                    self.wumpus_alive = False
                    # Killing the Wumpus helps exploration before gold. After
                    # gold it is an unnecessary detour, so it earns no bonus.
                    if not self.has_gold:
                        reward += 15.0
        else:
            # FORWARD is the only action that changes grid position.
            target = self._forward_position()
            if not self._in_bounds(target):
                self.bump = True
                reward -= 2.0
            else:
                # Only actual movement clears the accumulated turning streak.
                # A forward action into a wall cannot be used to evade it.
                self.turn_streak = 0
                first_visit = self.memory[0, target[1], target[0]] == 0.0
                self.position = target

                # Death and gold collection are automatic in the current Kotlin
                # simulator, so there is no separate GRAB action.
                if self.position in self.pits or (
                    self.wumpus_alive and self.position == self.wumpus
                ):
                    # This is the reward for the terminal transition, not the
                    # accumulated episode return. Earlier rewards remain in
                    # the episode total maintained by the training loop.
                    reward = self.death_reward
                    terminated = True
                elif not self.has_gold and self.position == self.gold:
                    self.has_gold = True
                    reward += 20.0
                elif first_visit and not self.has_gold:
                    # Exploration is useful only while searching for gold.
                    # Once carrying it, new squares are detours and receive no
                    # bonus; the per-action cost favors the fastest trip home.
                    reward += 2.0
                elif not first_visit:
                    # Backtracking through a proven-safe square is sometimes
                    # necessary. Replace the base -1 action cost with the
                    # configured non-positive revisit reward. Keeping it at or
                    # below zero prevents a positive-reward movement loop.
                    reward += 1.0 + self.revisit_move_reward

        # Returning home matters only after the agent has collected the gold.
        if not terminated and self.has_gold and self.position == self.start:
            reward += 100.0
            terminated = True
            success = True

        # Time-limit endings are reported separately from true terminal events.
        truncated = not terminated and self.steps >= self.max_steps
        self._record_percepts()
        return self._observation(), reward, terminated, truncated, {
            "is_success": success,
            "steps": self.steps,
            "turn_streak": self.turn_streak,
        }

    def render(self) -> str:
        rows: list[str] = []
        direction_glyphs = "^>v<"
        for y in range(self.size):
            cells: list[str] = []
            for x in range(self.size):
                point = (x, y)
                if point == self.position:
                    value = direction_glyphs[self.direction]
                elif point == self.start:
                    value = "H"
                elif point in self.pits:
                    value = "P"
                elif point == self.wumpus and self.wumpus_alive:
                    value = "W"
                elif point == self.gold and not self.has_gold:
                    value = "G"
                else:
                    value = "."
                cells.append(value)
            rows.append(" ".join(cells))
        return "\n".join(rows)

    def _observation(self) -> np.ndarray:
        """Flatten the agent's memory and current internal state for the MLP."""

        heading = [0.0] * 4
        heading[self.direction] = 1.0
        scale = float(self.size - 1)
        return np.asarray(
            [
                *self.memory.reshape(-1),
                float(self.has_gold),
                float(self.has_arrow),
                float(self.bump),
                self.position[0] / scale,
                self.position[1] / scale,
                *heading,
                min(self.turn_streak / 3.0, 1.0),
            ],
            dtype=np.float32,
        )

    def _record_percepts(self) -> None:
        """Write the current local signals into the agent's memory map.

        The environment maintains this memory instead of using an LSTM. That
        makes the initial DQN easier to inspect while still preventing access to
        the hidden board. A recurrent-network experiment could instead receive
        only the current percept and learn its own internal memory.
        """

        x, y = self.position
        adjacent = set(self._adjacent(self.position))
        self.memory[0, y, x] = 1.0
        self.memory[1, y, x] = float(bool(adjacent.intersection(self.pits)))
        self.memory[2, y, x] = float(
            self.wumpus_alive and self.wumpus in adjacent
        )
        # The Kotlin simulator currently signals gold from an adjacent square.
        self.memory[3, y, x] = float(not self.has_gold and self.gold in adjacent)

    def _generate_solvable_board(self) -> None:
        """Sample a board whose solution never requires a dangerous guess.

        A "quiet" square has neither a breeze nor a stench. Every neighbor of a
        quiet square is therefore logically known to be safe. Home and gold
        must be connected entirely through quiet squares.
        """

        cells = [
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
            if (x, y) != self.start
        ]
        for _ in range(10_000):
            wumpus_index = int(self.np_random.integers(len(cells)))
            wumpus = cells[wumpus_index]
            pits = frozenset(
                cell
                for cell in cells
                if cell != wumpus and self.np_random.random() < self.pit_probability
            )
            hazards = pits | {wumpus}
            quiet_component = self._quiet_component(self.start, hazards)
            # Sorting keeps seed-based board generation reproducible across
            # runs instead of depending on set iteration order.
            possible_gold_cells = sorted(quiet_component - {self.start})
            if possible_gold_cells:
                self.wumpus = wumpus
                self.pits = pits
                self.gold = possible_gold_cells[
                    int(self.np_random.integers(len(possible_gold_cells)))
                ]
                return
        raise RuntimeError("could not generate a board with a no-guess safe path")

    def has_guaranteed_safe_path(self) -> bool:
        """Whether home and gold are connected by no-breeze/no-stench squares.

        This proves that a cautious agent can reach the gold and return without
        entering an unverified square. Unsafe actions remain available, so it
        does not force a learned policy to behave cautiously.
        """

        hazards = set(self.pits)
        if self.wumpus_alive and self.wumpus is not None:
            hazards.add(self.wumpus)
        return self.gold in self._quiet_component(self.start, hazards)

    def has_no_guess_solution(self) -> bool:
        """Whether conservative percept logic can safely reach gold and return.

        This checker models an ideal cautious explorer, not the learned DQN:

        * no breeze proves every adjacent square is pit-free;
        * a breeze with one remaining candidate identifies a pit;
        * no stench proves every adjacent square is Wumpus-free;
        * all stench observations narrow the single Wumpus location;
        * glitter observations narrow the single gold location;
        * a uniquely located adjacent Wumpus can be shot safely;
        * only squares proven free of both dangers may be entered.

        Because every entered square remains connected to home through proven
        safe squares, reaching gold also guarantees a safe return route.
        """

        cells = {
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
        }
        known_not_pit = {self.start}
        known_pits: set[tuple[int, int]] = set()
        visited: set[tuple[int, int]] = set()
        observations: dict[tuple[int, int], tuple[bool, bool, bool]] = {}
        wumpus_alive = self.wumpus is not None
        confirmed_wumpus: tuple[int, int] | None = None
        confirmed_gold: tuple[int, int] | None = None

        while True:
            # Repeatedly apply deductions because finding a pit can identify
            # the gold, which can then eliminate a Wumpus candidate, and so on.
            while True:
                before = (
                    frozenset(known_not_pit),
                    frozenset(known_pits),
                    confirmed_wumpus,
                    confirmed_gold,
                )

                possible_gold = cells - visited - known_pits - {self.start}
                if confirmed_wumpus is not None:
                    possible_gold.discard(confirmed_wumpus)
                for location, (_, _, has_glitter) in observations.items():
                    adjacent = set(self._adjacent(location))
                    if has_glitter:
                        possible_gold.intersection_update(adjacent)
                    else:
                        possible_gold.difference_update(adjacent)
                if len(possible_gold) == 1:
                    confirmed_gold = next(iter(possible_gold))
                    known_not_pit.add(confirmed_gold)

                possible_wumpus = set()
                if wumpus_alive:
                    possible_wumpus = (
                        cells - visited - known_pits - {self.start}
                    )
                    if confirmed_gold is not None:
                        possible_wumpus.discard(confirmed_gold)
                    for location, (_, has_stench, _) in observations.items():
                        adjacent = set(self._adjacent(location))
                        if has_stench:
                            possible_wumpus.intersection_update(adjacent)
                        else:
                            possible_wumpus.difference_update(adjacent)
                    if len(possible_wumpus) == 1:
                        confirmed_wumpus = next(iter(possible_wumpus))
                        # Wumpus and pit are mutually exclusive.
                        known_not_pit.add(confirmed_wumpus)

                possible_pits = cells - known_not_pit
                for location, (has_breeze, _, _) in observations.items():
                    if not has_breeze:
                        continue
                    candidates = set(self._adjacent(location)) & possible_pits
                    if len(candidates) == 1:
                        known_pits.update(candidates)

                after = (
                    frozenset(known_not_pit),
                    frozenset(known_pits),
                    confirmed_wumpus,
                    confirmed_gold,
                )
                if after == before:
                    break

            certified_safe = known_not_pit - possible_wumpus
            reachable_safe = self._reachable_through(self.start, certified_safe)
            newly_reachable = reachable_safe - visited

            if newly_reachable:
                for location in newly_reachable:
                    visited.add(location)
                    known_not_pit.add(location)
                    adjacent = set(self._adjacent(location))
                    has_breeze = bool(adjacent.intersection(self.pits))
                    has_stench = wumpus_alive and self.wumpus in adjacent
                    has_glitter = self.gold in adjacent
                    observations[location] = (
                        has_breeze,
                        has_stench,
                        has_glitter,
                    )
                    if not has_breeze:
                        known_not_pit.update(adjacent)

                if self.gold in visited:
                    return True
                continue

            # With exactly one possible adjacent Wumpus, shooting is a logical
            # deduction rather than a guess. A Wumpus square cannot also be a
            # pit, so it becomes safe after the shot.
            if wumpus_alive and len(possible_wumpus) == 1:
                confirmed_wumpus = next(iter(possible_wumpus))
                if any(
                    confirmed_wumpus in set(self._adjacent(location))
                    for location in visited
                ):
                    wumpus_alive = False
                    known_not_pit.add(confirmed_wumpus)
                    continue

            return False

    def _reachable_through(
        self,
        start: tuple[int, int],
        allowed: set[tuple[int, int]],
    ) -> set[tuple[int, int]]:
        """Return the connected component of ``start`` inside ``allowed``."""

        if start not in allowed:
            return set()
        queue = deque([start])
        seen = {start}
        while queue:
            current = queue.popleft()
            for neighbor in self._adjacent(current):
                if neighbor in allowed and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        return seen

    def _quiet_component(
        self,
        start: tuple[int, int],
        hazards: Iterable[tuple[int, int]],
    ) -> set[tuple[int, int]]:
        """Return quiet squares reachable from ``start`` through quiet squares."""

        hazard_set = set(hazards)
        if not self._is_quiet(start, hazard_set):
            return set()

        queue = deque([start])
        seen = {start}
        while queue:
            current = queue.popleft()
            for neighbor in self._adjacent(current):
                if neighbor not in seen and self._is_quiet(neighbor, hazard_set):
                    seen.add(neighbor)
                    queue.append(neighbor)
        return seen

    def _is_quiet(
        self,
        point: tuple[int, int],
        hazards: set[tuple[int, int]],
    ) -> bool:
        """A quiet square is safe and has no cardinally adjacent hazard."""

        return point not in hazards and not hazards.intersection(
            self._adjacent(point)
        )

    def _validate_fixed_board(self, board: Sequence[str]) -> None:
        if len(board) != self.size or any(len(row) != self.size for row in board):
            raise ValueError(f"board must be {self.size}x{self.size}")
        allowed = set("EWPGH.")
        if any(set(row) - allowed for row in board):
            raise ValueError("board may contain only E, W, P, G, H, and .")
        if sum(row.count("W") for row in board) > 1:
            raise ValueError("board may contain at most one W")
        for symbol in "G":
            if sum(row.count(symbol) for row in board) != 1:
                raise ValueError(f"board must contain exactly one {symbol}")
        if sum(row.count("H") for row in board) > 1:
            raise ValueError("board may contain at most one H")

    def _load_fixed_board(self, board: Sequence[str]) -> None:
        positions: dict[str, list[tuple[int, int]]] = {}
        for y, row in enumerate(board):
            for x, symbol in enumerate(row):
                positions.setdefault(symbol, []).append((x, y))
        self.start = positions.get("H", [(0, self.size - 1)])[0]
        self.wumpus = positions.get("W", [None])[0]
        self.gold = positions["G"][0]
        self.pits = frozenset(positions.get("P", []))

    def _forward_position(self) -> tuple[int, int]:
        dx, dy = self._DIRECTIONS[self.direction]
        return self.position[0] + dx, self.position[1] + dy

    def _adjacent(self, point: tuple[int, int]) -> Iterable[tuple[int, int]]:
        for dx, dy in self._DIRECTIONS:
            neighbor = point[0] + dx, point[1] + dy
            if self._in_bounds(neighbor):
                yield neighbor

    def _in_bounds(self, point: tuple[int, int]) -> bool:
        return 0 <= point[0] < self.size and 0 <= point[1] < self.size

    def has_physical_path_without_shooting(self) -> bool:
        """Whether gold is reachable while treating pits and Wumpus as walls."""

        blocked = set(self.pits)
        if self.wumpus is not None:
            blocked.add(self.wumpus)
        allowed = {
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
        } - blocked
        return self.gold in self._reachable_through(self.start, allowed)
