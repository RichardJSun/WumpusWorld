"""Generate and store expert demonstration transitions.

One row contains exactly what DQN normally learns from:

    observation, action, reward, next_observation, done

It additionally stores a mask of every action the expert considers physically
safe. The chosen action is the expert's preferred progress action; the mask can
later prevent an exploratory policy from walking into an unverified square.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dqn import ReplayBuffer
from .env import Action, WumpusWorldEnv
from .expert import NoGuessExpert
from .scenarios import ALL_LESSON_BOARDS, Board


# This mirrors the original simulator resource without modifying that board.
# Including it periodically teaches the demonstration dataset the longer
# infer-shoot-cross-backtrack sequence that random quiet-path boards do not use.
HARD1_BOARD: Board = (
    "PPGE",
    "PPEE",
    "EPEE",
    "HEWE",
)


@dataclass(frozen=True)
class DemonstrationDataset:
    """Dense NumPy arrays containing successful expert experience."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    dones: np.ndarray
    safe_action_masks: np.ndarray
    episode_count: int

    @property
    def size(self) -> int:
        return int(len(self.actions))

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample observation/action labels for behavior cloning."""

        indices = rng.integers(self.size, size=batch_size)
        return self.observations[indices], self.actions[indices]

    def add_to_replay(self, replay: ReplayBuffer) -> None:
        """Seed ordinary DQN replay memory with every expert transition."""

        for index in range(self.size):
            replay.add(
                self.observations[index],
                int(self.actions[index]),
                float(self.rewards[index]),
                self.next_observations[index],
                bool(self.dones[index]),
            )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            observations=self.observations,
            actions=self.actions,
            rewards=self.rewards,
            next_observations=self.next_observations,
            dones=self.dones,
            safe_action_masks=self.safe_action_masks,
            episode_count=np.asarray(self.episode_count),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DemonstrationDataset":
        data = np.load(path)
        return cls(
            observations=data["observations"],
            actions=data["actions"],
            rewards=data["rewards"],
            next_observations=data["next_observations"],
            dones=data["dones"],
            safe_action_masks=data["safe_action_masks"],
            episode_count=int(data["episode_count"]),
        )


def generate_demonstrations(
    episodes: int,
    *,
    seed: int = 7,
    pit_probability: float = 0.15,
    max_steps: int = 100,
    turn_spam_penalty: float = 1.0,
    revisit_move_reward: float = 0.0,
) -> DemonstrationDataset:
    """Solve a repeatable mixture of random, lesson, and hard1 boards.

    Each eight-episode block contains six unseen random boards, one rotating
    lesson board, and one hard1 rehearsal. The expert receives only environment
    observations; board contents are used by the environment, never as input
    to the expert.
    """

    if episodes < 1:
        raise ValueError("episodes must be positive")

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_observations: list[np.ndarray] = []
    dones: list[bool] = []
    safe_action_masks: list[np.ndarray] = []
    lesson_index = 0

    for episode in range(episodes):
        offset = episode % 8
        board: Board | None
        if offset == 6:
            board = ALL_LESSON_BOARDS[lesson_index % len(ALL_LESSON_BOARDS)]
            lesson_index += 1
        elif offset == 7:
            board = HARD1_BOARD
        else:
            board = None

        env = WumpusWorldEnv(
            pit_probability=pit_probability,
            max_steps=max_steps,
            turn_spam_penalty=turn_spam_penalty,
            revisit_move_reward=revisit_move_reward,
            board=board,
        )
        observation, _ = env.reset(seed=seed + episode)
        expert = NoGuessExpert(size=env.size)

        while True:
            decision = expert.decide(observation)
            if decision.action is None:
                raise RuntimeError(
                    f"expert became stuck in demonstration episode {episode}: "
                    f"{decision.reason}"
                )

            mask = np.zeros(env.action_space.n, dtype=np.float32)
            for safe_action in decision.safe_actions:
                mask[int(safe_action)] = 1.0

            expert.record_action(decision.action, decision)
            next_observation, reward, terminated, truncated, info = env.step(
                int(decision.action)
            )
            done = terminated or truncated
            observations.append(observation.copy())
            actions.append(int(decision.action))
            rewards.append(float(reward))
            next_observations.append(next_observation.copy())
            dones.append(done)
            safe_action_masks.append(mask)
            observation = next_observation

            if done:
                if not info["is_success"]:
                    raise RuntimeError(
                        f"expert failed demonstration episode {episode}"
                    )
                break

    return DemonstrationDataset(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_observations=np.asarray(next_observations, dtype=np.float32),
        dones=np.asarray(dones, dtype=np.float32),
        safe_action_masks=np.asarray(safe_action_masks, dtype=np.float32),
        episode_count=episodes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate percept-only Wumpus expert demonstrations"
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pit-probability", type=float, default=0.15)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/wumpus_expert.npz"),
    )
    args = parser.parse_args()

    dataset = generate_demonstrations(
        args.episodes,
        seed=args.seed,
        pit_probability=args.pit_probability,
    )
    dataset.save(args.output)
    action_counts = np.bincount(dataset.actions, minlength=len(Action))
    readable_counts = {
        action.name: int(action_counts[int(action)])
        for action in Action
    }
    print(
        f"saved={args.output} episodes={dataset.episode_count} "
        f"transitions={dataset.size}"
    )
    print(f"actions={readable_counts}")


if __name__ == "__main__":
    main()
