"""Generate, aggregate, and store expert demonstration labels.

An expert-executed row contains exactly what DQN normally learns from:

    observation, action, reward, next_observation, done

It additionally stores a mask of every action the expert considers physically
safe. The chosen action is the expert's preferred progress action; the mask can
later prevent an exploratory policy from walking into an unverified square.

A DAgger row labels a state reached by the neural policy. It is useful for
imitation, but is excluded from Bellman replay because the expert's label may
not be the action that the neural policy actually executed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dqn import DQNAgent, ReplayBuffer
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
    """Dense NumPy arrays containing expert labels and valid replay markers."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    dones: np.ndarray
    safe_action_masks: np.ndarray
    replay_mask: np.ndarray
    episode_count: int

    @property
    def size(self) -> int:
        return int(len(self.actions))

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample preferred and safe-action labels for behavior cloning."""

        indices = rng.integers(self.size, size=batch_size)
        return (
            self.observations[indices],
            self.actions[indices],
            self.safe_action_masks[indices],
        )

    def add_to_replay(self, replay: ReplayBuffer) -> None:
        """Seed ordinary DQN replay memory with every expert transition."""

        for index in np.flatnonzero(self.replay_mask):
            replay.add(
                self.observations[index],
                int(self.actions[index]),
                float(self.rewards[index]),
                self.next_observations[index],
                bool(self.dones[index]),
            )

    def extend(self, other: "DemonstrationDataset") -> "DemonstrationDataset":
        """Return one dataset containing both sets of imitation labels."""

        return DemonstrationDataset(
            observations=np.concatenate(
                (self.observations, other.observations)
            ),
            actions=np.concatenate((self.actions, other.actions)),
            rewards=np.concatenate((self.rewards, other.rewards)),
            next_observations=np.concatenate(
                (self.next_observations, other.next_observations)
            ),
            dones=np.concatenate((self.dones, other.dones)),
            safe_action_masks=np.concatenate(
                (self.safe_action_masks, other.safe_action_masks)
            ),
            replay_mask=np.concatenate(
                (self.replay_mask, other.replay_mask)
            ),
            episode_count=self.episode_count + other.episode_count,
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
            replay_mask=self.replay_mask,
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
            replay_mask=(
                data["replay_mask"]
                if "replay_mask" in data
                else np.ones(len(data["actions"]), dtype=np.float32)
            ),
            episode_count=int(data["episode_count"]),
        )


@dataclass(frozen=True)
class DaggerCollection:
    """Labels gathered on states visited by the neural policy."""

    dataset: DemonstrationDataset
    outcomes: Counter[str]


def generate_demonstrations(
    episodes: int,
    *,
    seed: int = 7,
    pit_probability: float = 0.15,
    max_steps: int = 100,
    death_reward: float = -100.0,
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
            death_reward=death_reward,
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
        replay_mask=np.ones(len(actions), dtype=np.float32),
        episode_count=episodes,
    )


def collect_dagger_labels(
    agent: DQNAgent,
    episodes: int,
    *,
    seed: int,
    expert_action_probability: float,
    pit_probability: float = 0.15,
    max_steps: int = 100,
    death_reward: float = -100.0,
    turn_spam_penalty: float = 1.0,
    revisit_move_reward: float = 0.0,
) -> DaggerCollection:
    """Ask the expert to label states reached by the current neural policy.

    The executed action is a mixture of the expert and neural policy. Its
    probability of using the expert normally decays each DAgger round. These
    rows are valid supervised labels, but not replay transitions: the recorded
    label is the expert action while the environment may execute a different
    neural action.
    """

    if episodes < 1:
        raise ValueError("episodes must be positive")
    if not 0.0 <= expert_action_probability <= 1.0:
        raise ValueError("expert_action_probability must be in [0, 1]")

    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    actions: list[int] = []
    safe_action_masks: list[np.ndarray] = []
    outcomes: Counter[str] = Counter()

    for episode in range(episodes):
        offset = episode % 8
        if offset == 6:
            board: Board | None = ALL_LESSON_BOARDS[
                (episode // 8) % len(ALL_LESSON_BOARDS)
            ]
        elif offset == 7:
            board = HARD1_BOARD
        else:
            board = None

        env = WumpusWorldEnv(
            pit_probability=pit_probability,
            max_steps=max_steps,
            death_reward=death_reward,
            turn_spam_penalty=turn_spam_penalty,
            revisit_move_reward=revisit_move_reward,
            board=board,
        )
        observation, _ = env.reset(seed=seed + episode)
        expert = NoGuessExpert(size=env.size)

        while True:
            decision = expert.decide(observation)
            if decision.action is None:
                outcomes["stuck"] += 1
                break

            mask = np.zeros(env.action_space.n, dtype=np.float32)
            for safe_action in decision.safe_actions:
                mask[int(safe_action)] = 1.0
            observations.append(observation.copy())
            actions.append(int(decision.action))
            safe_action_masks.append(mask)

            if rng.random() < expert_action_probability:
                executed_action = decision.action
            else:
                executed_action = Action(agent.act(observation))
            expert.record_action(executed_action, decision)
            observation, _, terminated, truncated, info = env.step(
                int(executed_action)
            )

            if terminated or truncated:
                if info["is_success"]:
                    outcomes["success"] += 1
                elif terminated:
                    outcomes["death"] += 1
                else:
                    outcomes["timeout"] += 1
                break

    observation_array = np.asarray(observations, dtype=np.float32)
    action_array = np.asarray(actions, dtype=np.int64)
    mask_array = np.asarray(safe_action_masks, dtype=np.float32)
    # DAgger adds supervised labels, not expert-executed transitions. Filler
    # arrays keep the serialized format uniform; replay_mask excludes them.
    return DaggerCollection(
        dataset=DemonstrationDataset(
            observations=observation_array,
            actions=action_array,
            rewards=np.zeros(len(actions), dtype=np.float32),
            next_observations=np.zeros_like(observation_array),
            dones=np.zeros(len(actions), dtype=np.float32),
            safe_action_masks=mask_array,
            replay_mask=np.zeros(len(actions), dtype=np.float32),
            episode_count=episodes,
        ),
        outcomes=outcomes,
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
