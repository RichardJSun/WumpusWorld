"""Evaluate one checkpoint on random boards and every teaching scenario."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .demonstrations import HARD1_BOARD
from .dqn import DQNAgent
from .env import Action, WumpusWorldEnv
from .expert import NoGuessExpert
from .scenarios import (
    EMPTY_GOLD_BOARDS,
    PIT_LESSON_BOARDS,
    SHOOT_REQUIRED_BOARDS,
    Board,
)


@dataclass(frozen=True)
class EpisodeResult:
    outcome: str
    episode_return: float
    steps: int
    actions: Counter[str]


def run_episode(
    agent: DQNAgent,
    *,
    board: Board | None = None,
    seed: int = 0,
    safety_shield: bool = False,
    death_reward: float = -100.0,
) -> EpisodeResult:
    env = WumpusWorldEnv(
        board=board,
        pit_probability=0.15,
        death_reward=death_reward,
    )
    observation, _ = env.reset(seed=seed)
    shield = NoGuessExpert(size=env.size) if safety_shield else None
    episode_return = 0.0
    action_counts: Counter[str] = Counter()

    while True:
        decision = shield.decide(observation) if shield is not None else None
        action_mask = None
        if decision is not None:
            action_mask = np.zeros(env.action_space.n, dtype=bool)
            for safe_action in decision.safe_actions:
                action_mask[int(safe_action)] = True

        action = agent.act(observation, action_mask=action_mask)
        chosen = Action(action)
        action_counts[chosen.name] += 1
        if shield is not None and decision is not None:
            shield.record_action(chosen, decision)

        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        if terminated or truncated:
            if info["is_success"]:
                outcome = "success"
            elif terminated:
                outcome = "death"
            else:
                outcome = "timeout"
            return EpisodeResult(
                outcome,
                episode_return,
                int(info["steps"]),
                action_counts,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark a Wumpus DQN on random and fixed lesson boards"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--safety-shield", action="store_true")
    parser.add_argument("--death-reward", type=float, default=-100.0)
    args = parser.parse_args()

    agent = DQNAgent.load(args.checkpoint)
    outcomes: Counter[str] = Counter()
    returns: list[float] = []
    for offset in range(args.episodes):
        result = run_episode(
            agent,
            seed=args.seed + offset,
            safety_shield=args.safety_shield,
            death_reward=args.death_reward,
        )
        outcomes[result.outcome] += 1
        returns.append(result.episode_return)

    print(
        f"random episodes={args.episodes} "
        f"success={outcomes['success'] / args.episodes:.1%} "
        f"death={outcomes['death'] / args.episodes:.1%} "
        f"timeout={outcomes['timeout'] / args.episodes:.1%} "
        f"mean_return={np.mean(returns):.2f}"
    )

    categories = (
        ("empty", EMPTY_GOLD_BOARDS),
        ("pits", PIT_LESSON_BOARDS),
        ("shoot", SHOOT_REQUIRED_BOARDS),
        ("hard1", (HARD1_BOARD,)),
    )
    for name, boards in categories:
        results = [
            run_episode(
                agent,
                board=board,
                safety_shield=args.safety_shield,
                death_reward=args.death_reward,
            )
            for board in boards
        ]
        readable = ", ".join(
            f"{result.outcome}/{result.steps}steps"
            for result in results
        )
        print(f"{name}: {readable}")


if __name__ == "__main__":
    main()
