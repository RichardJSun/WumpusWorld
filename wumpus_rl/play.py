from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .dqn import DQNAgent
from .env import Action, WumpusWorldEnv
from .expert import NoGuessExpert


def read_board(path: Path) -> tuple[str, ...]:
    return tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def main(
    checkpoint: Path,
    seed: int,
    board_file: Path | None,
    safety_shield: bool,
    death_reward: float = -100.0,
) -> None:
    agent = DQNAgent.load(checkpoint)
    board = read_board(board_file) if board_file is not None else None
    env = WumpusWorldEnv(
        render_mode="ansi",
        board=board,
        death_reward=death_reward,
    )
    observation, _ = env.reset(seed=seed)
    shield = NoGuessExpert(size=env.size) if safety_shield else None
    total_reward = 0.0
    print(env.render(), "\n")

    while True:
        decision = shield.decide(observation) if shield is not None else None
        action_mask = None
        if decision is not None:
            action_mask = np.zeros(env.action_space.n, dtype=bool)
            for safe_action in decision.safe_actions:
                action_mask[int(safe_action)] = True
        action = agent.act(observation, action_mask=action_mask)
        if shield is not None and decision is not None:
            shield.record_action(Action(action), decision)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"{Action(action).name}: reward={reward:+.1f}")
        print(env.render(), "\n")
        if terminated or truncated:
            print(
                f"success={info['is_success']} steps={info['steps']} "
                f"return={total_reward:.1f}"
            )
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch a trained Wumpus DQN")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--board-file", type=Path)
    parser.add_argument("--death-reward", type=float, default=-100.0)
    parser.add_argument(
        "--safety-shield",
        action="store_true",
        help="prevent uncertified forward moves and shots",
    )
    arguments = parser.parse_args()
    main(
        arguments.checkpoint,
        arguments.seed,
        arguments.board_file,
        arguments.safety_shield,
        arguments.death_reward,
    )
