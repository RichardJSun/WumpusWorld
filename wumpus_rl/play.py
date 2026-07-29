from __future__ import annotations

import argparse
from pathlib import Path

from .dqn import DQNAgent
from .env import Action, WumpusWorldEnv


def read_board(path: Path) -> tuple[str, ...]:
    return tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def main(checkpoint: Path, seed: int, board_file: Path | None) -> None:
    agent = DQNAgent.load(checkpoint)
    board = read_board(board_file) if board_file is not None else None
    env = WumpusWorldEnv(render_mode="ansi", board=board)
    observation, _ = env.reset(seed=seed)
    total_reward = 0.0
    print(env.render(), "\n")

    while True:
        action = agent.act(observation)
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
    arguments = parser.parse_args()
    main(arguments.checkpoint, arguments.seed, arguments.board_file)
