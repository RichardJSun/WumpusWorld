"""Learn a tiny fixed Wumpus board with a Q-table instead of a neural network.

This example keeps Q-learning's central update visible:

    new_score = old_score + learning_rate * (target - old_score)

Run it with:

    python -m wumpus_rl.tabular_demo

The real DQN uses a neural network to produce scores. This example stores one
array of four scores for every observation it has encountered.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from .env import Action, WumpusWorldEnv


def observation_key(observation: np.ndarray) -> bytes:
    """Convert an observation into an exact dictionary key.

    A Q-table needs an exact row name. The observation contains only zeros,
    ones, and a few fixed normalized positions, so its bytes are a convenient
    exact identifier in this controlled example.
    """

    return observation.tobytes()


def epsilon_for_episode(episode: int, total_episodes: int) -> float:
    """Explore frequently at first, then mostly use learned scores."""

    fraction = min(episode / max(total_episodes * 0.8, 1), 1.0)
    return 1.0 + fraction * (0.02 - 1.0)


def train_q_table(
    episodes: int = 10_000,
    seed: int = 7,
) -> tuple[dict[bytes, np.ndarray], WumpusWorldEnv]:
    """Train tabular Q-learning on one deterministic 3x3 board."""

    # H = home, E = empty, W = Wumpus, G = gold.
    #
    # The agent begins at H facing north. It can shoot the Wumpus or travel
    # around it through E. Because this board never changes, a table can
    # eventually memorize useful scores for every situation it encounters.
    env = WumpusWorldEnv(
        size=3,
        board=(
            "WEE",
            "EEG",
            "HEE",
        ),
        max_steps=30,
    )
    rng = np.random.default_rng(seed)

    # defaultdict creates [0, 0, 0, 0] the first time an observation is seen.
    # The four entries correspond to TURN_LEFT, TURN_RIGHT, FORWARD, and SHOOT.
    q_table: dict[bytes, np.ndarray] = defaultdict(
        lambda: np.zeros(env.action_space.n, dtype=np.float32)
    )

    learning_rate = 0.15
    gamma = 0.99

    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        state = observation_key(observation)
        epsilon = epsilon_for_episode(episode, episodes)

        while True:
            # Epsilon-greedy action selection is the same idea used by DQN.
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                action = int(np.argmax(q_table[state]))

            next_observation, reward, terminated, truncated, _ = env.step(action)
            next_state = observation_key(next_observation)
            done = terminated or truncated

            # This is the Q-learning/Bellman target. A finished episode has no
            # future reward; otherwise use the best known next-action score.
            if done:
                target = reward
            else:
                target = reward + gamma * float(np.max(q_table[next_state]))

            # Move only this table cell partway from its old score to the target.
            old_score = q_table[state][action]
            q_table[state][action] = old_score + learning_rate * (
                target - old_score
            )

            observation = next_observation
            state = next_state
            if done:
                break

    return q_table, env


def demonstrate(
    q_table: dict[bytes, np.ndarray],
    env: WumpusWorldEnv,
    seed: int = 123,
) -> bool:
    """Play one greedy episode and print the learned table row at each step."""

    observation, _ = env.reset(seed=seed)
    total_reward = 0.0
    print("Tiny fixed board (shown to us, not supplied to the learner):")
    print(env.render())
    print()

    while True:
        scores = q_table[observation_key(observation)]
        action = int(np.argmax(scores))
        print(
            "scores="
            f"{np.round(scores, 1).tolist()} "
            f"-> {Action(action).name}"
        )
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print()
            print(env.render())
            print(
                f"success={info['is_success']} steps={info['steps']} "
                f"return={total_reward:.1f}"
            )
            return bool(info["is_success"])


def main(episodes: int, seed: int) -> None:
    q_table, env = train_q_table(episodes=episodes, seed=seed)
    print(f"Training complete. Table contains {len(q_table)} encountered states.")
    print("Action-score order: [TURN_LEFT, TURN_RIGHT, FORWARD, SHOOT]")
    print()
    demonstrate(q_table, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.episodes, args.seed)
