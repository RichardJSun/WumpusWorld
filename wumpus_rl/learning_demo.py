"""Interactive, zero-prerequisite walkthrough of the project's RL concepts.

This is a lesson, not a trainer. It uses a fixed board and small ordinary
numbers so you can understand observations, rewards, Q-values, and the Bellman
target before reading the matrix-heavy implementation.
"""

from __future__ import annotations

import argparse

import numpy as np

from .env import Action, WumpusWorldEnv


def wait_for_reader(should_pause: bool) -> None:
    if should_pause:
        input("\nPress Enter to continue...")
    print()


def heading(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def show_known_information(observation: np.ndarray, size: int) -> None:
    """Turn the observation vector back into human-readable pieces."""

    map_value_count = 4 * size * size
    memory = observation[:map_value_count].reshape(4, size, size)
    remaining = observation[map_value_count:]
    direction_names = ("north", "east", "south", "west")
    direction = direction_names[int(np.argmax(remaining[5:9]))]

    print("Information actually given to the agent:")
    print(f"  visited squares: {int(memory[0].sum())}")
    print(f"  remembered breezes: {int(memory[1].sum())}")
    print(f"  remembered stenches: {int(memory[2].sum())}")
    print(f"  remembered glitters: {int(memory[3].sum())}")
    print(f"  has gold: {bool(remaining[0])}")
    print(f"  has arrow: {bool(remaining[1])}")
    print(f"  bumped into wall: {bool(remaining[2])}")
    print(f"  normalized position: ({remaining[3]:.2f}, {remaining[4]:.2f})")
    print(f"  heading: {direction}")
    print(f"  consecutive-turn indicator: {remaining[9]:.2f}")


def run_lesson(should_pause: bool = True) -> None:
    heading("1. THE AGENT AND THE ENVIRONMENT")
    print(
        "The environment owns the rules and hidden board. The agent receives\n"
        "only an observation, chooses one action, and receives a reward.\n"
        "The rendered board below is for us—the agent does not receive it."
    )
    env = WumpusWorldEnv(
        board=(
            "WEEE",
            "EEEG",
            "EEEE",
            "HEEE",
        ),
        render_mode="ansi",
    )
    observation, _ = env.reset(seed=1)
    print("\nHidden board shown to the human:")
    print(env.render())
    print()
    show_known_information(observation, env.size)
    wait_for_reader(should_pause)

    heading("2. ONE TRANSITION")
    print("The agent chooses FORWARD. The environment applies that action.")
    next_observation, reward, terminated, truncated, _ = env.step(Action.FORWARD)
    print(f"\nReward: {reward:+.1f}")
    print(f"Episode ended by success/death: {terminated}")
    print(f"Episode ended by time limit: {truncated}")
    print("\nThe agent now knows about one additional square:")
    show_known_information(next_observation, env.size)
    wait_for_reader(should_pause)

    heading("3. Q-VALUES ARE ACTION SCORES")
    action_scores = {
        Action.TURN_LEFT: 2.0,
        Action.TURN_RIGHT: 1.0,
        Action.FORWARD: 8.0,
        Action.SHOOT: -4.0,
    }
    for action, score in action_scores.items():
        print(f"{action.name:>10}: {score:+.1f}")
    best_action = max(action_scores, key=action_scores.get)
    print(f"\nThe greedy choice is {best_action.name} because its score is largest.")
    print("During exploration, the agent will sometimes ignore these scores.")
    wait_for_reader(should_pause)

    heading("4. ONE DQN LEARNING TARGET")
    immediate_reward = -1.0
    gamma = 0.99
    best_next_q = 10.0
    old_prediction = 5.0
    target = immediate_reward + gamma * best_next_q
    print(f"Old prediction for the chosen action: {old_prediction:.1f}")
    print(f"Immediate reward:                 {immediate_reward:.1f}")
    print(f"Best score in the next state:    {best_next_q:.1f}")
    print(f"Future discount gamma:            {gamma:.2f}")
    print()
    print("target = reward + gamma × best_next_score")
    print(f"target = {immediate_reward:.1f} + {gamma:.2f} × {best_next_q:.1f}")
    print(f"target = {target:.1f}")
    print(
        f"\nTraining nudges the old prediction ({old_prediction:.1f}) toward "
        f"the target ({target:.1f})."
    )
    wait_for_reader(should_pause)

    heading("5. ONE NEURON, FIRST WITHOUT MATRIX NOTATION")
    inputs = [0.5, 1.0, 0.0]
    weights = [0.5, 0.4, 0.8]
    bias = 0.1
    products = [value * weight for value, weight in zip(inputs, weights)]
    neuron_before_relu = sum(products) + bias
    neuron_output = max(neuron_before_relu, 0.0)
    print("inputs  =", inputs)
    print("weights =", weights)
    print(f"bias    = {bias}")
    print()
    print("Multiply matching input and weight:")
    print("products =", products)
    print(f"Add products and bias: {neuron_before_relu:.2f}")
    print(f"Apply ReLU (negative becomes zero): {neuron_output:.2f}")
    wait_for_reader(should_pause)

    heading("6. MATRIX NOTATION IS A SHORTCUT FOR THE SAME WORK")
    array_result = np.asarray(inputs) @ np.asarray(weights) + bias
    print("The implementation can write the same multiply-and-add as:")
    print()
    print("    inputs @ weights + bias")
    print()
    print(f"Loop result:   {neuron_before_relu:.2f}")
    print(f"Array result:  {array_result:.2f}")
    print(
        "\nThe @ symbol lets NumPy repeat this operation efficiently for many\n"
        "experiences and many neurons. It does not introduce a new learning idea."
    )
    wait_for_reader(should_pause)

    heading("7. WHERE TO GO NEXT")
    print(
        "Read the project in this order:\n"
        "  1. WumpusWorldEnv.step  — what happens after one action\n"
        "  2. DQNAgent.act         — random exploration or largest Q-value\n"
        "  3. DQNAgent.learn       — construct the target shown above\n"
        "  4. train.train          — repeat interactions and learning\n"
        "\nSkip MLP.gradients and Adam.step on your first pass. They explain how\n"
        "the network changes its weights, but not what DQN is trying to achieve."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-pause",
        action="store_true",
        help="print the complete walkthrough without waiting for Enter",
    )
    args = parser.parse_args()
    run_lesson(should_pause=not args.no_pause)
