"""A small Deep Q-Network implemented directly with NumPy.

This file intentionally does not use PyTorch, TensorFlow, or JAX. Those
frameworks would calculate the gradients and update the network for us. Here we
write those operations out so that the algorithm is visible.

The main DQN pieces are:

1. ``MLP`` approximates Q(state, action) with a neural network.
2. ``ReplayBuffer`` stores experience and samples shuffled mini-batches.
3. ``DQNAgent.learn`` constructs the Bellman learning target.
4. A slower-moving target network makes that target more stable.
5. ``Adam`` applies the calculated gradients to the network weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ReplayBuffer:
    """A fixed-size, circular memory of past environment transitions.

    One transition is (state, action, reward, next_state, done). Learning from
    shuffled old transitions is more stable than learning only from the newest
    transition, because consecutive game states are highly correlated.
    """

    def __init__(self, capacity: int, observation_dim: int) -> None:
        # Pre-allocating arrays is faster and more memory-efficient than keeping
        # a growing Python list of small NumPy arrays.
        self.capacity = capacity
        self.observations = np.empty((capacity, observation_dim), dtype=np.float32)
        self.next_observations = np.empty((capacity, observation_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.index = 0
        self.size = 0

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        # Once full, the newest transition overwrites the oldest transition.
        self.observations[self.index] = observation
        self.actions[self.index] = action
        self.rewards[self.index] = reward
        self.next_observations[self.index] = next_observation
        self.dones[self.index] = float(done)
        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Sampling with replacement is standard for a simple replay buffer.
        indices = rng.integers(self.size, size=batch_size)
        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.dones[indices],
        )


class MLP:
    """A three-layer multilayer perceptron used as the Q-function.

    Shape of the computation:

        observation -> 128 ReLU units -> 128 ReLU units -> 4 Q-values

    The four outputs are not probabilities. Each is the network's estimate of
    the future discounted reward from taking one action in this observation.
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        rng: np.random.Generator,
        hidden_dim: int = 128,
    ) -> None:
        # He initialization scales random weights for ReLU activations. Biases
        # start at zero. In a framework these would be Linear/Dense layers.
        self.params = {
            "w1": (
                rng.standard_normal((observation_dim, hidden_dim))
                * np.sqrt(2.0 / observation_dim)
            ).astype(np.float32),
            "b1": np.zeros(hidden_dim, dtype=np.float32),
            "w2": (
                rng.standard_normal((hidden_dim, hidden_dim))
                * np.sqrt(2.0 / hidden_dim)
            ).astype(np.float32),
            "b2": np.zeros(hidden_dim, dtype=np.float32),
            "w3": (
                rng.standard_normal((hidden_dim, action_dim))
                * np.sqrt(2.0 / hidden_dim)
            ).astype(np.float32),
            "b3": np.zeros(action_dim, dtype=np.float32),
        }

    def predict(self, observations: np.ndarray) -> np.ndarray:
        """Run the neural network forward: Q(s, every possible action)."""

        # ReLU(x) = max(x, 0). It gives the network nonlinear behavior; without
        # it, stacking these matrix multiplications would still be linear.
        h1 = np.maximum(observations @ self.params["w1"] + self.params["b1"], 0.0)
        h2 = np.maximum(h1 @ self.params["w2"] + self.params["b2"], 0.0)
        return h2 @ self.params["w3"] + self.params["b3"]

    def gradients(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Calculate DQN loss and gradients by hand.

        PyTorch's ``loss.backward()``, TensorFlow's ``GradientTape``, or JAX's
        ``grad`` would replace most of this method.

        BEGIN OPTIONAL MATH SECTION: You can skip this entire method while
        learning the RL concepts. ``DQNAgent.learn`` contains the important DQN
        idea; this method is the lower-level machinery that moves the numbers.
        """

        # Forward pass. We retain intermediate values because the chain rule
        # needs them during the backward pass.
        z1 = observations @ self.params["w1"] + self.params["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.params["w2"] + self.params["b2"]
        h2 = np.maximum(z2, 0.0)
        q_values = h2 @ self.params["w3"] + self.params["b3"]

        # Only the output for the action actually taken receives a direct loss.
        # The other action values were not tested by this transition.
        chosen_q = q_values[np.arange(len(actions)), actions]
        errors = chosen_q - targets
        absolute_errors = np.abs(errors)

        # Huber loss is squared near zero and linear for large errors. The
        # linear region prevents surprising rewards from producing huge updates.
        loss = np.where(
            absolute_errors <= 1.0,
            0.5 * errors**2,
            absolute_errors - 0.5,
        ).mean()

        # Backpropagation starts with d(loss)/d(Q). Clipping is the derivative
        # of Huber loss outside its quadratic region.
        dq = np.zeros_like(q_values)
        dq[np.arange(len(actions)), actions] = np.clip(errors, -1.0, 1.0) / len(actions)
        gradients: dict[str, np.ndarray] = {}

        # Chain rule, moving backward from output layer to input layer.
        # For y = xW + b: dW = x.T @ dy, db = sum(dy), dx = dy @ W.T.
        gradients["w3"] = h2.T @ dq
        gradients["b3"] = dq.sum(axis=0)
        dh2 = dq @ self.params["w3"].T
        # ReLU's derivative is 1 where its input was positive and 0 elsewhere.
        dz2 = dh2 * (z2 > 0.0)
        gradients["w2"] = h1.T @ dz2
        gradients["b2"] = dz2.sum(axis=0)
        dh1 = dz2 @ self.params["w2"].T
        dz1 = dh1 * (z1 > 0.0)
        gradients["w1"] = observations.T @ dz1
        gradients["b1"] = dz1.sum(axis=0)
        return float(loss), gradients

    def imitation_gradients(
        self,
        observations: np.ndarray,
        expert_actions: np.ndarray,
        safe_action_masks: np.ndarray,
        unsafe_action_weight: float = 1.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Prefer the expert action and strongly avoid uncertified actions.

        During this supervised pretraining phase, the Q-value outputs are used
        like classification scores ("logits"). Softmax turns them into relative
        probabilities only for calculating cross-entropy loss. DQN fine-tuning
        later restores their usual future-reward interpretation.

        The loss has two levels:

        1. ordinary cross-entropy makes the progress-making expert action best;
        2. safe-mass loss gives every certified action an advantage over unsafe
           actions, so an alternate safe turn is less wrong than stepping into
           a possible pit.
        """

        expected_mask_shape = (
            len(expert_actions),
            self.params["b3"].size,
        )
        if safe_action_masks.shape != expected_mask_shape:
            raise ValueError("safe action masks do not match the training batch")
        if unsafe_action_weight < 0.0:
            raise ValueError("unsafe_action_weight must be non-negative")
        rows = np.arange(len(expert_actions))
        if not np.all(safe_action_masks[rows, expert_actions] > 0.5):
            raise ValueError("every expert action must also be marked safe")

        z1 = observations @ self.params["w1"] + self.params["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.params["w2"] + self.params["b2"]
        h2 = np.maximum(z2, 0.0)
        scores = h2 @ self.params["w3"] + self.params["b3"]

        # Subtracting each row's maximum leaves softmax unchanged and prevents
        # exp(large number) from overflowing.
        shifted = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        chosen_probabilities = probabilities[rows, expert_actions]
        preferred_loss = -np.log(chosen_probabilities + 1e-8).mean()

        safe_scores = probabilities * safe_action_masks
        safe_probability = safe_scores.sum(axis=1)
        safe_loss = -np.log(safe_probability + 1e-8).mean()
        loss = preferred_loss + unsafe_action_weight * safe_loss

        # Distribution over only certified actions. The gradient of
        # -log(total safe probability) is full_softmax - safe_softmax.
        safe_distribution = safe_scores / np.maximum(
            safe_probability[:, None],
            1e-8,
        )

        # Cross-entropy's score gradient has a pleasantly simple form:
        # predicted probabilities minus the one-hot expert answer.
        dq = probabilities.copy()
        dq[rows, expert_actions] -= 1.0
        dq += unsafe_action_weight * (probabilities - safe_distribution)
        dq /= len(expert_actions)

        gradients: dict[str, np.ndarray] = {}
        gradients["w3"] = h2.T @ dq
        gradients["b3"] = dq.sum(axis=0)
        dh2 = dq @ self.params["w3"].T
        dz2 = dh2 * (z2 > 0.0)
        gradients["w2"] = h1.T @ dz2
        gradients["b2"] = dz2.sum(axis=0)
        dh1 = dz2 @ self.params["w2"].T
        dz1 = dh1 * (z1 > 0.0)
        gradients["w1"] = observations.T @ dz1
        gradients["b1"] = dz1.sum(axis=0)
        return float(loss), gradients

    def copy_from(self, other: "MLP") -> None:
        """Copy weights without making both networks share the same arrays."""

        for name in self.params:
            self.params[name][...] = other.params[name]


class Adam:
    """The Adam optimizer, written out for educational purposes.

    Adam tracks an exponential average of each gradient (``first``) and of each
    squared gradient (``second``), then uses them to adapt each parameter's
    effective step size.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        learning_rate: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        self.params = params
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.first = {name: np.zeros_like(value) for name, value in params.items()}
        self.second = {name: np.zeros_like(value) for name, value in params.items()}
        self.steps = 0

    def step(self, gradients: dict[str, np.ndarray]) -> None:
        """Apply one mini-batch of gradients to every parameter.

        This optimizer math is also optional on a first reading. Conceptually,
        it takes the correction directions from ``MLP.gradients`` and makes a
        small, carefully scaled change to each weight.
        """

        self.steps += 1
        for name, gradient in gradients.items():
            self.first[name] = self.beta1 * self.first[name] + (1 - self.beta1) * gradient
            self.second[name] = (
                self.beta2 * self.second[name] + (1 - self.beta2) * gradient**2
            )
            # Correct the averages' initial bias toward zero.
            first_hat = self.first[name] / (1 - self.beta1**self.steps)
            second_hat = self.second[name] / (1 - self.beta2**self.steps)
            self.params[name] -= (
                self.learning_rate
                * first_hat
                / (np.sqrt(second_hat) + self.epsilon)
            )


class DQNAgent:
    """Owns the networks and implements the Deep Q-Learning update."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        seed: int = 0,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
    ) -> None:
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        # The online network is trained on every learning step. The target
        # network is held fixed for a while, so the value we are chasing does
        # not move after every gradient update.
        self.online = MLP(observation_dim, action_dim, self.rng)
        self.target = MLP(observation_dim, action_dim, self.rng)
        self.target.copy_from(self.online)
        self.optimizer = Adam(self.online.params, learning_rate)

    def act(
        self,
        observation: np.ndarray,
        epsilon: float = 0.0,
        action_mask: np.ndarray | None = None,
    ) -> int:
        """Choose an action with epsilon-greedy exploration.

        With probability epsilon, try a random action. Otherwise choose the
        action with the largest predicted Q-value. An optional boolean mask can
        exclude actions that a logical safety shield has not certified.
        """

        if action_mask is None:
            allowed = np.arange(self.action_dim)
        else:
            if action_mask.shape != (self.action_dim,):
                raise ValueError(
                    f"expected action mask shape {(self.action_dim,)}, "
                    f"got {action_mask.shape}"
                )
            allowed = np.flatnonzero(action_mask)
            if len(allowed) == 0:
                raise ValueError("action mask must allow at least one action")

        if self.rng.random() < epsilon:
            return int(self.rng.choice(allowed))

        q_values = self.online.predict(observation[None, :])[0]
        if action_mask is not None:
            q_values = q_values.copy()
            q_values[~action_mask.astype(bool)] = -np.inf
        return int(np.argmax(q_values))

    def learn(
        self,
        batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> float:
        """Perform one DQN update from a replay-buffer mini-batch.

        Beginner version:

        1. Estimate how valuable the next situation could be.
        2. Add that estimate to the immediate reward.
        3. Treat the result as a better target for the action we took.
        4. Ask the neural network to move its prediction toward that target.
        """

        observations, actions, rewards, next_observations, dones = batch

        # Bellman target:
        #
        #   target = reward + gamma * max_a Q_target(next_state, a)
        #
        # There is no future reward after a terminal state, so (1 - done)
        # removes that second term. gamma discounts rewards farther in time.
        next_q = self.target.predict(next_observations).max(axis=1)
        targets = rewards + self.gamma * (1.0 - dones) * next_q

        # Fit Q_online(state, action_taken) toward the Bellman target.
        loss, gradients = self.online.gradients(observations, actions, targets)
        self.optimizer.step(gradients)
        return loss

    def learn_from_demonstrations(
        self,
        observations: np.ndarray,
        expert_actions: np.ndarray,
        safe_action_masks: np.ndarray,
        unsafe_action_weight: float = 1.0,
    ) -> float:
        """Apply one supervised behavior-cloning update."""

        loss, gradients = self.online.imitation_gradients(
            observations,
            expert_actions,
            safe_action_masks,
            unsafe_action_weight,
        )
        self.optimizer.step(gradients)
        return loss

    def imitation_accuracy(
        self,
        observations: np.ndarray,
        expert_actions: np.ndarray,
    ) -> float:
        """Fraction of expert labels selected by the greedy network."""

        predictions = self.online.predict(observations).argmax(axis=1)
        return float(np.mean(predictions == expert_actions))

    def safe_action_accuracy(
        self,
        observations: np.ndarray,
        safe_action_masks: np.ndarray,
    ) -> float:
        """Fraction of greedy predictions certified by the expert."""

        predictions = self.online.predict(observations).argmax(axis=1)
        return float(
            np.mean(
                safe_action_masks[np.arange(len(predictions)), predictions]
                > 0.5
            )
        )

    def update_target(self) -> None:
        """Periodically synchronize the stable target with learned weights."""

        self.target.copy_from(self.online)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            observation_dim=np.asarray(self.observation_dim),
            action_dim=np.asarray(self.action_dim),
            **self.online.params,
        )

    @classmethod
    def load(cls, path: str | Path) -> "DQNAgent":
        data = np.load(path)
        agent = cls(int(data["observation_dim"]), int(data["action_dim"]))
        for name in agent.online.params:
            agent.online.params[name][...] = data[name]
        agent.target.copy_from(agent.online)
        return agent


def linear_epsilon(
    step: int,
    *,
    start: float = 1.0,
    end: float = 0.05,
    decay_steps: int = 50_000,
) -> float:
    """Linearly move from broad exploration to mostly greedy behavior."""

    fraction = min(step / decay_steps, 1.0)
    return start + fraction * (end - start)
