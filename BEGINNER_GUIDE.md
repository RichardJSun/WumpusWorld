# Wumpus RL: A Beginner’s Guide

You do not need matrix algebra to understand the main idea of this project.
There are several layers, and it is much easier to learn them one at a time.

## The recommended learning order

1. Understand one turn of the Wumpus game.
2. Understand rewards and episodes.
3. Understand a Q-value as an ordinary score.
4. Understand how DQN improves one score.
5. Only then look inside the neural network.
6. Treat backpropagation and Adam as optional until the earlier ideas feel
   comfortable.

Run the accompanying walkthrough with:

```bash
source .venv/bin/activate
python -m wumpus_rl.learning_demo
```

Press Enter after each section. Use `--no-pause` to print the complete lesson
without stopping.

Afterward, run the tiny tabular learner:

```bash
python -m wumpus_rl.tabular_demo
```

It learns a fixed 3×3 Wumpus board using a dictionary of action scores. There
are no neural-network layers, matrices, replay buffer, target network, or
backpropagation.

## 1. One turn of the game

Every reinforcement-learning interaction has the same loop:

```text
agent sees observation
        ↓
agent chooses action
        ↓
environment changes
        ↓
agent receives reward and next observation
        ↓
repeat
```

For Wumpus World:

- **Observation:** everything the agent currently knows, such as its position,
  heading, inventory, and remembered signals.
- **Action:** turn left, turn right, move forward, or shoot.
- **Reward:** a number indicating whether the result was useful.
- **Episode:** one complete attempt, ending in success, death, or timeout.

The environment is implemented in
[`wumpus_rl/env.py`](wumpus_rl/env.py). You can understand the game without
reading any neural-network code.

Every random board contains at least one **quiet path** from home to gold. A
quiet square has no breeze and no stench, which proves that all of its
neighbors are safe. Fixed lesson boards may instead require a longer chain of
safe deductions, including locating and shooting one Wumpus. The agent is not
shown either solution.

## 2. A Q-value is just a score

Imagine the agent is considering four actions:

| Action | Current estimated Q-value |
|---|---:|
| Turn left | 2 |
| Turn right | 1 |
| Forward | 8 |
| Shoot | -4 |

Higher is better. If the agent is not deliberately exploring, it chooses
`Forward`.

A Q-value is more than the immediate reward. It estimates the total reward the
agent can collect now and later after making that choice.

At first, the Q-values are essentially guesses. Training makes the guesses
better.

## 3. Improving one guess

Suppose:

- the network predicted that `Forward` was worth `5`;
- moving forward gave an immediate reward of `-1`;
- the best action in the next state is currently estimated to be worth `10`;
- `gamma`, the future-reward discount, is `0.99`.

DQN constructs this training target:

```text
target = immediate reward + gamma × best next score
target = -1               + 0.99  × 10
target = 8.9
```

The old prediction was `5`, but the new evidence suggests it should be closer
to `8.9`. Training adjusts the neural network slightly in that direction.

If the action ended the episode, there is no next action:

```text
target = immediate reward
```

This target calculation is the conceptual heart of DQN. It appears in
`DQNAgent.learn` in [`wumpus_rl/dqn.py`](wumpus_rl/dqn.py).

## 4. Why use a neural network?

The simplest Q-learning agent could use a lookup table:

```text
(state, action) -> remembered score
```

But this Wumpus observation has 74 values. There are far too many possible
combinations to give every combination its own table row.

A neural network acts like a flexible score calculator:

```text
observation -> neural network -> four action scores
```

It can learn that observations with similar useful features should receive
similar scores, even if it has not seen that exact observation before.

The tabular demo makes the difference concrete:

```text
Q-table: observation -> look up four stored scores
DQN:     observation -> calculate four scores with a neural network
```

A table is easier to understand and can exactly remember a small finite
problem. It cannot naturally make a useful prediction for a never-before-seen
observation. A neural network is harder to train but can share learned patterns
across similar observations.

## 5. A neuron without matrix algebra

One neuron performs a calculation like this:

```text
output = input1 × weight1
       + input2 × weight2
       + input3 × weight3
       + bias
```

The weights describe how strongly each input affects that neuron. Training
changes the weights.

`ReLU` is then applied:

```text
ReLU(number) = number if number is positive
               0      if number is negative
```

Matrix multiplication performs the same multiply-and-add calculation for many
inputs, neurons, and examples at once. It is compact and fast, but it is not a
different idea.

## 6. Reading the array shapes

The main forward-pass line is:

```python
h1 = np.maximum(observations @ w1 + b1, 0.0)
```

Read it in words first:

```text
combine every observation input with every first-layer neuron
add each neuron’s bias
replace negative results with zero
```

During training the shapes are:

| Name | Shape | Meaning |
|---|---:|---|
| `observations` | 64 × 74 | 64 experiences, each containing 74 values |
| `w1` | 74 × 128 | Connection strengths from 74 inputs to 128 neurons |
| `h1` | 64 × 128 | Result for 64 experiences and 128 neurons |

The inner `74` values match, so every observation input has one connection to
every neuron. You do not need to calculate this by hand.

## 7. What to read and what to skip

First pass:

1. Read `WumpusWorldEnv.step` in `env.py`.
2. Read `DQNAgent.act` in `dqn.py`.
3. Read `DQNAgent.learn` in `dqn.py`.
4. Read the main loop in `train.py`.

Skip these initially:

- `MLP.gradients`
- most of `Adam.step`
- the matrix-shape details inside the replay buffer

Those sections explain how the network changes its numbers, but they are not
required to understand what DQN is trying to learn.

## 8. Small experiments

Good first experiments are:

1. Change one reward in `env.py` and watch the learned behavior.
2. Change `final_epsilon` to see what happens with more or less exploration.
3. Train on `test.txt`, then play the saved checkpoint.
4. Print the four Q-values before each action and compare them.
5. Replace the neural network temporarily with four fixed scores.

The goal is not to learn all the mathematics before touching the project. The
goal is to connect each new concept to behavior you can observe.

## 9. What a “training dataset” means in RL

Supervised learning often starts with a fixed table of inputs and correct
answers. Reinforcement learning usually creates its data by playing:

```text
(observation, action, reward, next observation, episode ended?)
```

Each row is called a **transition**. The replay buffer is the changing training
dataset made from those transitions.

The lesson curriculum controls which worlds create that data:

1. empty boards teach the basic gold-and-return loop;
2. pit boards add breeze signals and dangerous moves;
3. wall boards make shooting the Wumpus mandatory;
4. mixed rehearsal combines lessons with unseen random boards.

The shooting sequence is so rare that some training episodes use a worked
solution from [`wumpus_rl/scenarios.py`](wumpus_rl/scenarios.py). Those
transitions enter the same replay buffer. This resembles a teacher showing a
worked example; it does not change the DQN target calculation. During
evaluation the teacher is removed, so a successful greedy episode demonstrates
that the network retained the behavior.

## 10. Behavior cloning: supervised learning before RL

The improved pipeline uses [`wumpus_rl/expert.py`](wumpus_rl/expert.py) to
generate worked solutions without looking at the hidden board. For every
observation, the dataset contains the expert's preferred next action:

```text
observation → expert action
```

Behavior cloning trains this exactly like a small classification problem. The
four network outputs temporarily act as scores, and cross-entropy asks the
expert action's score to be largest. This is similar to supervised fine-tuning
for a language model.

Afterward, DQN returns to its normal reward-based target. We continue mixing in
expert-label updates because ordinary DQN updates can otherwise overwrite rare
skills. In the measured run, using one imitation update after every DQN update
preserved shooting and `hard1`; using one after only 25% of DQN updates did not.

The roles are different:

```text
Behavior cloning: "copy this known-good action"
DQN:              "adjust actions using experienced future reward"
Safety shield:    "never allow an action not logically certified"
```

The neural policy is evaluated without the expert or safety shield unless a
command explicitly includes `--safety-shield`.

## 11. DAgger: let the student show the teacher its mistakes

Perfect demonstrations have a blind spot. The expert stays on a good route, so
the dataset contains few examples of what to do after a neural-network mistake.
At evaluation time, one wrong turn can place the network in exactly such an
unfamiliar observation.

DAgger stands for **Dataset Aggregation**. One round does this:

```text
neural policy plays a board
        ↓
expert labels every observation the policy reaches
        ↓
new labels are added to the original demonstrations
        ↓
network studies the larger dataset
```

Early rounds sometimes execute the expert's action so the learner does not
immediately wander too far from useful states. Later rounds use the neural
policy more often. In the measured experiment, the chance of executing the
expert was 50%, then 25%, then 12.5%. The expert is still absent during final
evaluation.

Each label now teaches two related ideas:

1. **Preferred action:** which safe action makes the best progress.
2. **Safe set:** which actions avoid an unverified pit or Wumpus.

For example, turning the longer way may be safe but inefficient, while moving
forward into an uncertain square may be deadly. The loss still prefers the
expert's efficient turn, but penalizes the uncertain forward move more
strongly than the alternate safe turn.

DAgger labels are not automatically valid DQN transitions. If the expert says
`TURN_LEFT` but the neural policy actually executes `FORWARD`, the observed
reward belongs to `FORWARD`. The code therefore uses that row for imitation
only and keeps it out of Bellman replay.
