# WumpusWorld

This repository contains:

- a Minecraft/Fabric simulation in `Simulation/`;
- MicroPython motor, encoder, IR, and BLE control in `nanonav.py`;
- a fast headless reinforcement-learning environment in `wumpus_rl/`.

## Reinforcement-learning experiment

Training directly through Minecraft or the physical robot would be much too
slow. `WumpusWorldEnv` reproduces the 4×4 task in memory and keeps the hidden
board out of the observation.

The policy sees:

- a remembered 4×4 map of visited cells and the breeze, stench, and
  adjacent-gold percepts observed there;
- whether it carries gold and still has its arrow;
- a collision/bump bit;
- its odometry-derived `(x, y)` and one-hot heading.

It can turn left, turn right, move forward, or shoot. Gold is picked up
automatically, matching the current Kotlin simulator. The goal is to collect it
and return home.

The starter agent is a dependency-light DQN: a two-layer neural network,
experience replay, epsilon-greedy exploration, a target network, Adam, and
Huber loss. The network and optimizer are implemented with NumPy so the moving
parts remain inspectable.

### DQN, neural networks, and ML frameworks

A neural network is a parameterized mathematical function. Here it receives the
74-value observation and produces four estimates—one future-reward estimate for
each action.

DQN (Deep Q-Network) is the reinforcement-learning algorithm around that neural
network. It defines what the outputs mean, how experience is collected, the
Bellman target used as the training label, exploration, replay sampling, and the
separate target network.

NumPy, PyTorch, TensorFlow, and JAX are implementation tools rather than
competing RL algorithms. This project uses NumPy and spells out the forward
pass, backpropagation, Huber loss, and Adam update. PyTorch or TensorFlow would
provide layers, automatic differentiation, optimizers, GPU execution, and model
serialization. JAX is closer to NumPy plus composable transformations such as
automatic differentiation, JIT compilation, and vectorization; neural-network
libraries are commonly layered on top of it.

The relationship is:

```text
Wumpus environment -> DQN algorithm -> neural network -> NumPy implementation
```

Replacing NumPy with PyTorch, TensorFlow, or JAX would change the final layer,
not the Wumpus rules or the basic DQN learning idea.

If these concepts are new, start with [`BEGINNER_GUIDE.md`](BEGINNER_GUIDE.md)
and its interactive walkthrough:

```bash
python -m wumpus_rl.learning_demo
```

The guide explicitly marks the gradient and optimizer mathematics as optional
for a first pass.

It also includes a neural-network-free Q-learning comparison:

```bash
python -m wumpus_rl.tabular_demo
```

### Setup and train

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rl.txt
python -m unittest discover -s tests
# First verify that it can overfit one known simulator board:
python -m wumpus_rl.train --episodes 3000 \
  --board-file Simulation/src/main/resources/assets/wumpusworld/boards/test.txt \
  --output checkpoints/test_board.npz

# Then train and evaluate across randomized, always-solvable boards:
python -m wumpus_rl.train --episodes 10000

# The default extra turn-spam penalty is 1; stronger values can be tested:
python -m wumpus_rl.train --episodes 10000 --turn-spam-penalty 2

# Safe backtracking is neutral by default; it can be made costly:
python -m wumpus_rl.train --episodes 10000 --revisit-move-reward -0.5

# Or use the same episode budget with progressively harder boards:
python -m wumpus_rl.train --episodes 10000 --curriculum \
  --output checkpoints/wumpus_curriculum.npz

# Teach navigation, pit avoidance, and required shooting as separate lessons:
python -m wumpus_rl.train --episodes 10000 --lesson-curriculum \
  --output checkpoints/wumpus_lessons.npz
```

The first equal-budget curriculum experiment was worse than vanilla training.
The newer lesson curriculum learns all three required-shoot boards in tested
seeds, although results still vary on the pit lessons and unseen boards. See
[`EXPERIMENTS.md`](EXPERIMENTS.md) for the measured results and interpretation.

Training writes `checkpoints/wumpus_dqn.npz`. Watch one greedy episode with:

```bash
python -m wumpus_rl.play checkpoints/wumpus_dqn.npz --seed 42
```

For a fixed-board checkpoint, pass the same `--board-file` to `play`.

The useful metric is evaluation success rate on unseen random boards, not
training reward. Compare it against a random policy and the existing logical
agent before transferring the action choices into Minecraft/BLE.

### Reward function

| Event | Reward |
|---|---:|
| Each action | -1 |
| Third and later consecutive turn | -1 extra per turn |
| Successful move to a visited square | 0 total |
| Invalid forward move | -2 extra |
| Fire arrow | -4 extra |
| Kill Wumpus before collecting gold | +15 |
| First safe visit before collecting gold | +2 |
| Collect gold | +20 |
| Die | -100 |
| Return home with gold | +100 total |

The random generator requires a no-guess safe path from home to gold. Every
square on that path has no adjacent pit or live Wumpus, so its lack of breeze
and stench certifies that every neighboring move is safe. A cautious explorer
can reach the gold and retrace its visited route without gambling.

Fixed Minecraft-style boards can be supplied as four strings containing `E`,
`H`, `P`, `W`, and `G`. They may pass either the quiet-path check or a broader
logical safety check that uses breeze/stench deductions and a uniquely
identified adjacent Wumpus shot. Fixed boards that require an uncertified move
are rejected.

### Lesson datasets

The small boards in [`wumpus_rl/scenarios.py`](wumpus_rl/scenarios.py) isolate
one skill at a time:

| Dataset | What changes | Intended lesson |
|---|---|---|
| Empty + gold | No pits or Wumpus | Navigate, collect gold, return home |
| Pit lessons | Pits beside a certifiable route | Treat breeze as useful danger information |
| Required shoot | A pit wall with one Wumpus gate | Locate the gate by stench, shoot, and cross |

The required-shoot set also contains worked action sequences. Some training
episodes follow these demonstrations and store the resulting transitions in
the ordinary replay buffer. This is needed because randomly discovering the
entire shoot, cross, collect, and return sequence is extremely unlikely.
Evaluation is still greedy and unguided: the teacher is never available when
success rates are measured.

The final rehearsal stage uses three unseen random boards for every lesson
board. This favors generalization while periodically reminding the replay
buffer about rare shooting behavior.
