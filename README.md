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

# Recommended: imitate the expert, correct policy mistakes with DAgger,
# then fine-tune with DQN:
python -m wumpus_rl.train \
  --episodes 5000 \
  --lesson-curriculum \
  --death-reward -25 \
  --expert-pretrain-episodes 500 \
  --expert-pretrain-steps 2000 \
  --dagger-rounds 3 \
  --dagger-episodes-per-round 250 \
  --dagger-steps-per-round 1000 \
  --save-expert-dataset datasets/wumpus_dagger.npz \
  --output checkpoints/wumpus_death25_dqn.npz
```

The first equal-budget curriculum experiment was worse than vanilla training.
The newer lesson curriculum learns all three required-shoot boards in tested
seeds, although results still vary on the pit lessons and unseen boards. Adding
expert behavior cloning raised three-seed mean success to 93.1%. Adding DAgger
raised it to 94.6%; using the measured `-25` death reward raised it to 95.0%
while retaining every lesson plus `hard1`. See
[`EXPERIMENTS.md`](EXPERIMENTS.md) for the measured results and interpretation.

Training writes `checkpoints/wumpus_dqn.npz`. Watch one greedy episode with:

```bash
python -m wumpus_rl.play checkpoints/wumpus_dqn.npz --seed 42
```

For a fixed-board checkpoint, pass the same `--board-file` to `play`.

Run the common random holdout plus all lesson and `hard1` checks with:

```bash
python -m wumpus_rl.benchmark checkpoints/wumpus_death25_dqn.npz \
  --death-reward -25
```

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
| Die | -100 fixed terminal reward |
| Return home with gold | +100 total |

`--death-reward` changes the fixed reward on the terminal death transition.
Rewards earned on earlier transitions remain part of the episode return. For
example, a `+1` safe move followed by death at the default setting produces an
episode return of `-99`, not `-100`.

The default remains `-100` for conservative behavior. In the measured runs,
`-25` slightly improved completion and preserved all fixed lessons; `-50`
performed best on random boards but caused two models to forget one pit lesson.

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

The required-shoot set also contains readable reference solutions. During
training, live demonstrations now come from the percept-only expert described
below, which replans after every observation instead of blindly replaying a
script. This is needed because randomly discovering the entire shoot, cross,
collect, and return sequence is extremely unlikely. Evaluation is still greedy
and unguided: the teacher is never available when success rates are measured.

The final rehearsal stage uses three unseen random boards for every lesson
board. This favors generalization while periodically reminding the replay
buffer about rare shooting behavior.

### Logical expert and behavior cloning

[`wumpus_rl/expert.py`](wumpus_rl/expert.py) implements a conservative expert
that sees exactly the same observation as the DQN. It never reads hidden pit,
Wumpus, or gold locations. It:

- combines breeze, stench, and glitter constraints across visited squares;
- enters only squares proven safe under every remaining possibility;
- replans after each atomic action;
- minimizes primitive turns and forward actions using `(position, heading)`;
- shoots only a uniquely identified Wumpus when no safe frontier remains;
- reports `no safe progress` instead of guessing.

Generate a reusable demonstration dataset with:

```bash
python -m wumpus_rl.demonstrations \
  --episodes 500 \
  --output datasets/wumpus_expert.npz
```

Each row stores the observation, preferred expert action, reward, next
observation, terminal flag, and all actions certified safe.

Reuse that exact dataset during training with:

```bash
python -m wumpus_rl.train \
  --episodes 5000 \
  --lesson-curriculum \
  --expert-dataset datasets/wumpus_expert.npz \
  --output checkpoints/wumpus_expert_dqn.npz
```

When `--expert-pretrain-episodes` is nonzero, training first uses supervised
behavior cloning: the network is directly trained to rank the expert action
highest. A second loss also teaches it to put its probability on the entire
expert-certified safe set instead of an unsafe move or shot.

With `--dagger-rounds`, the partially trained network then plays boards and the
expert labels the states that the network actually reaches, including recovery
states absent from perfect demonstrations. The measured configuration runs
three rounds, executing an expert action with probabilities 0.5, 0.25, and
0.125. DAgger correction rows are used only as supervised labels; they are not
inserted into DQN replay as if the expert action had actually happened.

Expert-executed demonstrations seed replay memory. By default, every later DQN
update is followed by one imitation update over the full aggregated dataset;
weaker retention caused DQN to forget rare shooting and `hard1` behavior.

`--safety-shield` can additionally mask uncertified forward moves and shots
during training, evaluation, or `play`. It guarantees the policy will not
deliberately enter an unverified square, but it can convert a potential death
into a timeout if the network keeps choosing turns. On the best measured `-25`
model, the shield raised success from 95.5% to 96.3% while eliminating deaths.
The main comparison table in [`EXPERIMENTS.md`](EXPERIMENTS.md) remains
unshielded so it measures what each network learned by itself.
