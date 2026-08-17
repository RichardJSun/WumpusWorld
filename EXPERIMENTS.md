# Reinforcement-learning experiments

This file records comparable experiments, including negative results. A
curriculum should not be assumed to help merely because its stages sound
reasonable.

## 2026-07-28: Vanilla DQN versus staged curriculum

### Question

Does progressing from easy boards to the full environment improve greedy
success on unseen full-difficulty boards?

### Controlled setup

Both variants used:

- 5,000 total training episodes;
- the same DQN architecture and hyperparameters;
- seeds 7, 17, and 27;
- 500 unseen evaluation episodes per seed;
- full-difficulty evaluation with 15% pit probability;
- boards guaranteed to contain a no-guess quiet path from home to gold;
- greedy evaluation (`epsilon = 0`).

The curriculum divided the same 5,000-episode budget into:

| Stage | Episodes | Training distribution |
|---|---:|---|
| Fixed board | 500 | One board |
| No pits | 1,000 | Random boards, 0% pits |
| Low pits | 1,000 | Random boards, 5% pits |
| Full difficulty | 2,500 | Random boards, 15% pits |

Exploration was restarted and decayed within each stage. Network weights and
replay memory were retained across stage transitions.

### Commands

Vanilla:

```bash
python -m wumpus_rl.train \
  --episodes 5000 \
  --seed SEED \
  --eval-episodes 500
```

Curriculum:

```bash
python -m wumpus_rl.train \
  --episodes 5000 \
  --seed SEED \
  --curriculum \
  --eval-episodes 500
```

### Results

| Seed | Vanilla success | Curriculum success | Vanilla mean return | Curriculum mean return |
|---:|---:|---:|---:|---:|
| 7 | 68.0% | 46.4% | 46.23 | 1.87 |
| 17 | 63.0% | 44.4% | 37.54 | -3.15 |
| 27 | 61.4% | 34.6% | 34.93 | -25.71 |
| **Mean** | **64.1%** | **41.8%** | **39.57** | **-9.00** |

The curriculum reduced mean success by about 22.3 percentage points. It did not
improve this DQN under an equal episode budget.

An earlier version of the generator guaranteed only that a physical safe path
existed; it could still present percepts that forced the agent to guess. On that
older distribution, vanilla and curriculum success averaged 19.0% and 10.9%,
respectively. Those figures are not directly comparable to the current
environment, but the large increase after removing forced guesses confirms that
epistemic solvability matters to learnability.

### Interpretation

The easier stages appear to cause negative transfer:

- no-pit boards reward movement policies that are unsafe after pits appear;
- only half of the curriculum budget uses the actual target distribution;
- exploratory actions sometimes rescued training episodes, but the final
  greedy policy was substantially weaker;
- replay and network weights retain lessons from distributions that no longer
  match evaluation.

This result does not show that every curriculum must fail. It shows that this
particular abrupt, staged curriculum is worse than training directly on the
target distribution.

Reasonable follow-up experiments include:

1. mix easy and full-difficulty boards instead of replacing one distribution
   with another;
2. shorten the easy stages and devote more of the budget to full difficulty;
3. compare Double DQN with the same data to reduce Q-value overestimation;
4. report confidence intervals over more training seeds.

## 2026-07-28: Consecutive-turn penalty

### Question

Can an extra penalty after two consecutive turns reduce deterministic spinning
without unnecessarily punishing a normal 90° or 180° direction change?

The turn streak was added to the observation. Turns one and two retain the
normal `-1` action cost. Every later turn receives an additional penalty until
the agent successfully moves. Bumping into a wall does not clear the streak.

Three penalty strengths were initially checked on seed 7. An extra `-1`
performed better than `-2` and `-3`, so `-1` was evaluated across all three
seeds.

### Common 1,000-board holdout

| Seed | No extra penalty success | `-1` penalty success | `-1` death | `-1` timeout | `-1` turn actions |
|---:|---:|---:|---:|---:|---:|
| 7 | 69.5% | 79.3% | 9.5% | 11.2% | 44.8% |
| 17 | 63.9% | 78.2% | 15.1% | 6.7% | 43.9% |
| 27 | 62.6% | 68.5% | 15.7% | 15.8% | 54.1% |
| **Mean** | **65.3%** | **75.3%** | **13.4%** | **11.2%** | **47.6%** |

Before the penalty, about 84.7% of actions were turns and 30.4% of episodes
timed out. The `-1` penalty reduced both sharply and improved average success by
10 percentage points.

Deaths increased from about 4.2% to 13.4%, so the reward introduces a real
tradeoff: the policy is less indecisive but more willing to move. A logical
safety mask would be needed if unsafe forward moves must be prohibited rather
than merely discouraged.

## 2026-07-28: Two-phase exploration and return reward

The first-safe-visit bonus originally remained active after collecting gold.
It is now limited to pre-gold exploration. After gold:

- new squares receive no exploration bonus;
- killing the Wumpus receives no bonus;
- every action continues to cost at least `-1`;
- returning home adds `+100`.

Therefore, among successful safe policies, the fewest-action return has the
highest total and discounted reward.

With the `-1` turn-spam penalty and three 5,000-episode seeds, the revised
reward averaged 76.9% success on the common 1,000-board holdout, compared with
75.3% before the reward revision. Mean return increased from 62.3 to 65.1.

Successful episodes averaged 3.61 post-gold actions versus 3.46 previously, so
this small run did not demonstrate a measurable speed improvement. The reward
objective is now correct, but DQN training variance still affects the learned
route.

## 2026-07-28: Safe-square revisit reward

Backtracking through a known-safe square is necessary on boards such as
`hard1`. Three non-positive rewards were compared; positive revisit rewards are
rejected because they would permit reward farming.

### Common 1,000-board holdout

| Revisit reward | Success | Death | Timeout | Mean return | Successful steps |
|---:|---:|---:|---:|---:|---:|
| -1.0 | 76.9% | 6.2% | 16.9% | 65.10 | 9.99 |
| -0.5 | 75.9% | 16.6% | 7.5% | 65.00 | 9.33 |
| **0.0** | **77.8%** | **13.2%** | **9.1%** | **72.59** | **9.34** |

Zero is now the default. It improved mean success by 0.9 percentage points and
reduced timeouts by 7.8 points relative to `-1`. Deaths increased by 7 points,
again showing that reducing hesitation does not itself guarantee safe action
selection.

On focused `hard1` training, none of the variants learned a greedy solution in
5,000 episodes. Revisit cost was therefore not its primary bottleneck: the
agent received almost no successful experience containing the required
Wumpus-identification, shoot, and crossing sequence. Future training needs
certified shoot-required boards or demonstrations.

## 2026-07-28: Concept lessons and required-shoot demonstrations

### Dataset

The lesson curriculum uses three boards in each category:

| Stage | Share of 10,000 episodes | Purpose |
|---|---:|---|
| Empty + gold | 10% | Navigation, gold, and return |
| Pit lessons | 20% | Safe movement around pits |
| Required shoot | 30% | Cross a pit wall through a Wumpus gate |
| Mixed rehearsal | 40% | Three random boards per lesson board |

All nine boards pass the no-guess checker. Empty and pit boards intentionally
contain no Wumpus. Each required-shoot board has a full pit wall, with the
Wumpus as its only traversable cell, so no solution can avoid shooting.

Half of the required-shoot training episodes use a complete teacher
trajectory. Ten percent of eligible shoot-board episodes during mixed
rehearsal do the same. The teacher action is stored as normal replay experience;
the observation still excludes the hidden board and the Bellman update is
unchanged. Greedy evaluation never uses teacher actions.

### Command

```bash
python -m wumpus_rl.train \
  --episodes 10000 \
  --seed SEED \
  --lesson-curriculum \
  --eval-episodes 500 \
  --output checkpoints/wumpus_lessons.npz
```

### Common 1,000-random-board holdout and lesson checks

| Seed | Random success | Death | Timeout | Empty | Pits | Required shoot |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 70.3% | 4.2% | 25.5% | 3/3 | 3/3 | 3/3 |
| 17 | 80.0% | 7.6% | 12.4% | 2/3 | 1/3 | 3/3 |
| **Mean** | **75.2%** | **5.9%** | **19.0%** | **2.5/3** | **2/3** | **3/3** |

Both greedy policies learned to shoot exactly once and solve every
required-shoot lesson. That is the main success of this curriculum. Seed 7
retained every individual lesson, while seed 17 generalized better to random
boards but forgot some empty and pit layouts. The difference is a useful
warning that two seeds are enough for a smoke test, not a statistically strong
claim.

Neither policy solved `hard1`; both timed out after shooting. The lesson set
therefore teaches the shoot-and-cross behavior, but does not yet teach the full
sequence of deductions and backtracking needed by that distinct board. A next
experiment should add intermediate inference lessons or use a recurrent model,
then evaluate on held-out shoot-required layouts rather than only the three
training examples.

## 2026-07-29: Percept-only expert and behavior cloning

### Method

A new logical expert derives its decisions only from the same 74-value
observation given to the DQN. It combines percept constraints, enters only
provably safe squares, replans after every atomic action, minimizes actions over
`(position, heading)`, and shoots only a uniquely identified Wumpus when safe
exploration is exhausted.

The expert itself solved all 1,000 common holdout boards with no deaths or
timeouts, averaging 10.35 actions and requiring at most 31.

Each run generated 500 expert episodes:

- six random quiet-path boards per eight episodes;
- one rotating lesson board per eight episodes;
- one `hard1` episode per eight episodes.

This produced approximately 6,300 transitions. The network received 2,000
cross-entropy behavior-cloning updates, then 5,000 ordinary lesson-curriculum
episodes. Every DQN update was followed by one expert-label update so uncommon
expert behavior would not be forgotten. Greedy evaluation used no expert and
no safety shield.

### Command

```bash
python -m wumpus_rl.train \
  --episodes 5000 \
  --seed SEED \
  --lesson-curriculum \
  --expert-pretrain-episodes 500 \
  --expert-pretrain-steps 2000 \
  --eval-episodes 500 \
  --output checkpoints/wumpus_expert_dqn.npz
```

### Common 1,000-board holdout

| Seed | Success | Death | Timeout | Mean return | Lessons | `hard1` |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 92.8% | 2.5% | 4.7% | 100.06 | 9/9 | 22-step success |
| 17 | 94.4% | 2.3% | 3.3% | 104.06 | 9/9 | 22-step success |
| 27 | 92.1% | 3.5% | 4.4% | 97.83 | 9/9 | 22-step success |
| **Mean** | **93.1%** | **2.8%** | **4.1%** | **100.65** | **9/9** | **success** |

The earlier reward-tuned DQN averaged 77.8% on this holdout, and the
10,000-episode lesson curriculum averaged 75.2%. The expert-trained model
therefore improved success by roughly 15 points while using only 5,000 RL
episodes. It also solved every shooting lesson with exactly one arrow.

### Ablations and interpretation

Behavior cloning alone reached 99.3% training-label accuracy, 87.0% random
success, and solved every lesson plus `hard1`. It is already a strong policy.

With an imitation update after only 25% of DQN updates, seed 7 fell to 83.8%
random success and forgot every required-shoot board plus `hard1`. The problem
was not insufficient expert data; reward-based fine-tuning overwrote rare
expert decisions. Matching every DQN update with one imitation update raised
the same seed to 92.8% and restored all fixed-board skills.

Applying the optional logical safety shield to the best seed-17 checkpoint
raised success from 94.4% to 95.2%, eliminated deaths, and produced 4.8%
timeouts. A shield can convert an unsafe move into a chance to recover, but it
is still a strict safety mechanism rather than a substitute for learning a
progress-making policy.

## 2026-07-29: Safe-action loss and DAgger corrections

### Method

Perfect expert trajectories do not contain many recovery states: the expert
rarely makes the mistakes that put a neural policy off its preferred route.
This experiment keeps the original preferred-action cross-entropy loss and
adds two changes:

- a safe-mass loss additionally moves probability away from actions the
  logical expert cannot certify;
- three DAgger rounds let the current neural policy play 250 episodes, ask the
  expert to label every reached observation, aggregate those labels, and apply
  1,000 more imitation updates per round.

The probability of executing the expert action during the three collection
rounds was 0.5, 0.25, and 0.125. Final evaluation was greedy and unshielded, so
neither the expert nor an action mask was available to the model.

DAgger rows are imitation labels only. They are marked separately from
expert-executed transitions and never inserted into Bellman replay with a
reward belonging to a different action.

### Command

```bash
python -m wumpus_rl.train \
  --episodes 5000 \
  --seed SEED \
  --lesson-curriculum \
  --expert-pretrain-episodes 500 \
  --expert-pretrain-steps 2000 \
  --unsafe-action-weight 1 \
  --dagger-rounds 3 \
  --dagger-episodes-per-round 250 \
  --dagger-steps-per-round 1000 \
  --dagger-initial-expert-probability 0.5 \
  --output checkpoints/wumpus_dagger_dqn.npz
```

### Common 1,000-board holdout

| Seed | Success | Death | Timeout | Mean return | Lessons | `hard1` |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 95.1% | 1.8% | 3.1% | 105.48 | 9/9 | 22-step success |
| 17 | 93.4% | 1.3% | 5.3% | 101.67 | 9/9 | 22-step success |
| 27 | 95.3% | 1.1% | 3.6% | 106.16 | 9/9 | 22-step success |
| **Mean** | **94.6%** | **1.4%** | **4.0%** | **104.44** | **9/9** | **success** |

Compared with expert behavior cloning plus DQN, DAgger improved mean success
from 93.1% to 94.6%, cut deaths from 2.8% to 1.4%, and raised mean return from
100.65 to 104.44. Timeout frequency was nearly unchanged.

The seed-7 safe-action-loss control without DAgger reached 91.9% success, 3.2%
death, and 4.9% timeout. The matching DAgger model reached 95.1%, 1.8%, and
3.1%. This indicates that merely reshaping the imitation loss was not enough;
labeling states from the learner's own distribution supplied the measured
improvement.

The best unshielded seed was seed 27 at 95.3%. Adding the optional safety
shield raised it to 95.7%, eliminated deaths, and changed the remaining 4.3%
to timeouts.

## 2026-08-17: Death-reward magnitude

### What the assignment means

The environment returns one reward per action. `reward = -100` fixes the final
death transition at `-100`; it does not replace rewards from previous actions.
For example, a `+1` safe exploration step followed by death has an episode
return of `-99`. Changing the line to `reward -= 100` would only make the final
transition `-101` because that action starts at `-1`.

The terminal value is now configurable with `--death-reward`. Positive values
are rejected. The historical `-100` remains the conservative default.

A loose upper bound for a successful 4x4 episode is about `+143`: `+100` for
returning home, `+19` on the gold step, at most fourteen `+1` first visits, and
`+10` net for a useful Wumpus shot, before unavoidable turn costs. This makes
`-25` and `-50` meaningfully smaller risks than `-100`, unlike `-101`.

### Three-seed common holdout

All models used the same 5,000-episode DAgger configuration and were evaluated
greedily on the same 1,000 random boards per seed. Mean return is omitted
because changing the death reward changes the return scale itself.

| Death reward | Success | Death | Timeout | Fixed lessons across seeds | `hard1` |
|---:|---:|---:|---:|---:|---:|
| -100 | 94.6% | 1.4% | 4.0% | 27/27 | 3/3 |
| -50 | **95.2%** | **1.1%** | 3.7% | 25/27 | 3/3 |
| -25 | 95.0% | 1.7% | **3.3%** | **27/27** | 3/3 |

The lower penalties modestly encouraged completion. `-50` had the best random
board average and lowest death rate, but seed 7 and seed 17 each timed out on
one pit lesson. `-25` converted more timeouts into completions while preserving
all lessons, at the cost of 0.3 percentage points more deaths than `-100`.

For that reason, `-25` is the completion-oriented recommendation, while
`-100` remains the safer default. The result is not monotonic: neural training
noise and approximation mean that a smaller penalty does not mechanically
produce a fixed increase in either exploration or deaths.

The best `-25` seed reached 95.5% unshielded. Its optional safety-shield result
was 96.3% success, zero deaths, and 3.7% timeouts.
