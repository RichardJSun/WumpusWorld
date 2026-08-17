"""Command-line training loop for the NumPy DQN.

Run this module directly to see periodic reward, success-rate, exploration, and
loss measurements:

    python -m wumpus_rl.train --episodes 10000
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .demonstrations import (
    DemonstrationDataset,
    collect_dagger_labels,
    generate_demonstrations,
)
from .dqn import DQNAgent, ReplayBuffer, linear_epsilon
from .env import Action, WumpusWorldEnv
from .expert import ExpertDecision, NoGuessExpert
from .scenarios import (
    ALL_LESSON_BOARDS,
    EMPTY_GOLD_BOARDS,
    PIT_LESSON_BOARDS,
    SHOOT_REQUIRED_BOARDS,
    Board,
)


# A simple board teaches "get gold and return home" before random hazards are
# introduced. The start is H in the bottom-left, facing north.
STARTER_BOARD = (
    "WEEE",
    "EEGE",
    "EEEE",
    "HEEE",
)


@dataclass(frozen=True)
class CurriculumStage:
    """One portion of training with a particular board distribution."""

    name: str
    start_episode: int
    end_episode: int
    pit_probability: float
    board: tuple[str, ...] | None = None
    boards: tuple[Board, ...] | None = None
    mix_random: bool = False
    demonstration_probability: float = 0.0
    start_epsilon: float = 1.0
    end_epsilon: float = 0.05


def build_curriculum(
    total_episodes: int,
    final_pit_probability: float,
) -> tuple[CurriculumStage, ...]:
    """Divide one fixed episode budget into progressively harder stages.

    The final 50% of the budget uses the real target environment. This matters
    for a fair comparison: curriculum and vanilla training receive the same
    total number of episodes.
    """

    if total_episodes < 4:
        raise ValueError("curriculum training requires at least 4 episodes")

    fixed_end = max(1, round(total_episodes * 0.10))
    no_pits_end = max(fixed_end + 1, round(total_episodes * 0.30))
    low_pits_end = max(no_pits_end + 1, round(total_episodes * 0.50))
    low_pit_probability = min(0.05, final_pit_probability)

    return (
        CurriculumStage(
            "fixed-board",
            1,
            fixed_end,
            pit_probability=0.0,
            board=STARTER_BOARD,
            start_epsilon=1.0,
            end_epsilon=0.20,
        ),
        CurriculumStage(
            "random-no-pits",
            fixed_end + 1,
            no_pits_end,
            pit_probability=0.0,
            start_epsilon=0.60,
            end_epsilon=0.15,
        ),
        CurriculumStage(
            "random-low-pits",
            no_pits_end + 1,
            low_pits_end,
            pit_probability=low_pit_probability,
            start_epsilon=0.50,
            end_epsilon=0.10,
        ),
        CurriculumStage(
            "full-difficulty",
            low_pits_end + 1,
            total_episodes,
            pit_probability=final_pit_probability,
            start_epsilon=0.40,
            end_epsilon=0.05,
        ),
    )


def build_lesson_curriculum(
    total_episodes: int,
    final_pit_probability: float,
) -> tuple[CurriculumStage, ...]:
    """Teach navigation, pits, and shooting, then rehearse with random boards."""

    if total_episodes < 4:
        raise ValueError("lesson curriculum requires at least 4 episodes")

    empty_end = max(1, round(total_episodes * 0.10))
    pits_end = max(empty_end + 1, round(total_episodes * 0.30))
    shooting_end = max(pits_end + 1, round(total_episodes * 0.60))

    return (
        CurriculumStage(
            "empty-gold-lessons",
            1,
            empty_end,
            pit_probability=0.0,
            boards=EMPTY_GOLD_BOARDS,
            start_epsilon=1.0,
            end_epsilon=0.20,
        ),
        CurriculumStage(
            "pit-lessons",
            empty_end + 1,
            pits_end,
            pit_probability=0.0,
            boards=PIT_LESSON_BOARDS,
            start_epsilon=0.70,
            end_epsilon=0.15,
        ),
        CurriculumStage(
            "shoot-required-lessons",
            pits_end + 1,
            shooting_end,
            pit_probability=0.0,
            boards=SHOOT_REQUIRED_BOARDS,
            # Half of these episodes initially show a worked solution. Random
            # exploration almost never discovers the entire shoot-cross-gold-
            # return sequence, so it otherwise has no successful experience
            # from which to propagate the delayed rewards.
            demonstration_probability=0.50,
            start_epsilon=0.80,
            end_epsilon=0.15,
        ),
        CurriculumStage(
            "mixed-rehearsal",
            shooting_end + 1,
            total_episodes,
            pit_probability=final_pit_probability,
            boards=ALL_LESSON_BOARDS,
            mix_random=True,
            # Occasional rehearsal prevents the rare SHOOT action from being
            # forgotten while random-board skills are consolidated.
            demonstration_probability=0.10,
            start_epsilon=0.40,
            end_epsilon=0.05,
        ),
    )


def stage_for_episode(
    stages: tuple[CurriculumStage, ...],
    episode: int,
) -> CurriculumStage:
    """Return the curriculum stage containing this 1-based episode."""

    for stage in stages:
        if stage.start_episode <= episode <= stage.end_episode:
            return stage
    raise ValueError(f"episode {episode} is outside the curriculum")


def environment_for_stage(
    stage: CurriculumStage,
    max_steps: int,
    turn_spam_penalty: float,
    revisit_move_reward: float,
    episode: int,
    death_reward: float = -100.0,
) -> WumpusWorldEnv:
    board = stage.board
    if stage.boards is not None:
        offset = episode - stage.start_episode
        # Mixed rehearsal spends three episodes on unseen random boards for
        # each lesson-board reminder. This keeps generalization as the primary
        # objective without entirely forgetting rare behaviors such as SHOOT.
        if stage.mix_random and offset % 4 != 3:
            board = None
        else:
            lesson_index = offset // 4 if stage.mix_random else offset
            board = stage.boards[lesson_index % len(stage.boards)]

    return WumpusWorldEnv(
        pit_probability=stage.pit_probability,
        max_steps=max_steps,
        death_reward=death_reward,
        turn_spam_penalty=turn_spam_penalty,
        revisit_move_reward=revisit_move_reward,
        board=board,
    )


def curriculum_epsilon(stage: CurriculumStage, episode: int) -> float:
    """Decay exploration within a stage, then restart it at the next stage.

    A newly introduced hazard changes which actions are useful. Restarting
    exploration gives the agent a chance to discover those changed outcomes
    instead of greedily repeating its easy-stage policy.
    """

    stage_length = max(stage.end_episode - stage.start_episode, 1)
    progress = (episode - stage.start_episode) / stage_length
    return stage.start_epsilon + progress * (
        stage.end_epsilon - stage.start_epsilon
    )


def read_board(path: str) -> tuple[str, ...]:
    rows = tuple(
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    return rows


def evaluate(
    agent: DQNAgent,
    episodes: int,
    seed: int,
    *,
    board: tuple[str, ...] | None,
    pit_probability: float,
    max_steps: int,
    turn_spam_penalty: float,
    revisit_move_reward: float,
    death_reward: float = -100.0,
    safety_shield: bool = False,
) -> tuple[float, float]:
    """Measure a greedy policy without exploration or weight updates."""

    env = WumpusWorldEnv(
        board=board,
        pit_probability=pit_probability,
        max_steps=max_steps,
        death_reward=death_reward,
        turn_spam_penalty=turn_spam_penalty,
        revisit_move_reward=revisit_move_reward,
    )
    successes = 0
    returns: list[float] = []
    for episode in range(episodes):
        # A different seed produces an unseen random board for each episode.
        observation, _ = env.reset(seed=seed + episode)
        shield = NoGuessExpert(size=env.size) if safety_shield else None
        episode_return = 0.0
        while True:
            shield_decision, action_mask = safety_decision_and_mask(
                shield, observation, env.action_space.n
            )
            action = agent.act(observation, action_mask=action_mask)
            if shield is not None and shield_decision is not None:
                shield.record_action(Action(action), shield_decision)
            observation, reward, terminated, truncated, info = env.step(
                # epsilon defaults to zero, so evaluation is fully greedy.
                action
            )
            episode_return += reward
            if terminated or truncated:
                successes += int(info["is_success"])
                returns.append(episode_return)
                break
    return successes / episodes, float(np.mean(returns))


def safety_decision_and_mask(
    shield: NoGuessExpert | None,
    observation: np.ndarray,
    action_count: int,
) -> tuple[ExpertDecision | None, np.ndarray | None]:
    """Translate the expert's certified actions into a DQN action mask."""

    if shield is None:
        return None, None
    decision = shield.decide(observation)
    mask = np.zeros(action_count, dtype=bool)
    for action in decision.safe_actions:
        mask[int(action)] = True
    return decision, mask


def train_imitation_steps(
    agent: DQNAgent,
    demonstrations: DemonstrationDataset,
    steps: int,
    batch_size: int,
    unsafe_action_weight: float,
    rng: np.random.Generator,
) -> float:
    """Run a requested number of safe-action-aware supervised updates."""

    loss = float("nan")
    for _ in range(steps):
        observations, actions, safe_masks = demonstrations.sample(
            batch_size, rng
        )
        loss = agent.learn_from_demonstrations(
            observations,
            actions,
            safe_masks,
            unsafe_action_weight,
        )
    return loss


def train(args: argparse.Namespace) -> tuple[float, float]:
    if args.expert_pretrain_episodes < 0:
        raise ValueError("--expert-pretrain-episodes must be non-negative")
    if args.expert_pretrain_steps < 0:
        raise ValueError("--expert-pretrain-steps must be non-negative")
    if not 0.0 <= args.expert_retention_probability <= 1.0:
        raise ValueError("--expert-retention-probability must be in [0, 1]")
    if args.unsafe_action_weight < 0.0:
        raise ValueError("--unsafe-action-weight must be non-negative")
    if args.dagger_rounds < 0:
        raise ValueError("--dagger-rounds must be non-negative")
    if args.dagger_episodes_per_round < 1:
        raise ValueError("--dagger-episodes-per-round must be positive")
    if args.dagger_steps_per_round < 0:
        raise ValueError("--dagger-steps-per-round must be non-negative")
    if not 0.0 <= args.dagger_initial_expert_probability <= 1.0:
        raise ValueError(
            "--dagger-initial-expert-probability must be in [0, 1]"
        )
    if (
        args.expert_dataset is not None
        and args.expert_pretrain_episodes > 0
    ):
        raise ValueError(
            "choose either --expert-dataset or --expert-pretrain-episodes"
        )
    if args.dagger_rounds > 0 and (
        args.expert_dataset is None and args.expert_pretrain_episodes == 0
    ):
        raise ValueError("DAgger requires an expert dataset or pretraining episodes")
    if args.curriculum and args.lesson_curriculum:
        raise ValueError("choose either --curriculum or --lesson-curriculum")
    if (args.curriculum or args.lesson_curriculum) and args.board_file is not None:
        raise ValueError("curriculum training cannot be combined with --board-file")

    if args.lesson_curriculum:
        stages = build_lesson_curriculum(args.episodes, args.pit_probability)
    elif args.curriculum:
        stages = build_curriculum(args.episodes, args.pit_probability)
    else:
        stages = None
    current_stage = stage_for_episode(stages, 1) if stages is not None else None
    env = (
        environment_for_stage(
            current_stage,
            args.max_steps,
            args.turn_spam_penalty,
            args.revisit_move_reward,
            1,
            death_reward=args.death_reward,
        )
        if current_stage is not None
        else WumpusWorldEnv(
            pit_probability=args.pit_probability,
            max_steps=args.max_steps,
            death_reward=args.death_reward,
            turn_spam_penalty=args.turn_spam_penalty,
            revisit_move_reward=args.revisit_move_reward,
            board=args.board_file,
        )
    )
    # Reset once so Gymnasium initializes the environment and we can read the
    # neural network's input/output sizes from its declared spaces.
    env.reset(seed=args.seed)
    observation_dim = int(env.observation_space.shape[0])
    action_dim = env.action_space.n
    agent = DQNAgent(
        observation_dim,
        action_dim,
        seed=args.seed,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
    )
    replay = ReplayBuffer(args.replay_size, observation_dim)
    rng = np.random.default_rng(args.seed)
    demonstrations: DemonstrationDataset | None = None
    last_imitation_loss = float("nan")
    if args.expert_dataset is not None:
        demonstrations = DemonstrationDataset.load(args.expert_dataset)
        print(
            f"loaded_expert_dataset={args.expert_dataset} "
            f"episodes={demonstrations.episode_count}",
            flush=True,
        )
    elif args.expert_pretrain_episodes > 0:
        print(
            f"generating_expert_demonstrations="
            f"{args.expert_pretrain_episodes}",
            flush=True,
        )
        demonstrations = generate_demonstrations(
            args.expert_pretrain_episodes,
            seed=args.seed + 3_000_000,
            pit_probability=args.pit_probability,
            max_steps=args.max_steps,
            death_reward=args.death_reward,
            turn_spam_penalty=args.turn_spam_penalty,
            revisit_move_reward=args.revisit_move_reward,
        )

    if demonstrations is not None:
        # This is the RL analogue of supervised fine-tuning: repeatedly show
        # an observation and directly train the expert's action to receive the
        # largest network output. No rewards are needed for these updates.
        last_imitation_loss = train_imitation_steps(
            agent,
            demonstrations,
            args.expert_pretrain_steps,
            args.batch_size,
            args.unsafe_action_weight,
            rng,
        )
        agent.update_target()
        accuracy = agent.imitation_accuracy(
            demonstrations.observations,
            demonstrations.actions,
        )
        safe_accuracy = agent.safe_action_accuracy(
            demonstrations.observations,
            demonstrations.safe_action_masks,
        )
        print(
            f"expert_transitions={demonstrations.size} "
            f"pretrain_steps={args.expert_pretrain_steps} "
            f"imitation_loss={last_imitation_loss:.4f} "
            f"preferred_accuracy={accuracy:.1%} "
            f"safe_accuracy={safe_accuracy:.1%}",
            flush=True,
        )

        for dagger_round in range(args.dagger_rounds):
            expert_probability = (
                args.dagger_initial_expert_probability
                * (0.5 ** dagger_round)
            )
            collection = collect_dagger_labels(
                agent,
                args.dagger_episodes_per_round,
                seed=(
                    args.seed
                    + 4_000_000
                    + dagger_round * args.dagger_episodes_per_round
                ),
                expert_action_probability=expert_probability,
                pit_probability=args.pit_probability,
                max_steps=args.max_steps,
                death_reward=args.death_reward,
                turn_spam_penalty=args.turn_spam_penalty,
                revisit_move_reward=args.revisit_move_reward,
            )
            new_labels = collection.dataset.size
            demonstrations = demonstrations.extend(collection.dataset)
            last_imitation_loss = train_imitation_steps(
                agent,
                demonstrations,
                args.dagger_steps_per_round,
                args.batch_size,
                args.unsafe_action_weight,
                rng,
            )
            accuracy = agent.imitation_accuracy(
                demonstrations.observations,
                demonstrations.actions,
            )
            safe_accuracy = agent.safe_action_accuracy(
                demonstrations.observations,
                demonstrations.safe_action_masks,
            )
            readable_outcomes = ",".join(
                f"{name}:{count}"
                for name, count in sorted(collection.outcomes.items())
            )
            print(
                f"dagger_round={dagger_round + 1} "
                f"expert_probability={expert_probability:.3f} "
                f"new_labels={new_labels} total_labels={demonstrations.size} "
                f"rollout_outcomes={readable_outcomes} "
                f"imitation_loss={last_imitation_loss:.4f} "
                f"preferred_accuracy={accuracy:.1%} "
                f"safe_accuracy={safe_accuracy:.1%}",
                flush=True,
            )
            agent.update_target()

        # Only rows actually executed by the expert are valid Bellman replay
        # transitions. DAgger-only correction labels are excluded by replay_mask.
        demonstrations.add_to_replay(replay)
        if args.save_expert_dataset is not None:
            demonstrations.save(args.save_expert_dataset)
            print(
                f"saved_expert_dataset={args.save_expert_dataset}",
                flush=True,
            )

    recent_returns: deque[float] = deque(maxlen=100)
    recent_successes: deque[float] = deque(maxlen=100)
    global_step = 0
    last_loss = float("nan")

    # One episode is one complete attempt to find the gold and return home.
    for episode in range(1, args.episodes + 1):
        if stages is not None:
            desired_stage = stage_for_episode(stages, episode)
            stage_changed = desired_stage != current_stage
            if stage_changed:
                current_stage = desired_stage
                # These rolling metrics should describe the new stage rather
                # than mixing its results with the previous easier stage.
                recent_returns.clear()
                recent_successes.clear()
            if stage_changed or current_stage.boards is not None:
                # Dataset stages rotate boards every episode. Legacy random or
                # fixed stages can reuse the same environment object.
                env = environment_for_stage(
                    current_stage,
                    args.max_steps,
                    args.turn_spam_penalty,
                    args.revisit_move_reward,
                    episode,
                    death_reward=args.death_reward,
                )
            if episode == current_stage.start_episode:
                if current_stage.mix_random:
                    board_kind = "lessons+random"
                elif current_stage.boards is not None:
                    board_kind = "lesson-dataset"
                elif current_stage.board is not None:
                    board_kind = "fixed"
                else:
                    board_kind = "random"
                print(
                    f"curriculum_stage={current_stage.name} "
                    f"episodes={current_stage.start_episode}-{current_stage.end_episode} "
                    f"boards={board_kind} "
                    f"pit_probability={current_stage.pit_probability:.2f}",
                    flush=True,
                )

        observation, _ = env.reset(seed=args.seed + episode)
        shield = NoGuessExpert(size=env.size) if args.safety_shield else None
        episode_return = 0.0
        demonstration_expert: NoGuessExpert | None = None
        if (
            current_stage is not None
            and env.fixed_board in SHOOT_REQUIRED_BOARDS
            and rng.random() < current_stage.demonstration_probability
        ):
            demonstration_expert = NoGuessExpert(size=env.size)
        while True:
            # Exploration starts near 100% random and gradually becomes mostly
            # greedy as the Q-value estimates improve.
            epsilon = (
                curriculum_epsilon(current_stage, episode)
                if current_stage is not None
                else linear_epsilon(
                    global_step,
                    end=args.final_epsilon,
                    decay_steps=args.exploration_steps,
                )
            )
            shield_decision, action_mask = safety_decision_and_mask(
                shield, observation, env.action_space.n
            )
            # A live no-guess teacher supplies one atomic action at a time and
            # replans from the latest percept memory. Its action is still stored
            # as ordinary DQN experience; no hidden board data reaches the
            # observation or loss.
            if demonstration_expert is not None:
                demonstration_decision = demonstration_expert.decide(
                    observation
                )
                if demonstration_decision.action is None:
                    raise RuntimeError(
                        "expert demonstration found no safe progress action"
                    )
                action = int(demonstration_decision.action)
                if action_mask is not None and not action_mask[action]:
                    raise RuntimeError(
                        "expert teachers disagreed about action safety"
                    )
                demonstration_expert.record_action(
                    Action(action), demonstration_decision
                )
            else:
                action = agent.act(observation, epsilon, action_mask)
            if shield is not None and shield_decision is not None:
                shield.record_action(Action(action), shield_decision)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store what happened. Training samples from this memory later.
            replay.add(observation, action, reward, next_observation, done)
            observation = next_observation
            episode_return += reward
            global_step += 1

            # Wait for a diverse set of experiences, then train every four game
            # steps. This avoids overfitting each transition immediately.
            if replay.size >= args.learning_starts and global_step % 4 == 0:
                last_loss = agent.learn(replay.sample(args.batch_size, rng))
                # Demonstrations live in a separate permanent dataset.
                # Continued imitation updates prevent rare actions
                # such as a justified SHOOT from disappearing as replay memory
                # fills with the agent's newer experience.
                if (
                    demonstrations is not None
                    and rng.random() < args.expert_retention_probability
                ):
                    (
                        demo_observations,
                        demo_actions,
                        demo_safe_masks,
                    ) = demonstrations.sample(args.batch_size, rng)
                    last_imitation_loss = agent.learn_from_demonstrations(
                        demo_observations,
                        demo_actions,
                        demo_safe_masks,
                        args.unsafe_action_weight,
                    )

            # A fixed target for several updates reduces feedback oscillation.
            if global_step % args.target_update == 0:
                agent.update_target()
            if done:
                recent_returns.append(episode_return)
                recent_successes.append(float(info["is_success"]))
                break

        if episode % args.log_every == 0:
            print(
                f"episode={episode:6d} step={global_step:8d} "
                f"return100={np.mean(recent_returns):7.2f} "
                f"success100={np.mean(recent_successes):6.1%} "
                f"epsilon={epsilon:.3f} loss={last_loss:.4f}",
                flush=True,
            )

        if episode % args.eval_every == 0:
            # Evaluation uses no random exploration and never modifies weights.
            # Curriculum evaluation always uses unseen full-difficulty boards,
            # even while the current training stage is easier.
            success_rate, mean_return = evaluate(
                agent,
                args.eval_episodes,
                args.seed + 1_000_000 + episode,
                board=None if stages is not None else args.board_file,
                pit_probability=args.pit_probability,
                max_steps=args.max_steps,
                death_reward=args.death_reward,
                turn_spam_penalty=args.turn_spam_penalty,
                revisit_move_reward=args.revisit_move_reward,
                safety_shield=args.safety_shield,
            )
            print(
                f"evaluation episode={episode} success={success_rate:.1%} "
                f"mean_return={mean_return:.2f}",
                flush=True,
            )
            agent.save(args.output)

    agent.save(args.output)
    success_rate, mean_return = evaluate(
        agent,
        args.eval_episodes,
        args.seed + 2_000_000,
        board=None if stages is not None else args.board_file,
        pit_probability=args.pit_probability,
        max_steps=args.max_steps,
        death_reward=args.death_reward,
        turn_spam_penalty=args.turn_spam_penalty,
        revisit_move_reward=args.revisit_move_reward,
        safety_shield=args.safety_shield,
    )
    print(f"saved={args.output}")
    print(f"final_success={success_rate:.1%} final_mean_return={mean_return:.2f}")
    return success_rate, mean_return


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train a NumPy DQN on Wumpus World")
    result.add_argument("--episodes", type=int, default=10_000)
    result.add_argument("--seed", type=int, default=7)
    result.add_argument("--pit-probability", type=float, default=0.15)
    result.add_argument("--max-steps", type=int, default=100)
    result.add_argument(
        "--death-reward",
        type=float,
        default=-100.0,
        help="fixed terminal reward for entering a pit or live Wumpus square",
    )
    result.add_argument(
        "--turn-spam-penalty",
        type=float,
        default=1.0,
        help="extra reward penalty for the third and later turn before moving",
    )
    result.add_argument(
        "--revisit-move-reward",
        type=float,
        default=0.0,
        help="reward in [-1, 0] for moving onto a previously visited square",
    )
    result.add_argument(
        "--curriculum",
        action="store_true",
        help=(
            "progress from a fixed board through no/low-pit random boards "
            "before full difficulty"
        ),
    )
    result.add_argument(
        "--lesson-curriculum",
        action="store_true",
        help=(
            "train on empty-gold, pit, and shoot-required lesson datasets, "
            "then mix lessons with random boards"
        ),
    )
    result.add_argument(
        "--board-file",
        type=read_board,
        help="train on one E/H/P/W/G board before attempting random boards",
    )
    result.add_argument("--learning-rate", type=float, default=3e-4)
    result.add_argument("--gamma", type=float, default=0.99)
    result.add_argument("--batch-size", type=int, default=64)
    result.add_argument("--replay-size", type=int, default=100_000)
    result.add_argument("--learning-starts", type=int, default=1_000)
    result.add_argument("--target-update", type=int, default=500)
    result.add_argument("--exploration-steps", type=int, default=100_000)
    result.add_argument("--final-epsilon", type=float, default=0.05)
    result.add_argument(
        "--expert-pretrain-episodes",
        type=int,
        default=0,
        help=(
            "generate this many successful percept-only expert episodes before "
            "RL; zero keeps ordinary DQN behavior"
        ),
    )
    result.add_argument(
        "--expert-dataset",
        type=Path,
        help=(
            "load a saved demonstration .npz instead of generating expert "
            "episodes during training"
        ),
    )
    result.add_argument(
        "--expert-pretrain-steps",
        type=int,
        default=2_000,
        help="supervised behavior-cloning updates before RL begins",
    )
    result.add_argument(
        "--unsafe-action-weight",
        type=float,
        default=1.0,
        help=(
            "extra imitation-loss weight that ranks all expert-certified "
            "actions above unsafe actions"
        ),
    )
    result.add_argument(
        "--dagger-rounds",
        type=int,
        default=0,
        help="rounds of neural rollout plus expert correction labels",
    )
    result.add_argument(
        "--dagger-episodes-per-round",
        type=int,
        default=250,
        help="policy rollout episodes collected in each DAgger round",
    )
    result.add_argument(
        "--dagger-steps-per-round",
        type=int,
        default=1_000,
        help="imitation updates after adding each DAgger round",
    )
    result.add_argument(
        "--dagger-initial-expert-probability",
        type=float,
        default=0.5,
        help=(
            "chance that DAgger executes the expert action in round one; "
            "the chance halves each later round"
        ),
    )
    result.add_argument(
        "--save-expert-dataset",
        type=Path,
        help="save the expert plus DAgger aggregate dataset",
    )
    result.add_argument(
        "--expert-retention-probability",
        type=float,
        default=1.0,
        help=(
            "probability of one extra imitation update after each DQN update "
            "when demonstrations are enabled; 1.0 best preserved rare expert "
            "skills in the measured runs"
        ),
    )
    result.add_argument(
        "--safety-shield",
        action="store_true",
        help=(
            "mask forward/shoot actions unless the no-guess expert certifies "
            "them; turns remain available"
        ),
    )
    result.add_argument("--log-every", type=int, default=100)
    result.add_argument("--eval-every", type=int, default=500)
    result.add_argument("--eval-episodes", type=int, default=200)
    result.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/wumpus_dqn.npz"),
    )
    return result


if __name__ == "__main__":
    train(parser().parse_args())
