import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from gymnasium.utils.env_checker import check_env

from wumpus_rl.demonstrations import (
    DemonstrationDataset,
    collect_dagger_labels,
    generate_demonstrations,
)
from wumpus_rl.dqn import DQNAgent, ReplayBuffer
from wumpus_rl.env import Action, WumpusWorldEnv
from wumpus_rl.expert import NoGuessExpert
from wumpus_rl.scenarios import (
    ALL_LESSON_BOARDS,
    EMPTY_GOLD_BOARDS,
    PIT_LESSON_BOARDS,
    SHOOT_REQUIRED_BOARDS,
    SHOOT_REQUIRED_DEMONSTRATIONS,
)
from wumpus_rl.train import (
    build_curriculum,
    build_lesson_curriculum,
    curriculum_epsilon,
    environment_for_stage,
    stage_for_episode,
)


class WumpusWorldEnvTest(unittest.TestCase):
    def test_gymnasium_contract(self) -> None:
        check_env(WumpusWorldEnv())

    def test_reset_is_seeded(self) -> None:
        first = WumpusWorldEnv(render_mode="ansi")
        second = WumpusWorldEnv(render_mode="ansi")
        first_observation, _ = first.reset(seed=123)
        second_observation, _ = second.reset(seed=123)
        np.testing.assert_array_equal(first_observation, second_observation)
        self.assertEqual(first.render(), second.render())

    def test_random_boards_always_have_a_no_guess_safe_path(self) -> None:
        for pit_probability in (0.0, 0.05, 0.15, 0.35):
            env = WumpusWorldEnv(pit_probability=pit_probability)
            for seed in range(250):
                env.reset(seed=seed)
                self.assertTrue(
                    env.has_guaranteed_safe_path(),
                    f"failed pit_probability={pit_probability}, seed={seed}",
                )

    def test_fixed_board_without_no_guess_solution_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no certifiable no-guess solution"):
            WumpusWorldEnv(
                size=2,
                board=(
                    "WG",
                    "HP",
                ),
            )

    def test_minecraft_resource_boards_match_no_guess_expectations(self) -> None:
        board_directory = (
            Path(__file__).parents[1]
            / "Simulation"
            / "src"
            / "main"
            / "resources"
            / "assets"
            / "wumpusworld"
            / "boards"
        )
        for path in board_directory.glob("*.txt"):
            with self.subTest(board=path.name):
                board = tuple(
                    line.strip()
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
                if path.name == "hardest1.txt":
                    # Preserve the simulator's original hardest board. Unlike
                    # hard1 and test.txt, it cannot be completed while obeying
                    # the project's "never make an unsafe guess" constraint.
                    with self.assertRaisesRegex(
                        ValueError, "no certifiable no-guess solution"
                    ):
                        WumpusWorldEnv(board=board)
                else:
                    env = WumpusWorldEnv(board=board)
                    env.reset(seed=1)
                    self.assertTrue(env.has_no_guess_solution())

    def test_original_hard1_uses_safe_deduction_instead_of_a_quiet_path(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "PPGE",
                "PPEE",
                "EPEE",
                "HEWE",
            )
        )
        env.reset(seed=1)

        self.assertFalse(env.has_guaranteed_safe_path())
        self.assertTrue(env.has_no_guess_solution())

    def test_shooting_adjacent_wumpus_makes_square_safe(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "WEEE",
                "EEEE",
                "EEGE",
                "HEEE",
            )
        )
        env.reset(seed=1)
        env.step(Action.FORWARD)
        env.step(Action.FORWARD)
        _, reward, terminated, _, _ = env.step(Action.SHOOT)
        self.assertGreater(reward, 0)
        self.assertFalse(terminated)
        env.step(Action.FORWARD)
        self.assertEqual(env.position, (0, 0))

    def test_collect_gold_and_return_home_solves_episode(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "WEEE",
                "EEEE",
                "GEEE",
                "HEEE",
            )
        )
        env.reset(seed=1)
        _, reward, terminated, _, _ = env.step(Action.FORWARD)
        self.assertGreater(reward, 0)
        self.assertFalse(terminated)
        env.step(Action.TURN_RIGHT)
        env.step(Action.TURN_RIGHT)
        _, reward, terminated, truncated, info = env.step(Action.FORWARD)
        self.assertEqual(reward, 100.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["is_success"])

    def test_death_reward_is_fixed_but_earlier_progress_remains_in_return(
        self,
    ) -> None:
        env = WumpusWorldEnv(
            death_reward=-40.0,
            board=PIT_LESSON_BOARDS[0],
        )
        env.reset(seed=1)

        _, safe_reward, _, _, _ = env.step(Action.FORWARD)
        _, death_reward, terminated, _, _ = env.step(Action.FORWARD)

        self.assertEqual(safe_reward, 1.0)
        self.assertEqual(death_reward, -40.0)
        self.assertEqual(safe_reward + death_reward, -39.0)
        self.assertTrue(terminated)

    def test_positive_death_reward_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "death_reward"):
            WumpusWorldEnv(death_reward=1.0)

    def test_new_safe_square_after_gold_gets_no_exploration_bonus(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "WEEE",
                "EEEE",
                "EGEE",
                "HEEE",
            )
        )
        env.reset(seed=1)
        env.step(Action.TURN_RIGHT)
        _, pre_gold_move_reward, _, _, _ = env.step(Action.FORWARD)
        env.step(Action.TURN_LEFT)
        _, gold_reward, _, _, _ = env.step(Action.FORWARD)
        env.step(Action.TURN_RIGHT)
        _, post_gold_detour_reward, _, _, _ = env.step(Action.FORWARD)

        self.assertEqual(pre_gold_move_reward, 1.0)
        self.assertEqual(gold_reward, 19.0)
        self.assertEqual(post_gold_detour_reward, -1.0)

    def test_visited_square_move_uses_configured_reward(self) -> None:
        env = WumpusWorldEnv(
            revisit_move_reward=-0.5,
            board=(
                "WEEE",
                "EEEE",
                "GEEE",
                "HEEE",
            ),
        )
        env.reset(seed=1)
        env.step(Action.FORWARD)
        env.step(Action.TURN_RIGHT)
        env.step(Action.TURN_RIGHT)
        _, reward, _, _, _ = env.step(Action.FORWARD)

        self.assertEqual(reward, 99.5)

    def test_positive_revisit_reward_is_rejected_to_prevent_farming(self) -> None:
        with self.assertRaisesRegex(ValueError, "between -1 and 0"):
            WumpusWorldEnv(revisit_move_reward=0.1)

    def test_all_lesson_boards_have_certifiable_solutions(self) -> None:
        for board in ALL_LESSON_BOARDS:
            with self.subTest(board=board):
                env = WumpusWorldEnv(board=board)
                env.reset(seed=1)
                self.assertTrue(env.has_no_guess_solution())

    def test_empty_and_pit_lessons_have_no_wumpus(self) -> None:
        for board in EMPTY_GOLD_BOARDS + PIT_LESSON_BOARDS:
            with self.subTest(board=board):
                env = WumpusWorldEnv(board=board)
                env.reset(seed=1)
                self.assertIsNone(env.wumpus)
                self.assertFalse(env.wumpus_alive)

    def test_shoot_lessons_cannot_be_completed_without_crossing_wumpus(self) -> None:
        for board in SHOOT_REQUIRED_BOARDS:
            with self.subTest(board=board):
                env = WumpusWorldEnv(board=board)
                env.reset(seed=1)
                self.assertIsNotNone(env.wumpus)
                self.assertFalse(env.has_physical_path_without_shooting())
                self.assertTrue(env.has_no_guess_solution())

    def test_shoot_lesson_demonstrations_solve_every_board(self) -> None:
        for board, actions in SHOOT_REQUIRED_DEMONSTRATIONS.items():
            with self.subTest(board=board):
                env = WumpusWorldEnv(board=board)
                env.reset(seed=1)
                self.assertIn(Action.SHOOT, actions)

                for action in actions:
                    _, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break

                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertTrue(info["is_success"])

    def test_killing_wumpus_after_gold_gets_no_kill_bonus(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "EEEE",
                "EEEE",
                "EEEE",
                "HGWE",
            )
        )
        env.reset(seed=1)
        env.step(Action.TURN_RIGHT)
        env.step(Action.FORWARD)
        _, reward, terminated, _, _ = env.step(Action.SHOOT)

        self.assertTrue(env.has_gold)
        self.assertFalse(env.wumpus_alive)
        self.assertEqual(reward, -5.0)
        self.assertFalse(terminated)

    def test_third_consecutive_turn_receives_spam_penalty(self) -> None:
        env = WumpusWorldEnv(
            turn_spam_penalty=3.0,
            board=(
                "WEEE",
                "EEEE",
                "GEEE",
                "HEEE",
            ),
        )
        env.reset(seed=1)

        _, first_reward, _, _, _ = env.step(Action.TURN_RIGHT)
        _, second_reward, _, _, _ = env.step(Action.TURN_RIGHT)
        observation, third_reward, _, _, info = env.step(Action.TURN_RIGHT)

        self.assertEqual(first_reward, -1.0)
        self.assertEqual(second_reward, -1.0)
        self.assertEqual(third_reward, -4.0)
        self.assertEqual(info["turn_streak"], 3)
        self.assertEqual(observation[-1], 1.0)

    def test_successful_movement_resets_turn_streak(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "WEEE",
                "EEEE",
                "EEGE",
                "HEEE",
            )
        )
        env.reset(seed=1)
        env.step(Action.TURN_RIGHT)
        _, _, _, _, info = env.step(Action.FORWARD)

        self.assertEqual(info["turn_streak"], 0)

    def test_bumping_into_wall_does_not_clear_turn_streak(self) -> None:
        env = WumpusWorldEnv(
            board=(
                "WEEE",
                "EEEE",
                "EEGE",
                "HEEE",
            )
        )
        env.reset(seed=1)
        env.step(Action.TURN_LEFT)
        env.step(Action.FORWARD)
        _, second_turn_reward, _, _, _ = env.step(Action.TURN_LEFT)
        _, penalized_reward, _, _, info = env.step(Action.TURN_LEFT)

        self.assertEqual(second_turn_reward, -1.0)
        self.assertEqual(penalized_reward, -2.0)
        self.assertEqual(info["turn_streak"], 3)


class CurriculumTest(unittest.TestCase):
    def test_curriculum_covers_budget_and_ends_at_full_difficulty(self) -> None:
        stages = build_curriculum(1_000, final_pit_probability=0.15)

        self.assertEqual(stages[0].start_episode, 1)
        self.assertEqual(stages[-1].end_episode, 1_000)
        self.assertEqual(stages[-1].pit_probability, 0.15)
        self.assertIsNone(stages[-1].board)

        covered = [
            episode
            for stage in stages
            for episode in range(stage.start_episode, stage.end_episode + 1)
        ]
        self.assertEqual(covered, list(range(1, 1_001)))

    def test_curriculum_boundaries_select_expected_stage(self) -> None:
        stages = build_curriculum(100, final_pit_probability=0.15)

        self.assertEqual(stage_for_episode(stages, 1).name, "fixed-board")
        self.assertEqual(stage_for_episode(stages, 10).name, "fixed-board")
        self.assertEqual(stage_for_episode(stages, 11).name, "random-no-pits")
        self.assertEqual(stage_for_episode(stages, 31).name, "random-low-pits")
        self.assertEqual(stage_for_episode(stages, 51).name, "full-difficulty")
        self.assertEqual(stage_for_episode(stages, 100).name, "full-difficulty")

    def test_exploration_restarts_and_decays_within_each_stage(self) -> None:
        stages = build_curriculum(100, final_pit_probability=0.15)
        full_stage = stages[-1]

        self.assertAlmostEqual(
            curriculum_epsilon(full_stage, full_stage.start_episode),
            0.40,
        )
        self.assertAlmostEqual(
            curriculum_epsilon(full_stage, full_stage.end_episode),
            0.05,
        )
        self.assertGreater(
            curriculum_epsilon(full_stage, full_stage.start_episode),
            curriculum_epsilon(stages[-2], stages[-2].end_episode),
        )

    def test_lesson_curriculum_has_three_lessons_and_mixed_rehearsal(self) -> None:
        stages = build_lesson_curriculum(100, final_pit_probability=0.15)

        self.assertEqual(stage_for_episode(stages, 1).name, "empty-gold-lessons")
        self.assertEqual(stage_for_episode(stages, 11).name, "pit-lessons")
        self.assertEqual(
            stage_for_episode(stages, 31).name,
            "shoot-required-lessons",
        )
        mixed = stage_for_episode(stages, 61)
        self.assertEqual(mixed.name, "mixed-rehearsal")
        self.assertTrue(mixed.mix_random)

        random_env = environment_for_stage(mixed, 100, 1.0, 0.0, episode=61)
        second_random_env = environment_for_stage(
            mixed, 100, 1.0, 0.0, episode=62
        )
        lesson_env = environment_for_stage(mixed, 100, 1.0, 0.0, episode=64)
        self.assertIsNone(random_env.fixed_board)
        self.assertIsNone(second_random_env.fixed_board)
        self.assertIsNotNone(lesson_env.fixed_board)


class NoGuessExpertTest(unittest.TestCase):
    def run_expert(
        self,
        *,
        board: tuple[str, ...] | None = None,
        seed: int = 1,
    ) -> tuple[WumpusWorldEnv, list[Action], bool]:
        env = WumpusWorldEnv(board=board, pit_probability=0.15)
        observation, _ = env.reset(seed=seed)
        expert = NoGuessExpert()
        actions: list[Action] = []

        while True:
            decision = expert.decide(observation)
            self.assertIsNotNone(decision.action, decision.reason)
            action = decision.action
            assert action is not None

            if action is Action.FORWARD:
                target = env._forward_position()
                self.assertNotIn(target, env.pits)
                self.assertFalse(env.wumpus_alive and target == env.wumpus)
            elif action is Action.SHOOT:
                self.assertTrue(env.wumpus_alive)
                self.assertEqual(env._forward_position(), env.wumpus)

            actions.append(action)
            expert.record_action(action, decision)
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                return env, actions, bool(info["is_success"])

    def test_expert_safely_solves_random_boards(self) -> None:
        for seed in range(250):
            with self.subTest(seed=seed):
                _, _, success = self.run_expert(seed=seed)
                self.assertTrue(success)

    def test_expert_solves_every_lesson_without_unnecessary_shots(self) -> None:
        for board in ALL_LESSON_BOARDS:
            with self.subTest(board=board):
                _, actions, success = self.run_expert(board=board)
                self.assertTrue(success)
                if board in SHOOT_REQUIRED_BOARDS:
                    self.assertEqual(actions.count(Action.SHOOT), 1)
                else:
                    self.assertNotIn(Action.SHOOT, actions)

    def test_expert_solves_original_hard1(self) -> None:
        board = (
            "PPGE",
            "PPEE",
            "EPEE",
            "HEWE",
        )
        env, actions, success = self.run_expert(board=board)

        self.assertTrue(success)
        self.assertEqual(actions.count(Action.SHOOT), 1)
        self.assertEqual(env.steps, 22)

    def test_expert_reports_when_no_safe_progress_is_provable(self) -> None:
        env = WumpusWorldEnv(board=EMPTY_GOLD_BOARDS[0])
        observation, _ = env.reset(seed=1)
        home_x, home_y = env.start
        cells = env.size * env.size
        observation[1 * cells + home_y * env.size + home_x] = 1.0
        observation[2 * cells + home_y * env.size + home_x] = 1.0

        decision = NoGuessExpert().decide(observation)

        self.assertIsNone(decision.action)
        self.assertEqual(decision.reason, "no provably safe progress action")

    def test_wasted_arrow_does_not_make_possible_wumpus_squares_safe(self) -> None:
        env = WumpusWorldEnv(board=EMPTY_GOLD_BOARDS[0])
        observation, _ = env.reset(seed=1)
        expert = NoGuessExpert()
        decision = expert.decide(observation)
        # Deliberately simulate a neural-policy mistake rather than the
        # expert's preferred action.
        expert.record_action(Action.SHOOT, decision)
        observation, _, _, _, _ = env.step(Action.SHOOT)

        after_shot = expert.decide(observation).knowledge

        self.assertFalse(after_shot.has_arrow)
        self.assertIsNone(expert.killed_wumpus)
        self.assertTrue(after_shot.possible_wumpus)
        self.assertTrue(
            after_shot.safe.isdisjoint(after_shot.possible_wumpus)
        )


class DemonstrationLearningTest(unittest.TestCase):
    def test_generated_demonstrations_are_successful_safe_transitions(self) -> None:
        dataset = generate_demonstrations(16, seed=123)

        self.assertEqual(dataset.episode_count, 16)
        self.assertGreater(dataset.size, 16)
        self.assertEqual(dataset.observations.shape[1], 74)
        self.assertEqual(dataset.safe_action_masks.shape, (dataset.size, 4))
        chosen_are_safe = dataset.safe_action_masks[
            np.arange(dataset.size), dataset.actions
        ]
        np.testing.assert_array_equal(chosen_are_safe, np.ones(dataset.size))
        self.assertEqual(int(dataset.dones.sum()), 16)

    def test_demonstration_dataset_round_trip(self) -> None:
        original = generate_demonstrations(8, seed=321)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "expert.npz"
            original.save(path)
            loaded = DemonstrationDataset.load(path)

        self.assertEqual(loaded.episode_count, original.episode_count)
        np.testing.assert_array_equal(loaded.observations, original.observations)
        np.testing.assert_array_equal(loaded.actions, original.actions)
        np.testing.assert_array_equal(
            loaded.safe_action_masks, original.safe_action_masks
        )
        np.testing.assert_array_equal(loaded.replay_mask, original.replay_mask)

    def test_behavior_cloning_learns_expert_action_labels(self) -> None:
        dataset = generate_demonstrations(32, seed=456)
        agent = DQNAgent(74, 4, seed=456)
        rng = np.random.default_rng(456)
        initial_accuracy = agent.imitation_accuracy(
            dataset.observations, dataset.actions
        )

        for _ in range(600):
            observations, actions, safe_masks = dataset.sample(64, rng)
            agent.learn_from_demonstrations(
                observations, actions, safe_masks
            )

        final_accuracy = agent.imitation_accuracy(
            dataset.observations, dataset.actions
        )
        safe_accuracy = agent.safe_action_accuracy(
            dataset.observations, dataset.safe_action_masks
        )
        self.assertGreater(final_accuracy, 0.90)
        self.assertGreater(final_accuracy, initial_accuracy + 0.50)
        self.assertGreater(safe_accuracy, 0.98)

    def test_dagger_rows_are_labels_but_not_false_replay_transitions(self) -> None:
        original = generate_demonstrations(8, seed=10)
        agent = DQNAgent(74, 4, seed=10)
        collection = collect_dagger_labels(
            agent,
            8,
            seed=20,
            expert_action_probability=0.0,
        )
        aggregate = original.extend(collection.dataset)
        replay = ReplayBuffer(10_000, 74)
        aggregate.add_to_replay(replay)

        self.assertGreater(collection.dataset.size, 0)
        self.assertEqual(int(collection.dataset.replay_mask.sum()), 0)
        self.assertEqual(replay.size, int(original.replay_mask.sum()))
        chosen_are_safe = collection.dataset.safe_action_masks[
            np.arange(collection.dataset.size),
            collection.dataset.actions,
        ]
        np.testing.assert_array_equal(
            chosen_are_safe, np.ones(collection.dataset.size)
        )

    def test_dqn_action_mask_applies_to_exploration_and_greedy_actions(self) -> None:
        agent = DQNAgent(74, 4, seed=1)
        observation = np.zeros(74, dtype=np.float32)
        only_forward = np.asarray([False, False, True, False])

        self.assertEqual(agent.act(observation, action_mask=only_forward), 2)
        for _ in range(20):
            self.assertEqual(
                agent.act(observation, epsilon=1.0, action_mask=only_forward),
                2,
            )


if __name__ == "__main__":
    unittest.main()
