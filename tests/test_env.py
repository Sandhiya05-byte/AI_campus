import pytest

from env import CampusOpsEnv
from models import Action, ActionType, FocusIntensity


def test_env_reset_returns_valid_observation() -> None:
    env = CampusOpsEnv()
    observation = env.reset("easy")

    assert observation.current_day == 1
    assert observation.current_block == 1
    assert observation.remaining_blocks == 28
    assert observation.attendance_percent == 85.0
    assert observation.energy_level == 85.0
    assert observation.stress_level == 30.0
    assert len(observation.assignment_status) == 3
    assert len(observation.exam_status) == 2


def test_env_step_rest_changes_energy_and_reward() -> None:
    env = CampusOpsEnv()
    env.reset("easy")
    action = Action(action_type=ActionType.REST, hours_allocated=1.0, focus_intensity=FocusIntensity.LOW)
    observation, reward, done, info = env.step(action)

    assert not done
    assert observation.current_block == 2
    assert reward.reward_value > 0
    assert info["total_reward"] == reward.reward_value
    assert env.energy_level > 85.0 or env.stress_level < 30.0


def test_env_invalid_action_penalty() -> None:
    env = CampusOpsEnv()
    env.reset("easy")
    action = Action(action_type=ActionType.WORK_ASSIGNMENT, target_id="INVALID", hours_allocated=1.0, focus_intensity=FocusIntensity.MEDIUM)
    _, reward, _, _ = env.step(action)

    assert reward.invalid_action_penalty < 0
    assert reward.reward_value < 0
