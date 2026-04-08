from __future__ import annotations
from typing import Optional

from models import Action, ActionType, FocusIntensity, Reward
from tasks import TaskPreset


def compute_reward(
    previous_state: dict,
    current_state: dict,
    action: Action,
    task: TaskPreset,
    invalid_action: bool = False,
) -> Reward:
    reward = 0.0
    progress_bonus = 0.0
    deadline_bonus = 0.0
    attendance_bonus = 0.0
    stress_bonus = 0.0
    fatigue_penalty = 0.0
    invalid_action_penalty = 0.0
    event_reward = 0.0

    progress = 0.0
    if action.action_type == ActionType.WORK_ASSIGNMENT:
        previous_assignments = {a["id"]: a for a in previous_state["assignment_status"]}
        current_assignments = {a.id: a for a in current_state["assignments"]}
        if action.target_id and action.target_id in previous_assignments:
            before = previous_assignments[action.target_id]["remaining_hours"]
            after = current_assignments[action.target_id].remaining_hours
            progress = max(0.0, min(before - after, action.hours_allocated))
            reward += progress * 0.12 * current_assignments[action.target_id].priority
            progress_bonus += progress * 0.12 * current_assignments[action.target_id].priority
    elif action.action_type == ActionType.PREPARE_EXAM:
        previous_exams = {e["id"]: e for e in previous_state["exam_status"]}
        current_exams = {e.id: e for e in current_state["exams"]}
        if action.target_id and action.target_id in previous_exams:
            before = previous_exams[action.target_id]["preparedness"]
            after = current_exams[action.target_id].preparedness
            delta = max(0.0, after - before)
            reward += delta * 0.08
            progress_bonus += delta * 0.08
    elif action.action_type == ActionType.ATTEND_CLASS:
        if previous_state["next_class"] is not None:
            reward += 0.2
            attendance_bonus += 0.2
    elif action.action_type == ActionType.HANDLE_EVENT:
        active_event_before = previous_state.get("active_event")
        active_event_after = current_state.get("active_event")
        if active_event_before and active_event_before.get("active") and not active_event_after:
            reward += 0.4
            event_reward += 0.4
    elif action.action_type == ActionType.REST:
        if current_state["energy_level"] > previous_state["energy_level"]:
            reward += 0.05
            stress_bonus += 0.05

    if invalid_action:
        invalid_action_penalty = -0.5
        reward += invalid_action_penalty

    if current_state["stress_level"] > 85:
        fatigue_penalty -= 0.2
        reward -= 0.2
    if current_state["energy_level"] < 15:
        fatigue_penalty -= 0.25
        reward -= 0.25
    if action.focus_intensity == FocusIntensity.HIGH and action.action_type in {ActionType.WORK_ASSIGNMENT, ActionType.PREPARE_EXAM}:
        fatigue_penalty -= 0.05 * action.hours_allocated
        reward -= 0.05 * action.hours_allocated
    if action.action_type == ActionType.SKIP_CLASS:
        reward -= 0.4
        fatigue_penalty -= 0.2

    completed_items = [item for item in current_state["assignments"] if item.completed]
    for item in completed_items:
        deadlines = [a for a in previous_state["assignment_status"] if a["id"] == item.id]
        if deadlines:
            deadline_day = deadlines[0]["deadline_in_days"]
            if deadline_day >= 0 and item.remaining_hours <= 0:
                deadline_bonus += 0.5
                reward += 0.5

    if current_state["remaining_blocks"] == 0:
        reward += 0.1

    return Reward(
        reward_value=round(reward, 4),
        progress_bonus=round(progress_bonus, 4),
        deadline_bonus=round(deadline_bonus, 4),
        attendance_bonus=round(attendance_bonus, 4),
        stress_bonus=round(stress_bonus, 4),
        fatigue_penalty=round(fatigue_penalty, 4),
        invalid_action_penalty=round(invalid_action_penalty, 4),
        event_reward=round(event_reward, 4),
    )
