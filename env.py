from __future__ import annotations
from typing import Any, Dict, List, Optional

from models import (
    Action,
    ActionType,
    AssignmentState,
    ExamState,
    EventState,
    Observation,
    Reward,
    NextClassInfo,
    AssignmentObservation,
    ExamObservation,
    EventObservation,
)
from tasks import get_task_presets, TaskPreset
from rewards import compute_reward
from graders import grade_episode


class CampusOpsEnv:
    def __init__(self) -> None:
        self.task: Optional[TaskPreset] = None
        self.current_day = 1
        self.current_block = 1
        self.assignments: List[AssignmentState] = []
        self.exams: List[ExamState] = []
        self.events: List[EventState] = []
        self.attended_classes = 0
        self.total_classes = 0
        self.attendance_percent = 0.0
        self.required_attendance_percent = 0.0
        self.energy_level = 0.0
        self.stress_level = 0.0
        self.hard_failure_attendance = 0.0
        self.hard_failure_energy = 0.0
        self.remaining_blocks = 0
        self.block_hours = 2.0
        self.consecutive_nonprogress = 0
        self.last_action_type = None
        self.total_reward = 0.0
        self.done = False
        self.fatal_failure = False

    def reset(self, task_name: str = "easy") -> Observation:
        presets = get_task_presets()
        if task_name not in presets:
            raise ValueError(f"Unknown task '{task_name}'. Choose easy, medium, or hard.")
        self.task = presets[task_name]
        self.current_day = 1
        self.current_block = 1
        self.remaining_blocks = self.task.week_days * self.task.blocks_per_day
        self.assignments = [assignment.model_copy(deep=True) for assignment in self.task.assignments]
        self.exams = [exam.model_copy(deep=True) for exam in self.task.exams]
        self.events = [event.model_copy(deep=True) for event in self.task.events]
        self.total_classes = self.task.week_days * self.task.class_slots_per_day
        self.attended_classes = int((self.task.attendance_start / 100.0) * self.total_classes)
        self.attendance_percent = self.task.attendance_start
        self.required_attendance_percent = self.task.attendance_required
        self.energy_level = self.task.energy_start
        self.stress_level = self.task.stress_start
        self.hard_failure_attendance = self.task.hard_failure_attendance
        self.hard_failure_energy = self.task.hard_failure_energy
        self.consecutive_nonprogress = 0
        self.last_action_type = None
        self.total_reward = 0.0
        self.done = False
        self.fatal_failure = False
        return self._build_observation()

    def step(self, action: Action) -> tuple[Observation, Reward, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode is already done. Call reset() to start a new run.")
        previous_observation = self._build_observation()
        invalid_action = False
        progress = 0.0
        action_hours = min(max(action.hours_allocated, 0.5), 3.0)
        class_scheduled = self.current_block <= self.task.class_slots_per_day

        if action.action_type == ActionType.WORK_ASSIGNMENT:
            progress = self._apply_assignment_work(action.target_id, action_hours)
        elif action.action_type == ActionType.PREPARE_EXAM:
            progress = self._apply_exam_prep(action.target_id, action_hours, action.focus_intensity)
        elif action.action_type == ActionType.ATTEND_CLASS:
            self._attend_class(class_scheduled)
        elif action.action_type == ActionType.SKIP_CLASS:
            self._skip_class(class_scheduled)
        elif action.action_type == ActionType.REST:
            self._rest(action_hours)
        elif action.action_type == ActionType.HANDLE_EVENT:
            progress = self._handle_event(action_hours)
        elif action.action_type == ActionType.REASSIGN_PRIORITY:
            self._reassign_priority()
        else:
            invalid_action = True

        if action.action_type in {ActionType.WORK_ASSIGNMENT, ActionType.PREPARE_EXAM} and progress <= 0.0:
            invalid_action = True

        self._apply_energy_and_stress(action, progress, class_scheduled)
        self._advance_time()
        self._activate_events()
        self._update_attendance_percent()
        self._check_fatal_failure()

        observation = self._build_observation()
        reward = compute_reward(
            previous_state=previous_observation.model_dump(),
            current_state=self._build_internal_state(),
            action=action,
            task=self.task,
            invalid_action=invalid_action,
        )
        self.total_reward += reward.reward_value
        info = {
            "total_reward": round(self.total_reward, 4),
            "fatal_failure": self.fatal_failure,
            "remaining_blocks": self.remaining_blocks,
        }

        if self.remaining_blocks <= 0 or self.fatal_failure:
            self.done = True
            final_score = grade_episode(self._build_internal_state(), self.task)
            reward.final_score = final_score
            info["final_score"] = final_score

        return observation, reward, self.done, info

    def state(self) -> dict[str, Any]:
        return self._build_internal_state()

    def _build_observation(self) -> Observation:
        return Observation(
            current_day=self.current_day,
            current_block=self.current_block,
            remaining_blocks=self.remaining_blocks,
            remaining_hours=self.remaining_blocks * self.block_hours,
            assignment_status=[
                AssignmentObservation(
                    id=item.id,
                    deadline_in_days=item.deadline_day - self.current_day,
                    remaining_hours=round(item.remaining_hours, 2),
                    priority=item.priority,
                    progress=round(item.progress, 2),
                    completed=item.completed,
                )
                for item in self.assignments
            ],
            exam_status=[
                ExamObservation(
                    id=exam.id,
                    subject=exam.subject,
                    urgency=exam.urgency,
                    preparedness=round(exam.preparedness, 2),
                    completed=exam.completed,
                )
                for exam in self.exams
            ],
            attendance_percent=round(self.attendance_percent, 1),
            required_attendance_percent=self.required_attendance_percent,
            energy_level=round(self.energy_level, 1),
            stress_level=round(self.stress_level, 1),
            next_class=self._next_class_info(),
            active_event=self._active_event_observation(),
            deadline_alerts=sum(1 for item in self.assignments if item.deadline_day - self.current_day <= 1 and not item.completed),
            burnout_risk=min(max((100 - self.energy_level) / 100 + self.stress_level / 100, 0.0), 1.0),
        )

    def _build_internal_state(self) -> dict[str, Any]:
        return {
            "assignments": self.assignments,
            "exams": self.exams,
            "events": self.events,
            "attendance_percent": self.attendance_percent,
            "required_attendance_percent": self.required_attendance_percent,
            "energy_level": self.energy_level,
            "stress_level": self.stress_level,
            "fatal_failure": self.fatal_failure,
            "remaining_blocks": self.remaining_blocks,
        }

    def _apply_assignment_work(self, target_id: Optional[str], hours: float) -> float:
        if not target_id:
            return 0.0
        target = next((item for item in self.assignments if item.id == target_id), None)
        if target is None or target.completed:
            return 0.0
        applied = min(target.remaining_hours, hours)
        target.remaining_hours -= applied
        target.progress += applied
        if target.remaining_hours <= 0:
            target.completed = True
            target.remaining_hours = 0.0
        return applied

    def _apply_exam_prep(self, target_id: Optional[str], hours: float, intensity: str) -> float:
        if not target_id:
            return 0.0
        target = next((exam for exam in self.exams if exam.id == target_id), None)
        if target is None or target.completed:
            return 0.0
        intensity_modifier = {"LOW": 7.0, "MEDIUM": 9.0, "HIGH": 12.0}[intensity]
        increase = min(100.0 - target.preparedness, hours * intensity_modifier)
        target.preparedness += increase
        if target.preparedness >= 100.0:
            target.preparedness = 100.0
            target.completed = True
        return increase

    def _attend_class(self, class_scheduled: bool) -> None:
        if class_scheduled:
            self.attended_classes += 1
            self.stress_level = max(0.0, self.stress_level - 1.5)
        else:
            self.stress_level = min(100.0, self.stress_level + 1.0)

    def _skip_class(self, class_scheduled: bool) -> None:
        if class_scheduled:
            self.stress_level = min(100.0, self.stress_level + 5.0)
            self.attendance_percent -= 1.0
        else:
            self.stress_level = min(100.0, self.stress_level + 0.5)

    def _rest(self, hours: float) -> None:
        self.energy_level = min(100.0, self.energy_level + hours * 5.0)
        self.stress_level = max(0.0, self.stress_level - hours * 4.0)

    def _handle_event(self, hours: float) -> float:
        active_event = self._current_active_event()
        if active_event is None:
            return 0.0
        required = max(1.0, active_event.severity * 0.5)
        if hours >= required:
            active_event.resolved = True
            active_event.active = False
            self.stress_level = max(0.0, self.stress_level - 4.0)
            return required
        self.stress_level = min(100.0, self.stress_level + 2.0)
        return 0.0

    def _reassign_priority(self) -> None:
        urgent_items = [item for item in self.assignments if not item.completed and item.deadline_day - self.current_day <= 2]
        if urgent_items:
            self.stress_level = max(0.0, self.stress_level - 1.0)
        else:
            self.stress_level = min(100.0, self.stress_level + 1.0)

    def _apply_energy_and_stress(self, action: Action, progress: float, class_scheduled: bool) -> None:
        if action.action_type == ActionType.WORK_ASSIGNMENT:
            self._deduct_energy(action.hours_allocated, action.focus_intensity)
            self.stress_level = min(100.0, self.stress_level + action.hours_allocated * 1.2)
        elif action.action_type == ActionType.PREPARE_EXAM:
            self._deduct_energy(action.hours_allocated, action.focus_intensity)
            self.stress_level = min(100.0, self.stress_level + action.hours_allocated * 1.0)
        elif action.action_type == ActionType.ATTEND_CLASS:
            self._deduct_energy(0.8, "LOW")
        elif action.action_type == ActionType.SKIP_CLASS:
            self._deduct_energy(0.2, "LOW")
        elif action.action_type == ActionType.REST:
            pass
        elif action.action_type == ActionType.HANDLE_EVENT:
            self._deduct_energy(action.hours_allocated, "MEDIUM")
        elif action.action_type == ActionType.REASSIGN_PRIORITY:
            self._deduct_energy(0.1, "LOW")

        if progress <= 0.0 and action.action_type in {ActionType.WORK_ASSIGNMENT, ActionType.PREPARE_EXAM}:
            self.stress_level = min(100.0, self.stress_level + 2.0)

    def _deduct_energy(self, hours: float, intensity: str) -> None:
        multiplier = {"LOW": 0.7, "MEDIUM": 1.0, "HIGH": 1.4}[intensity]
        self.energy_level = max(0.0, self.energy_level - hours * multiplier * 2.0)

    def _advance_time(self) -> None:
        self.remaining_blocks = max(0, self.remaining_blocks - 1)
        self.current_block += 1
        if self.current_block > self.task.blocks_per_day:
            self.current_day += 1
            self.current_block = 1

    def _activate_events(self) -> None:
        for event in self.events:
            if not event.resolved and not event.active and event.trigger_day == self.current_day and event.trigger_block == self.current_block:
                event.active = True
                self.stress_level = min(100.0, self.stress_level + event.severity * 1.5)

    def _current_active_event(self) -> Optional[EventState]:
        return next((event for event in self.events if event.active and not event.resolved), None)

    def _active_event_observation(self) -> Optional[EventObservation]:
        active = self._current_active_event()
        if active is None:
            return None
        return EventObservation(
            id=active.id,
            description=active.description,
            active=active.active,
            severity=active.severity,
            impact=active.impact,
        )

    def _next_class_info(self) -> Optional[NextClassInfo]:
        if self.current_block <= self.task.class_slots_per_day:
            return NextClassInfo(subject="Scheduled Class", start_in_blocks=0, mandatory=True)
        if self.current_day < self.task.week_days:
            return NextClassInfo(subject="Next Class", start_in_blocks=(self.task.blocks_per_day - self.current_block + 1), mandatory=True)
        return None

    def _update_attendance_percent(self) -> None:
        if self.total_classes > 0:
            self.attendance_percent = round((self.attended_classes / self.total_classes) * 100.0, 1)

    def _check_fatal_failure(self) -> None:
        if self.attendance_percent < self.hard_failure_attendance or self.energy_level <= self.hard_failure_energy or self.stress_level >= 100.0:
            self.fatal_failure = True


if __name__ == "__main__":
    env = CampusOpsEnv()
    observation = env.reset("easy")
    print(observation.model_dump_json(indent=2))
