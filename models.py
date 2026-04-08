from __future__ import annotations
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class ActionType(str, Enum):
    WORK_ASSIGNMENT = "WORK_ASSIGNMENT"
    PREPARE_EXAM = "PREPARE_EXAM"
    ATTEND_CLASS = "ATTEND_CLASS"
    SKIP_CLASS = "SKIP_CLASS"
    REST = "REST"
    HANDLE_EVENT = "HANDLE_EVENT"
    REASSIGN_PRIORITY = "REASSIGN_PRIORITY"


class FocusIntensity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class AssignmentState(BaseModel):
    id: str
    name: str
    deadline_day: int
    remaining_hours: float
    priority: int
    progress: float = 0.0
    completed: bool = False
    importance: str = "medium"


class ExamState(BaseModel):
    id: str
    subject: str
    urgency: int
    preparedness: float
    target_preparedness: float = 80.0
    completed: bool = False


class EventState(BaseModel):
    id: str
    description: str
    trigger_day: int
    trigger_block: int
    severity: int
    resolved: bool = False
    active: bool = False
    impact: str = "moderate"


class NextClassInfo(BaseModel):
    subject: str
    start_in_blocks: int
    mandatory: bool


class AssignmentObservation(BaseModel):
    id: str
    deadline_in_days: int
    remaining_hours: float
    priority: int
    progress: float
    completed: bool


class ExamObservation(BaseModel):
    id: str
    subject: str
    urgency: int
    preparedness: float
    completed: bool


class EventObservation(BaseModel):
    id: str
    description: str
    active: bool
    severity: int
    impact: str


class Observation(BaseModel):
    current_day: int
    current_block: int
    remaining_blocks: int
    remaining_hours: float
    assignment_status: List[AssignmentObservation]
    exam_status: List[ExamObservation]
    attendance_percent: float
    required_attendance_percent: float
    energy_level: float
    stress_level: float
    next_class: Optional[NextClassInfo]
    active_event: Optional[EventObservation]
    deadline_alerts: int
    burnout_risk: float


class Action(BaseModel):
    action_type: ActionType
    target_id: Optional[str] = None
    hours_allocated: float = Field(1.0, ge=0.5, le=3.0)
    focus_intensity: FocusIntensity = FocusIntensity.MEDIUM


class Reward(BaseModel):
    reward_value: float
    progress_bonus: float = 0.0
    deadline_bonus: float = 0.0
    attendance_bonus: float = 0.0
    stress_bonus: float = 0.0
    fatigue_penalty: float = 0.0
    invalid_action_penalty: float = 0.0
    event_reward: float = 0.0
    final_score: Optional[float] = None


class EpisodeResult(BaseModel):
    total_reward: float
    final_score: float
    attendance_percent: float
    energy_level: float
    stress_level: float
    assignments_completed_pct: float
    exam_preparedness_pct: float
    events_resolved: int
    fatal_failure: bool
