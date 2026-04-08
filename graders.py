from __future__ import annotations
from typing import Dict, List

from models import AssignmentState, ExamState, EventState
from tasks import TaskPreset


def score_assignments(assignments: List[AssignmentState]) -> float:
    if not assignments:
        return 1.0
    completed = sum(1 for item in assignments if item.completed)
    return completed / len(assignments)


def score_exam_preparedness(exams: List[ExamState]) -> float:
    if not exams:
        return 1.0
    total = sum(min(100.0, exam.preparedness) for exam in exams)
    return total / (100.0 * len(exams))


def score_attendance(attendance: float, required: float) -> float:
    if attendance < required:
        return max(0.0, attendance / required)
    return 1.0


def score_event_handling(events: List[EventState]) -> float:
    if not events:
        return 1.0
    resolved = sum(1 for event in events if event.resolved)
    return resolved / len(events)


def score_resilience(energy: float, stress: float) -> float:
    energy_score = min(max(energy / 100.0, 0.0), 1.0)
    stress_score = min(max((100.0 - stress) / 100.0, 0.0), 1.0)
    return (energy_score + stress_score) / 2.0


def grade_episode(state: Dict, task: TaskPreset) -> float:
    assignment_score = score_assignments(state["assignments"])
    exam_score = score_exam_preparedness(state["exams"])
    attendance_score = score_attendance(state["attendance_percent"], task.attendance_required)
    event_score = score_event_handling(state["events"])
    resilience_score = score_resilience(state["energy_level"], state["stress_level"])

    weights = {
        "assignments": 0.35,
        "exam": 0.25,
        "attendance": 0.2,
        "events": 0.1,
        "resilience": 0.1,
    }

    base_score = (
        assignment_score * weights["assignments"]
        + exam_score * weights["exam"]
        + attendance_score * weights["attendance"]
        + event_score * weights["events"]
        + resilience_score * weights["resilience"]
    )

    if state["fatal_failure"]:
        return 0.0

    return round(min(max(base_score, 0.0), 1.0), 4)
