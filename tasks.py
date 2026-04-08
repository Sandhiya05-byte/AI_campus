from __future__ import annotations
from typing import List
from pydantic import BaseModel

from models import AssignmentState, ExamState, EventState


class TaskPreset(BaseModel):
    name: str
    description: str
    difficulty: str
    week_days: int
    blocks_per_day: int
    class_slots_per_day: int
    attendance_start: float
    attendance_required: float
    energy_start: float
    stress_start: float
    hard_failure_attendance: float
    hard_failure_energy: float
    assignments: List[AssignmentState]
    exams: List[ExamState]
    events: List[EventState]


def get_task_presets() -> dict[str, TaskPreset]:
    return {
        "easy": TaskPreset(
            name="Easy Crisis Week",
            description="A manageable academic week with a few deadlines, one minor exam, and steady attendance duties.",
            difficulty="easy",
            week_days=7,
            blocks_per_day=4,
            class_slots_per_day=1,
            attendance_start=85.0,
            attendance_required=75.0,
            energy_start=85.0,
            stress_start=30.0,
            hard_failure_attendance=65.0,
            hard_failure_energy=5.0,
            assignments=[
                AssignmentState(id="A1", name="Math Homework", deadline_day=5, remaining_hours=8.0, priority=3, importance="medium"),
                AssignmentState(id="A2", name="Writing Reflection", deadline_day=6, remaining_hours=6.0, priority=2, importance="low"),
                AssignmentState(id="A3", name="Lab Report", deadline_day=7, remaining_hours=5.0, priority=4, importance="high"),
            ],
            exams=[
                ExamState(id="E1", subject="Math Quiz", urgency=3, preparedness=40.0),
                ExamState(id="E2", subject="Writing Review", urgency=2, preparedness=60.0),
            ],
            events=[],
        ),
        "medium": TaskPreset(
            name="Midterm Stress Week",
            description="A busier week with multiple deadline pressures, exam preparation, attendance risk, and one unexpected advisor request.",
            difficulty="medium",
            week_days=7,
            blocks_per_day=4,
            class_slots_per_day=2,
            attendance_start=78.0,
            attendance_required=80.0,
            energy_start=70.0,
            stress_start=45.0,
            hard_failure_attendance=70.0,
            hard_failure_energy=5.0,
            assignments=[
                AssignmentState(id="B1", name="Urgent Article", deadline_day=3, remaining_hours=6.0, priority=5, importance="high"),
                AssignmentState(id="B2", name="Lab Draft", deadline_day=6, remaining_hours=4.0, priority=4, importance="high"),
                AssignmentState(id="B3", name="Project Prototype", deadline_day=7, remaining_hours=10.0, priority=5, importance="high"),
                AssignmentState(id="B4", name="Reflection Post", deadline_day=5, remaining_hours=8.0, priority=3, importance="medium"),
            ],
            exams=[
                ExamState(id="M1", subject="Physics Midterm", urgency=5, preparedness=30.0),
                ExamState(id="M2", subject="History Exam", urgency=4, preparedness=35.0),
            ],
            events=[
                EventState(id="EV1", description="Advisor check-in", trigger_day=4, trigger_block=2, severity=3, impact="medium"),
            ],
        ),
        "hard": TaskPreset(
            name="Advisor Red-Flag Week",
            description="A crisis week with multiple exams, high-priority deliverables, mandatory attendance risk, and two surprise events.",
            difficulty="hard",
            week_days=7,
            blocks_per_day=5,
            class_slots_per_day=2,
            attendance_start=72.0,
            attendance_required=78.0,
            energy_start=65.0,
            stress_start=55.0,
            hard_failure_attendance=70.0,
            hard_failure_energy=5.0,
            assignments=[
                AssignmentState(id="C1", name="Chemistry Review", deadline_day=2, remaining_hours=7.0, priority=5, importance="high"),
                AssignmentState(id="C2", name="Algorithms Project", deadline_day=4, remaining_hours=8.0, priority=5, importance="high"),
                AssignmentState(id="C3", name="Economics Essay", deadline_day=5, remaining_hours=10.0, priority=4, importance="medium"),
                AssignmentState(id="C4", name="Group Deliverable", deadline_day=7, remaining_hours=6.0, priority=5, importance="high"),
                AssignmentState(id="C5", name="Lab Analysis", deadline_day=6, remaining_hours=5.0, priority=4, importance="medium"),
            ],
            exams=[
                ExamState(id="H1", subject="Chemistry Test", urgency=5, preparedness=20.0),
                ExamState(id="H2", subject="Algorithms Exam", urgency=5, preparedness=25.0),
                ExamState(id="H3", subject="Economics Quiz", urgency=4, preparedness=15.0),
            ],
            events=[
                EventState(id="EV2", description="Advisor intervention", trigger_day=3, trigger_block=1, severity=4, impact="high"),
                EventState(id="EV3", description="Sudden illness risk", trigger_day=5, trigger_block=3, severity=5, impact="high"),
            ],
        ),
    }
