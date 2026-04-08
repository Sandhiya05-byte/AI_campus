from graders import grade_episode
from models import AssignmentState, ExamState, EventState
from tasks import get_task_presets


def make_state(assignments, exams, events, attendance, energy, stress, fatal_failure=False):
    return {
        "assignments": assignments,
        "exams": exams,
        "events": events,
        "attendance_percent": attendance,
        "required_attendance_percent": 80.0,
        "energy_level": energy,
        "stress_level": stress,
        "fatal_failure": fatal_failure,
        "remaining_blocks": 0,
    }


def test_grade_episode_perfect_performance():
    state = make_state(
        assignments=[AssignmentState(id="A1", name="A", deadline_day=1, remaining_hours=0.0, priority=3, progress=8.0, completed=True)],
        exams=[ExamState(id="E1", subject="Math", urgency=5, preparedness=100.0, completed=True)],
        events=[EventState(id="EV1", description="Event", trigger_day=1, trigger_block=1, severity=1, resolved=True, active=False)],
        attendance=90.0,
        energy=100.0,
        stress=0.0,
    )
    task = get_task_presets()["easy"]
    score = grade_episode(state, task)

    assert score == 1.0


def test_grade_episode_fatal_failure_returns_zero():
    state = make_state(
        assignments=[],
        exams=[],
        events=[],
        attendance=50.0,
        energy=10.0,
        stress=50.0,
        fatal_failure=True,
    )
    task = get_task_presets()["hard"]
    score = grade_episode(state, task)

    assert score == 0.0


def test_grade_episode_partial_scores_are_between_zero_and_one():
    state = make_state(
        assignments=[AssignmentState(id="A1", name="A", deadline_day=1, remaining_hours=2.0, priority=3, progress=2.0, completed=False)],
        exams=[ExamState(id="E1", subject="Math", urgency=5, preparedness=50.0)],
        events=[EventState(id="EV1", description="Event", trigger_day=1, trigger_block=1, severity=1, resolved=False, active=True)],
        attendance=78.0,
        energy=60.0,
        stress=50.0,
    )
    task = get_task_presets()["medium"]
    score = grade_episode(state, task)

    assert 0.0 <= score <= 1.0
