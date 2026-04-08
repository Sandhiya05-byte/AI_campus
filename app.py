import json
from typing import List, Optional

import gradio as gr
from env import CampusOpsEnv
from models import Action, ActionType, FocusIntensity

env = CampusOpsEnv()

def format_observation(observation: dict) -> str:
    return json.dumps(observation, indent=2)


def format_targets(observation: dict) -> str:
    lines = []
    lines.append("Assignment targets:")
    for assignment in observation["assignment_status"]:
        status = "completed" if assignment["completed"] else "open"
        lines.append(
            f"- {assignment['id']}: due in {assignment['deadline_in_days']}d, {assignment['remaining_hours']}h left, priority {assignment['priority']} ({status})"
        )
    lines.append("\nExam targets:")
    for exam in observation["exam_status"]:
        status = "completed" if exam["completed"] else "open"
        lines.append(
            f"- {exam['id']}: {exam['subject']}, urgency {exam['urgency']}, preparedness {exam['preparedness']}% ({status})"
        )
    if observation.get("active_event"):
        active = observation["active_event"]
        lines.append("\nActive event:")
        lines.append(
            f"- {active['id']}: {active['description']} (severity {active['severity']}, impact {active['impact']})"
        )
    return "\n".join(lines)


def reset_ui(task_name: str):
    observation = env.reset(task_name).model_dump()
    status = f"Reset to task '{task_name}'. Week starts now."
    history: List[str] = [status]
    return (
        format_observation(observation),
        "{}",
        status,
        format_targets(observation),
        "\n".join(history),
        history,
    )


def step_ui(
    action_type: str,
    target_id: str,
    hours_allocated: float,
    focus_intensity: str,
    history: Optional[List[str]],
):
    if history is None:
        history = []

    try:
        action = Action(
            action_type=ActionType(action_type),
            target_id=target_id if target_id.strip() else None,
            hours_allocated=hours_allocated,
            focus_intensity=FocusIntensity(focus_intensity),
        )
        observation, reward, done, info = env.step(action)
        status = (
            f"Action applied: {action.action_type}. Reward={reward.reward_value}. Total={info['total_reward']}"
        )
        if done:
            status += f"\nEpisode complete. Final score={info.get('final_score', 0.0)}"
        log_line = (
            f"[{env.current_day}.{env.current_block}] {action.action_type}"
            + (f" target={action.target_id}" if action.target_id else "")
            + f" hours={action.hours_allocated} focus={action.focus_intensity} -> reward={reward.reward_value}"
        )
    except Exception as exc:
        status = f"Error: {exc}"
        log_line = status
        observation = env._build_observation().model_dump() if env.task else {}
        reward = None
        done = False

    history.append(log_line)
    reward_text = json.dumps(reward.model_dump(), indent=2) if reward else "{}"
    return (
        format_observation(observation),
        reward_text,
        status,
        format_targets(observation),
        "\n".join(history),
        history,
    )


def build_ui():
    with gr.Blocks(title="CampusOps AI Playground") as demo:
        gr.Markdown("# CampusOps AI Interactive UI")
        gr.Markdown(
            "Use this interface to reset the environment, choose actions, and watch how the student workload state evolves." 
        )

        with gr.Row():
            task_dropdown = gr.Dropdown(
                label="Task difficulty",
                choices=["easy", "medium", "hard"],
                value="easy",
            )
            reset_button = gr.Button("Reset Environment")

        with gr.Row():
            action_type = gr.Dropdown(
                label="Action type",
                choices=[action.value for action in ActionType],
                value=ActionType.REST.value,
            )
            target_id = gr.Textbox(label="Target ID (assignment or exam)", placeholder="Leave blank for REST/HANDLE_EVENT/REASSIGN_PRIORITY")
            hours_allocated = gr.Slider(label="Hours allocated", minimum=0.5, maximum=3.0, step=0.5, value=1.0)
            focus_intensity = gr.Dropdown(
                label="Focus intensity",
                choices=[intensity.value for intensity in FocusIntensity],
                value=FocusIntensity.MEDIUM.value,
            )
        step_button = gr.Button("Apply Action")

        with gr.Row():
            observation_output = gr.Textbox(label="Current Observation", lines=20)
            reward_output = gr.Textbox(label="Last Reward", lines=8)

        with gr.Row():
            status_output = gr.Markdown("Ready to play.")

        available_targets = gr.Textbox(label="Available Targets", lines=10)
        history_output = gr.Textbox(label="Action History", lines=12)
        history_state = gr.State([])

        reset_button.click(
            reset_ui,
            inputs=[task_dropdown],
            outputs=[observation_output, reward_output, status_output, available_targets, history_output, history_state],
        )

        step_button.click(
            step_ui,
            inputs=[action_type, target_id, hours_allocated, focus_intensity, history_state],
            outputs=[observation_output, reward_output, status_output, available_targets, history_output, history_state],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=False)
