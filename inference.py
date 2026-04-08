import json
import os
import sys
from typing import Any, Dict, Optional

import requests
from openai import OpenAI
from openai import OpenAIError

from env import CampusOpsEnv
from models import Action, FocusIntensity, ActionType
from tasks import get_task_presets

client: Optional[OpenAI] = None


def configure_openai() -> None:
    global client
    openai_api_key = os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")
    model_name = os.getenv("MODEL_NAME")
    api_base = os.getenv("API_BASE_URL")

    if openai_api_key is None or model_name is None:
        raise EnvironmentError(
            "Missing required environment variables: MODEL_NAME and either OPENAI_API_KEY or HF_TOKEN."
        )

    if openai_api_key.startswith("hf_") and api_base is None:
        api_base = "https://api.openai.huggingface.co/v1"
        print("[INFO] Using Hugging Face OpenAI-compatible endpoint for HF_TOKEN.")

    client = OpenAI(api_key=openai_api_key, base_url=api_base)
    print(f"[INFO] API base: {api_base}")
    print(f"[INFO] Model name: {model_name}")


def build_prompt(observation: Dict[str, Any], task_name: str) -> str:
    lines = [
        f"Task: {task_name}",
        "You are an intelligent student operations assistant. Choose one action to manage the week.",
        "Return a JSON object with action_type, target_id, hours_allocated, focus_intensity.",
        "Use one of: WORK_ASSIGNMENT, PREPARE_EXAM, ATTEND_CLASS, SKIP_CLASS, REST, HANDLE_EVENT, REASSIGN_PRIORITY.",
        "Available exam targets and assignment targets are listed below.",
        "Use focus_intensity LOW, MEDIUM, or HIGH.",
        "Action should be realistic and preserve attendance, energy, and deadlines.",
        "Observation:",
    ]
    lines.append(json.dumps(observation, indent=2))
    lines.append(
        "Respond ONLY with a JSON object, no explanation. Example: {\"action_type\": \"REST\", \"hours_allocated\": 1.0, \"focus_intensity\": \"LOW\"}"
    )
    return "\n".join(lines)


def parse_action(response_text: str) -> Action:
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError:
        raise ValueError(f"Unable to parse model response as JSON: {response_text}")

    return Action(
        action_type=ActionType(data["action_type"]),
        target_id=data.get("target_id"),
        hours_allocated=float(data.get("hours_allocated", 1.0)),
        focus_intensity=FocusIntensity(data.get("focus_intensity", "MEDIUM")),
    )


def choose_action_with_model(observation: Dict[str, Any], task_name: str, model_name: str) -> Action:
    global client
    if client is None:
        raise RuntimeError("OpenAI client not configured. Call configure_openai() first.")

    prompt = build_prompt(observation, task_name)
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a student crisis management planner."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=200,
        )
    except OpenAIError as exc:
        raise RuntimeError(
            f"Model request failed: {exc}.\n"
            "If you are using HF_TOKEN, make sure MODEL_NAME is compatible with Hugging Face's OpenAI-compatible API or set API_BASE_URL explicitly."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Connection error: {exc}.\n"
            "Verify network access and that the API base URL is reachable."
        ) from exc

    try:
        content = response.choices[0].message.content.strip()
    except (AttributeError, IndexError) as exc:
        raise ValueError(f"Unexpected model response format: {response}") from exc

    return parse_action(content)


def choose_fallback_action(observation: Dict[str, Any], task_name: str) -> Action:
    assignments = [item for item in observation["assignment_status"] if not item["completed"]]
    exams = [item for item in observation["exam_status"] if not item["completed"]]
    active_event = observation.get("active_event")
    class_scheduled = observation["current_block"] <= get_task_presets()[task_name].class_slots_per_day

    if active_event is not None:
        return Action(
            action_type=ActionType.HANDLE_EVENT,
            hours_allocated=2.0,
            focus_intensity=FocusIntensity.MEDIUM,
        )

    if class_scheduled and observation["attendance_percent"] < observation["required_attendance_percent"]:
        return Action(
            action_type=ActionType.ATTEND_CLASS,
            hours_allocated=1.0,
            focus_intensity=FocusIntensity.LOW,
        )

    urgent_assignments = sorted(
        (item for item in assignments if item["deadline_in_days"] <= 1),
        key=lambda x: (x["deadline_in_days"], -x["priority"]),
    )
    if urgent_assignments:
        return Action(
            action_type=ActionType.WORK_ASSIGNMENT,
            target_id=urgent_assignments[0]["id"],
            hours_allocated=2.0,
            focus_intensity=FocusIntensity.HIGH,
        )

    urgent_exams = sorted(exams, key=lambda x: (-x["urgency"], x["preparedness"]))
    if urgent_exams and urgent_exams[0]["preparedness"] < 90.0:
        intensity = FocusIntensity.HIGH if urgent_exams[0]["urgency"] >= 8 else FocusIntensity.MEDIUM
        return Action(
            action_type=ActionType.PREPARE_EXAM,
            target_id=urgent_exams[0]["id"],
            hours_allocated=2.0,
            focus_intensity=intensity,
        )

    if assignments:
        assignment = sorted(assignments, key=lambda x: (x["deadline_in_days"], -x["priority"]))[0]
        intensity = FocusIntensity.HIGH if assignment["deadline_in_days"] <= 2 else FocusIntensity.MEDIUM
        return Action(
            action_type=ActionType.WORK_ASSIGNMENT,
            target_id=assignment["id"],
            hours_allocated=1.5,
            focus_intensity=intensity,
        )

    if exams:
        return Action(
            action_type=ActionType.PREPARE_EXAM,
            target_id=exams[0]["id"],
            hours_allocated=1.5,
            focus_intensity=FocusIntensity.MEDIUM,
        )

    return Action(action_type=ActionType.REST, hours_allocated=1.0, focus_intensity=FocusIntensity.LOW)


def run_task(task_name: str) -> None:
    print(f"[START] task={task_name}")
    env = CampusOpsEnv()
    observation = env.reset(task_name)
    step_count = 0

    while True:
        obs_dict = observation.model_dump()
        print(f"[STEP] {task_name} step={step_count} observation_day={obs_dict['current_day']} block={obs_dict['current_block']} energy={obs_dict['energy_level']} stress={obs_dict['stress_level']} attendance={obs_dict['attendance_percent']}")
        try:
            action = choose_action_with_model(obs_dict, task_name, os.getenv("MODEL_NAME"))
        except Exception as exc:
            print(f"[STEP] failed to generate action: {exc}")
            action = choose_fallback_action(obs_dict, task_name)
            print(f"[STEP] fallback action selected: {action.action_type} target={action.target_id} hours={action.hours_allocated} focus={action.focus_intensity}")

        observation, reward, done, info = env.step(action)
        print(f"[STEP] action={action.action_type} target={action.target_id} hours={action.hours_allocated} focus={action.focus_intensity} reward={reward.reward_value} total={info['total_reward']}")
        step_count += 1
        if done:
            print(f"[END] task={task_name} final_score={info.get('final_score', 0.0)} total_reward={info['total_reward']} fatal_failure={info['fatal_failure']}")
            break


def main() -> int:
    try:
        configure_openai()
    except EnvironmentError as error:
        print(f"[ERROR] {error}")
        return 1

    presets = get_task_presets()
    for task_name in ["easy", "medium", "hard"]:
        run_task(task_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
