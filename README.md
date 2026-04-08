# CampusOps AI

CampusOps AI is an OpenEnv-compatible environment that simulates a college student navigating one crisis week with deadlines, exams, attendance risk, fatigue, stress, and surprise events.

## Project Motivation
Students regularly face overloaded schedules, unexpected setbacks, and burnout. This environment trains AI agents to make realistic workload decisions that balance urgent deadlines, study, rest, and attendance.

## Why It Matters
- Real-world problem that judges instantly recognize.
- Useful for evaluating agents on human-focused planning, resource tradeoffs, and resilience.
- Bridges academic productivity with AI decision-making under pressure.

## Environment Description
The environment models a 7-day academic week with fixed time blocks.
The agent chooses how to allocate time across:
- assignment work
- exam preparation
- attending class
- rest
- handling surprise events
- reprioritizing workload

State includes deadlines, attendance progress, energy, stress, and active events.

## Observation Space
The agent observes:
- current day and time block
- remaining block count and hours
- assignment deadlines, remaining work, priority, completion
- exam preparedness and urgency
- attendance percent and required attendance
- current energy and stress
- next class and active events
- deadline alerts and burnout risk

## Action Space
Actions are typed and include:
- `WORK_ASSIGNMENT`
- `PREPARE_EXAM`
- `ATTEND_CLASS`
- `SKIP_CLASS`
- `REST`
- `HANDLE_EVENT`
- `REASSIGN_PRIORITY`

Each action may include:
- `target_id`
- `hours_allocated`
- `focus_intensity` (LOW, MEDIUM, HIGH)

## Reward Design
Rewards provide meaningful partial progress and penalties for bad decisions.
The system rewards:
- assignment and exam progress
- on-time deadline completion
- class attendance
- event resolution
- energy preservation and stress reduction

Penalties are applied for:
- missed deadlines
- attendance shortage
- burnout risk
- invalid or nonproductive actions

## Task Descriptions
Three tasks are included with increasing difficulty:
- **Easy**: manageable week with three assignments and minor exam pressure.
- **Medium**: midterm week with multiple deadlines, exam prep, attendance risk, and one surprise event.
- **Hard**: crisis week with overloaded priorities, two surprises, and strict attendance requirements.

## Grader Logic
The environment uses deterministic scoring of:
- assignment completion
- exam preparedness
- attendance compliance
- event handling
- resilience (energy and stress)

Scores are normalized to `[0.0, 1.0]` and catastrophic failures produce a final score of `0.0`.

## Setup Instructions
1. Create a Python 3.11 environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set environment variables:
   - `MODEL_NAME`
   - `API_BASE_URL` (optional)
   - `OPENAI_API_KEY` or `HF_TOKEN`

   If you are using `HF_TOKEN`, set `API_BASE_URL` to `https://api.openai.huggingface.co/v1` when needed.

4. Run inference:
   ```bash
   python inference.py
   ```

## Interactive UI
You can also launch a browser-based interface to explore the environment manually.

```bash
pip install -r requirements.txt
python app.py
```

Then open the local Gradio link shown in the terminal.

## Baseline Scores
The baseline agent is designed to run with the model specified by `MODEL_NAME`. The inference runner logs structured results for each task.

## Deployment
The repository is ready for Hugging Face Spaces deployment.

### Local run
```bash
docker build -t campusops-ai .
docker run --rm -e MODEL_NAME=... -e OPENAI_API_KEY=... campusops-ai
```

### Hugging Face Spaces
1. Push this repository to a Space.
2. Configure environment variables in the Space settings.
3. The container starts with `python inference.py`.

## Files
- `env.py`: environment implementation
- `models.py`: typed observation/action/reward models
- `tasks.py`: easy/medium/hard scenarios
- `graders.py`: deterministic score logic
- `rewards.py`: reward engineering and step feedback
- `inference.py`: OpenAI baseline runner
- `openenv.yaml`: environment metadata
- `Dockerfile`: deployment container
- `requirements.txt`: dependencies
