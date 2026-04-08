#!/usr/bin/env python
"""
CampusOps AI Demo Script
Run a complete episode on each task without requiring API credentials.
"""

from env import CampusOpsEnv
from models import Action, ActionType, FocusIntensity
from graders import grade_episode
import random


def run_random_agent(task_name: str, max_steps: int = 50) -> None:
    """Run a random agent on a task and print results."""
    env = CampusOpsEnv()
    observation = env.reset(task_name)
    
    print(f"\n{'='*70}")
    print(f"Task: {task_name.upper()}")
    print(f"{'='*70}")
    print(f"Starting state:")
    print(f"  Day {observation.current_day}, Energy {observation.energy_level:.1f}, Stress {observation.stress_level:.1f}")
    print(f"  Attendance {observation.attendance_percent:.1f}%, Assignments: {len(observation.assignment_status)}")
    print(f"  Exams: {len(observation.exam_status)}")
    
    action_types = [
        ActionType.REST,
        ActionType.WORK_ASSIGNMENT,
        ActionType.PREPARE_EXAM,
        ActionType.ATTEND_CLASS,
    ]
    focus_intensities = [FocusIntensity.LOW, FocusIntensity.MEDIUM, FocusIntensity.HIGH]
    
    total_reward = 0.0
    step = 0
    
    while step < max_steps and not env.done:
        action_type = random.choice(action_types)
        target_id = None
        
        if action_type == ActionType.WORK_ASSIGNMENT and observation.assignment_status:
            target_id = random.choice(observation.assignment_status).id
        elif action_type == ActionType.PREPARE_EXAM and observation.exam_status:
            target_id = random.choice(observation.exam_status).id
        
        hours = random.uniform(0.5, 2.5)
        intensity = random.choice(focus_intensities)
        
        action = Action(
            action_type=action_type,
            target_id=target_id,
            hours_allocated=hours,
            focus_intensity=intensity,
        )
        
        observation, reward, done, info = env.step(action)
        total_reward += reward.reward_value
        step += 1
        
        if step % 10 == 0:
            print(f"  Step {step}: {action.action_type.value:20s} | Reward {reward.reward_value:+.3f} | Energy {observation.energy_level:.1f} | Stress {observation.stress_level:.1f}")
    
    state = env.state()
    final_score = grade_episode(state, env.task)
    
    print(f"\nEpisode finished at step {step}:")
    print(f"  Total reward: {total_reward:.3f}")
    print(f"  Final energy: {observation.energy_level:.1f}")
    print(f"  Final stress: {observation.stress_level:.1f}")
    print(f"  Final attendance: {observation.attendance_percent:.1f}%")
    print(f"  Assignments completed: {sum(1 for a in state['assignments'] if a.completed)}/{len(state['assignments'])}")
    print(f"  **FINAL SCORE: {final_score:.3f}**")


def main() -> None:
    print("CampusOps AI - Demo Runner (No API Required)")
    print("This runs a random agent through each task and prints scores.\n")
    
    random.seed(42)
    
    for task_name in ["easy", "medium", "hard"]:
        run_random_agent(task_name, max_steps=50)
    
    print("\n{'='*70}")
    print("Demo complete! All tasks ran successfully.")
    print("="*70)


if __name__ == "__main__":
    main()
