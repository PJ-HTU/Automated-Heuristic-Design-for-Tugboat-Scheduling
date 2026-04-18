import numpy as np
import random
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, AppendTaskOperator

def stochastic_harmonic_resonance_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A stochastic resonance heuristic that evaluates task-tugboat pairings 
    using a multi-factor harmonic score and selects assignments via 
    Boltzmann distribution (softmax) to balance exploration and exploitation.
    """
    
    # 1. Initialization and Data Extraction
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    tug_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_start = problem_state['task_time_window_lower']
    task_tw_end = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    
    # Hyperparameters for the "Resonance" score
    alpha = kwargs.get('alpha', 0.5)  # Weight for time efficiency
    beta = kwargs.get('beta', 0.3)   # Weight for HP matching
    gamma = kwargs.get('gamma', 0.2) # Weight for window urgency
    temperature = kwargs.get('temperature', 0.1) # Softmax temperature

    candidate_actions = []

    # 2. Evaluate Potential "Resonances" (Task-Tugboat matches)
    for task_id in unassigned_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Identify available tugboats and their current states
        tug_states = []
        for k in range(num_tugs):
            state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            tug_states.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tug_hp[k],
                'fuel_rate': problem_state['tugboat_beta'][k]
            })
        
        # Sort tugboats by arrival time to find the most "ready" ones
        tug_states.sort(key=lambda x: x['arrival'])
        
        # Try to form a valid group of tugboats for this task
        current_group = []
        accumulated_hp = 0.0
        max_arrival = 0.0
        
        for tug in tug_states:
            if len(current_group) >= max_tugs_allowed:
                break
            current_group.append(tug['id'])
            accumulated_hp += tug['hp']
            max_arrival = max(max_arrival, tug['arrival'])
            
            if accumulated_hp >= req_hp:
                # We found a feasible group! Calculate Harmony Score
                
                # Factor 1: Temporal Slack (0 to 1, higher is tighter/better)
                start_time = max(max_arrival, task_tw_start[idx])
                if start_time > task_tw_end[idx]:
                    break # Not feasible for this group
                
                slack = task_tw_end[idx] - start_time
                time_score = 1.0 / (1.0 + (start_time - max_arrival)) 
                
                # Factor 2: HP Efficiency (Avoid wasting huge HP on small tasks)
                hp_efficiency = req_hp / accumulated_hp if accumulated_hp > 0 else 0
                
                # Factor 3: Window Urgency
                urgency = 1.0 / (1.0 + (task_tw_end[idx] - problem_state['time_progress']))

                total_score = (alpha * time_score) + (beta * hp_efficiency) + (gamma * urgency)
                
                candidate_actions.append({
                    'task_id': task_id,
                    'tugboat_ids': list(current_group),
                    'start_time': start_time,
                    'score': total_score
                })
                break

    if not candidate_actions:
        return None, algorithm_data

    # 3. Softmax Selection
    scores = np.array([a['score'] for a in candidate_actions])
    # Prevent overflow in Exp
    exp_scores = np.exp((scores - np.max(scores)) / temperature)
    probabilities = exp_scores / np.sum(exp_scores)
    
    selected_idx = np.random.choice(len(candidate_actions), p=probabilities)
    choice = candidate_actions[selected_idx]

    # 4. Generate Operator
    operator = AppendTaskOperator(
        tugboat_ids=choice['tugboat_ids'],
        task_id=choice['task_id'],
        start_time=choice['start_time']
    )

    # Update algorithm data for tracking
    if 'history' not in algorithm_data:
        algorithm_data['history'] = []
    algorithm_data['history'].append(choice['task_id'])

    return operator, algorithm_data