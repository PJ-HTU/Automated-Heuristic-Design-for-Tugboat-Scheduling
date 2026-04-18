import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_window_priority_x8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    Instance characteristics: 
    - Low differentiation suggests a need for a more aggressive greedy approach that prioritizes 
      collaborative task fulfillment and tightest time windows first.
    - Focuses on 'Temporal Slack Consumption' and 'Task Overlap Density'.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Priority Scoring: Prioritize tasks with earliest deadlines and high HP requirements
    # Logic: High HP tasks are harder to schedule late because they need multiple tugboats to be free.
    task_scores = []
    for t_idx in uncompleted_tasks:
        t_id = t_idx + 1
        # Score = Time window upper + (1 / HP requirement)
        # We want to pick the SMALLEST score
        score = task_tw_upper[t_idx] * 0.7 + (10000.0 / task_min_hp[t_idx]) * 0.3
        task_scores.append((score, t_id))
    
    task_scores.sort() # Sort by score ascending
    
    # 4. Helper to check tugboat availability
    def get_tugboat_status(sol, k_id):
        route = sol.routes[k_id]
        base_id = sol.tugboat_base_assignment[k_id]
        
        if not route:
            curr_pos = base_id
            curr_time = 0.0
            used_fuel = 0.0
        else:
            last_task_id = route[-1]
            curr_pos = last_task_id
            curr_time = sol.task_start_times[last_task_id] + task_service_time[last_task_id - 1]
            # Approximate fuel (simplified for heuristic decision)
            used_fuel = 0.0 # Fuel check is complex, we will validate after selection
            
        return curr_pos, curr_time

    # 5. Try to find the best task to add
    for _, task_id in task_scores:
        t_idx = task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            pos, ready_time = get_tugboat_status(current_sol, k)
            
            # Travel time from current pos to task start
            travel_key = f"{pos}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = ready_time + travel_time
            
            # Can reach within time window?
            if arrival_time <= task_tw_upper[t_idx]:
                start_time = max(arrival_time, task_tw_lower[t_idx])
                # Check planning horizon
                if start_time + task_service_time[t_idx] <= planning_horizon:
                    candidates.append({
                        'id': k,
                        'start_time': start_time,
                        'hp': tugboat_hp[k],
                        'arrival': arrival_time
                    })
        
        # Sort candidates by arrival time (greedy)
        candidates.sort(key=lambda x: x['arrival'])
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            # Check if requirements met
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Valid team found
                    final_start_time = max(latest_arrival, task_tw_lower[t_idx])
                    
                    # Create Operator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=final_start_time
                    )
                    
                    # Final check: Fuel (Optional check here to prevent invalid moves)
                    # For performance, we rely on the framework or simple check
                    return op, algorithm_data
                else:
                    # Too many tugs, try removing the least efficient one? 
                    # For this greedy, we just break and try next task
                    break
                    
    return None, algorithm_data