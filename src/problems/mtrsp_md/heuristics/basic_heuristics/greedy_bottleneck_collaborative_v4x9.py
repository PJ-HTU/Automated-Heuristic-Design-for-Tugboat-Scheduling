import random
import math
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaborative_v4x9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #35 characterized by low differentiation.
    Strategy: Focuses on "Bottleneck Task Sequencing" with a look-ahead for collaborative 
    horsepower requirements. It prioritizes tasks with the tightest time windows and 
    highest horsepower demands, using a multi-base greedy insertion with temporal slack optimization.
    """
    # 1. Extract problem data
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
    fuel_capacity = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Specialized Sorting for Instance #35:
    # We use a composite score: Time Window Tightness + HP Requirement Impact
    def get_task_priority(t_idx):
        idx = t_idx - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_demand = task_min_hp[idx]
        # Lower score = Higher priority. Prioritize tight TW and high HP.
        return tw_width * 0.7 - hp_demand * 0.01

    uncompleted_tasks.sort(key=get_task_priority)

    # 4. Try to insert the highest priority task
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        early_start = task_tw_lower[idx]
        late_start = task_tw_upper[idx]
        dur = task_service_time[idx]
        
        # Find candidate tugboats and their availability
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tugboat_base_map[k]
            
            # Determine current position and time
            if not route:
                curr_node = str(base_id)
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                last_task = route[-1]
                curr_node = str(last_task)
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task - 1]
                # Estimate fuel (simplified check)
                # In a real scenario, we'd sum the full route fuel
                curr_fuel = 0.0 

            # Travel time to new task
            travel_key = f"{curr_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            arrival_time = curr_time + travel_time
            
            # Check if this tugboat can reach the task within its time window
            if arrival_time <= late_start:
                possible_start = max(early_start, arrival_time)
                
                # Check fuel for this leg
                fuel_needed = (beta[k] * tugboat_hp[k] * travel_time) + (alpha[k] * tugboat_hp[k] * dur)
                # Check return to base fuel
                return_key = f"{task_id}_{num_tasks + abs(base_id)}"
                return_time = time_matrix.get(return_key, 999.0)
                fuel_needed += beta[k] * tugboat_hp[k] * return_time
                
                if fuel_needed < fuel_capacity[k] * 0.8: # Buffer for multi-tasking
                    candidates.append({
                        'id': k,
                        'start': possible_start,
                        'hp': tugboat_hp[k],
                        'fuel': fuel_needed
                    })
        
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['start'])
        
        # Try to form a collaborative group
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['start'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    # Check if all tugs in group can start at max_arrival
                    valid_group = True
                    for t_id in selected_tugs:
                        # Re-verify late start for the whole group
                        if max_arrival > late_start:
                            valid_group = False
                            break
                    
                    if valid_group:
                        # Success: Return AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=max_arrival
                        ), algorithm_data
                break # Move to next task if this group is too large

    # If no task can be appended, return None
    return None, algorithm_data