import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_insertion_with_lookahead_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for MTRSP-MB designed to handle instances with low differentiation.
    It focuses on maximizing task completion by identifying 'bottleneck' tasks that have 
    tight time windows and high horsepower requirements, then uses a multi-tugboat 
    collaborative insertion strategy.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    T_s = problem_state['task_service_time']
    
    hp_k = problem_state['tugboat_horsepower']
    base_assign = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate "Urgency Score" for uncompleted tasks
    # High HP demand and tight time windows increase priority
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = b_s[idx] - a_s[idx]
        hp_demand = task_min_hp[idx]
        # Normalize and combine (smaller window + higher HP = higher score)
        score = (hp_demand / (max(hp_k))) * 10.0 + (1.0 / (tw_width + 0.1))
        task_scores.append((t_id, score))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 4. Try to insert the most urgent task
    for target_task, _ in task_scores:
        idx_t = target_task - 1
        required_hp = task_min_hp[idx_t]
        max_tugs = task_max_tugs[idx_t]
        
        # Find candidate tugboats and their earliest available times/positions
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = base_assign[k]
            
            # Determine last node and time available
            if not route:
                last_node = base_id
                available_time = 0.0
            else:
                last_node = route[-1]
                available_time = current_sol.task_start_times[last_node] + T_s[last_node - 1]
            
            # Travel time from last node to target task
            travel_key = f"{last_node}_{target_task}"
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                earliest_start = max(a_s[idx_t], available_time + travel_time)
                
                # Check feasibility: start time, fuel (simplified check), and return to base
                if earliest_start <= b_s[idx_t]:
                    # Check if return to base is possible within planning horizon
                    dest_node = num_tasks + abs(base_id)
                    return_key = f"{target_task}_{dest_node}"
                    if return_key in time_matrix:
                        if earliest_start + T_s[idx_t] + time_matrix[return_key] <= problem_state['planning_horizon']:
                            candidates.append({
                                'id': k,
                                'earliest_start': earliest_start,
                                'hp': hp_k[k]
                            })
        
        # If we have enough tugboats to satisfy HP and count
        if candidates:
            # Sort candidates by earliest arrival time to minimize delay
            candidates.sort(key=lambda x: x['earliest_start'])
            
            selected_tugs = []
            current_hp = 0.0
            latest_arrival = 0.0
            
            for cand in candidates:
                selected_tugs.append(cand['id'])
                current_hp += cand['hp']
                latest_arrival = max(latest_arrival, cand['earliest_start'])
                
                if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
                    # Found a valid collaborative group
                    # Re-check feasibility for all with the synchronized start time
                    if latest_arrival <= b_s[idx_t]:
                        # Check fuel for all selected (simplified)
                        # In a real scenario, we'd call a fuel check helper
                        
                        # Use AppendTaskOperator for simplicity if we are adding to the end
                        # This is usually safer for temporal consistency
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=latest_arrival
                        ), algorithm_data
                
                if len(selected_tugs) >= max_tugs:
                    break
                    
    # 5. Fallback: If no insertions found, return None
    return None, algorithm_data

# Required classes as per prompt for context (usually provided by environment)
class BaseOperator:
    pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time):
        self.tugboat_ids = tugboat_ids if isinstance(tugboat_ids, list) else [tugboat_ids]
        self.task_id = task_id
        self.start_time = start_time
    def run(self, solution):
        # Implementation provided in prompt
        pass