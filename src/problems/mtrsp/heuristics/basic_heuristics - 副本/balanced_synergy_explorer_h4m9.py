from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple, Any

def balanced_synergy_explorer_h4m9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    An improved heuristic focusing on Balanced Synergistic Assignment.
    Reduces variance by using a multi-criteria scoring for task selection and 
    a 'Best-Fit' horsepower logic for tugboat grouping.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 1. Multi-Criteria Task Prioritization
    # Instead of just slack, consider HP requirement and duration to identify 'hard' tasks
    scored_tasks = []
    for tid in unassigned_tasks:
        idx = tid - 1
        slack = task_tw_upper[idx] - task_service_time[idx]
        # Normalize HP requirement and duration relative to averages to create a 'difficulty' score
        hp_req = task_min_hp[idx]
        duration = task_service_time[idx]
        
        # Priority = Alpha * Slack + Beta * Difficulty
        # Lower score = higher priority. We weight slack heavily but use HP as a tie-breaker.
        score = slack * 1.0 + (1.0 / (hp_req + 1)) * 5.0 
        scored_tasks.append((tid, score))
    
    scored_tasks.sort(key=lambda x: x[1])

    for critical_task, _ in scored_tasks:
        task_idx = critical_task - 1
        req_hp = task_min_hp[task_idx]
        max_tugs_allowed = task_max_tugs[task_idx]
        duration = task_service_time[task_idx]
        
        # 2. Comprehensive Tugboat Evaluation
        feasible_candidates = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Travel to task entrance
            move_key = f"{curr_loc}_{critical_task}"
            if move_key not in time_matrix:
                continue
            
            t_travel = time_matrix[move_key]
            arrival_time = curr_time + t_travel
            start_time = max(arrival_time, task_tw_lower[task_idx])
            
            # Feasibility Check: Time Window
            if start_time > task_tw_upper[task_idx]:
                continue
                
            # Feasibility Check: Return journey and Planning Horizon
            return_key = f"{critical_task}_{num_tasks + 1}"
            t_return = time_matrix.get(return_key, 0)
            if (start_time + duration + t_return) > planning_horizon:
                continue
            
            # Feasibility Check: Fuel
            fuel_travel = t_travel * tug_beta[k] * tugboat_hp[k]
            fuel_service = duration * tug_alpha[k] * tugboat_hp[k]
            fuel_return = t_return * tug_beta[k] * tugboat_hp[k]
            total_fuel_needed = curr_fuel + fuel_travel + fuel_service + fuel_return
            
            if total_fuel_needed > tug_fuel_cap[k]:
                continue
            
            feasible_candidates.append({
                'id': k,
                'hp': tugboat_hp[k],
                'ready_time': start_time,
                'efficiency': fuel_travel + fuel_service
            })

        if not feasible_candidates:
            continue

        # 3. Best-Fit Synergistic Grouping
        # To reduce variance, we avoid using overkill HP. 
        # Sort by ready_time to meet the window, then by HP to find the smallest sufficient tugs.
        feasible_candidates.sort(key=lambda x: (x['ready_time'], x['hp']))
        
        selected_ids = []
        current_hp = 0.0
        
        # Greedy selection with a refinement step
        potential_group = []
        for cand in feasible_candidates:
            potential_group.append(cand)
            current_hp += cand['hp']
            
            if current_hp >= req_hp:
                if len(potential_group) <= max_tugs_allowed:
                    # Check if the latest ready time in this specific group still fits the window
                    final_start = max(c['ready_time'] for c in potential_group)
                    if final_start <= task_tw_upper[task_idx]:
                        # Refinement: Try to remove unnecessary tugboats from the start of the group
                        # to save them for other tasks (especially if they are high HP)
                        potential_group.sort(key=lambda x: x['hp'], reverse=True)
                        refined_group = []
                        refined_hp = 0.0
                        # Take only what is needed from the sorted list
                        for p in potential_group:
                            refined_group.append(p)
                            refined_hp += p['hp']
                            if refined_hp >= req_hp:
                                break
                        
                        if len(refined_group) <= max_tugs_allowed:
                            actual_start = max(c['ready_time'] for c in refined_group)
                            return AppendTaskOperator(
                                tugboat_ids=[c['id'] for c in refined_group],
                                task_id=critical_task,
                                start_time=actual_start
                            ), algorithm_data
                else:
                    # If we exceeded max_tugs, reset and try a different sorting for this task
                    # (e.g., prioritize high HP tugs to minimize count)
                    break

        # Secondary attempt for high-HP tasks: Sort by HP descending
        feasible_candidates.sort(key=lambda x: x['hp'], reverse=True)
        alt_group = []
        alt_hp = 0.0
        for cand in feasible_candidates:
            alt_group.append(cand)
            alt_hp += cand['hp']
            if alt_hp >= req_hp:
                if len(alt_group) <= max_tugs_allowed:
                    final_start = max(c['ready_time'] for c in alt_group)
                    if final_start <= task_tw_upper[task_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=[c['id'] for c in alt_group],
                            task_id=critical_task,
                            start_time=final_start
                        ), algorithm_data
                break

    return None, algorithm_data