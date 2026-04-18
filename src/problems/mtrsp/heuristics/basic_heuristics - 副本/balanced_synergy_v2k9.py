from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple

def balanced_synergy_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved heuristic: Balanced Synergy Scheduler.
    Reduces performance variance by using a multi-criteria urgency score for tasks
    and a waste-minimizing tugboat selection strategy.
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
    # Scoring tasks based on urgency (slack) and resource intensity (HP)
    scored_tasks = []
    for tid in unassigned_tasks:
        idx = tid - 1
        slack = task_tw_upper[idx] - task_service_time[idx]
        # Normalize HP requirement relative to average available
        hp_intensity = task_min_hp[idx] / (sum(tugboat_hp) / num_tugboats)
        # Lower slack and higher HP intensity increases priority
        priority_score = slack - (hp_intensity * 2.0) 
        scored_tasks.append((tid, priority_score))
    
    # Sort tasks by priority score (lower is more urgent/important)
    scored_tasks.sort(key=lambda x: x[1])

    for critical_task, _ in scored_tasks:
        task_idx = critical_task - 1
        req_hp = task_min_hp[task_idx]
        max_tugs_allowed = task_max_tugs[task_idx]
        duration = task_service_time[task_idx]
        
        # 2. Identify all feasible tugboats for this specific task
        feasible_candidates = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            key_to_task = f"{curr_loc}_{critical_task}"
            if key_to_task not in time_matrix:
                continue
            
            t_to_task = time_matrix[key_to_task]
            arrival_time = curr_time + t_to_task
            potential_start = max(arrival_time, task_tw_lower[task_idx])
            
            # Basic Time Window Feasibility
            if potential_start > task_tw_upper[task_idx]:
                continue
                
            # Return to depot feasibility check
            key_to_depot = f"{critical_task}_{num_tasks + 1}"
            t_to_depot = time_matrix.get(key_to_depot, 0)
            if (potential_start + duration + t_to_depot) > planning_horizon:
                continue
            
            # Fuel Feasibility
            f_to_task = t_to_task * tug_beta[k] * tugboat_hp[k]
            f_service = duration * tug_alpha[k] * tugboat_hp[k]
            f_to_depot = t_to_depot * tug_beta[k] * tugboat_hp[k]
            if (curr_fuel + f_to_task + f_service + f_to_depot) > tug_fuel_cap[k]:
                continue
                
            feasible_candidates.append({
                'id': k,
                'hp': tugboat_hp[k],
                'ready_at_site': potential_start,
                'efficiency': tug_alpha[k] + tug_beta[k]
            })

        if not feasible_candidates:
            continue

        # 3. Synergistic Group Selection Logic
        # Sort candidates primarily by ready time, but secondarily by HP (to save big tugs)
        feasible_candidates.sort(key=lambda x: (x['ready_at_site'], x['hp']))
        
        # We try to find a subset that satisfies HP with minimum "Waste" (over-provisioning)
        best_group = None
        min_waste = float('inf')
        
        # Sliding window / Greedy approach to find a valid group
        for i in range(len(feasible_candidates)):
            current_group = []
            current_hp = 0
            latest_start = 0
            
            for j in range(i, len(feasible_candidates)):
                c = feasible_candidates[j]
                current_group.append(c)
                current_hp += c['hp']
                latest_start = max(latest_start, c['ready_at_site'])
                
                if latest_start > task_tw_upper[task_idx]:
                    break
                
                if current_hp >= req_hp:
                    if len(current_group) <= max_tugs_allowed:
                        waste = current_hp - req_hp
                        # Preference for groups that start earlier and waste less HP
                        # Scale waste to be a secondary tie-breaker to time
                        score = latest_start * 100 + waste 
                        if score < min_waste:
                            min_waste = score
                            best_group = ([t['id'] for t in current_group], latest_start)
                    break # Found a valid group starting with candidate i
        
        if best_group:
            g_ids, g_start = best_group
            return AppendTaskOperator(
                tugboat_ids=g_ids,
                task_id=critical_task,
                start_time=g_start
            ), algorithm_data

    return None, algorithm_data