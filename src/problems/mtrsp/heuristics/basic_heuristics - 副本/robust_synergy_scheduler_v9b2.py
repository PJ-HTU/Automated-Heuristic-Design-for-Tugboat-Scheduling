from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple

def robust_synergy_scheduler_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A robust heuristic focusing on Synergistic Task Assignment with strict feasibility filtering.
    Fixes:
    1. Fuel Capacity Checks: Validates total fuel (transit + service + return to depot).
    2. Planning Horizon: Ensures return to depot is within T_max.
    3. Proper HP/Quantity constraints: Strictly follows task_max_tugs and task_min_horsepower.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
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

    # 1. Prioritize Tasks: Minimum Slack (Time Window Upper - Duration)
    prioritized_tasks = []
    for tid in unassigned_tasks:
        idx = tid - 1
        slack = task_tw_upper[idx] - task_service_time[idx]
        prioritized_tasks.append((tid, slack))
    
    # Sort tasks by urgency (slack)
    prioritized_tasks.sort(key=lambda x: x[1])

    for critical_task, _ in prioritized_tasks:
        task_idx = critical_task - 1
        req_hp = task_min_hp[task_idx]
        max_tugs = task_max_tugs[task_idx]
        duration = task_service_time[task_idx]
        
        # 2. Evaluate Candidate Tugboats with Full Circuit Feasibility
        candidate_tugs = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Travel to task entrance
            key_to_task = f"{curr_loc}_{critical_task}"
            if key_to_task not in time_matrix: continue
            t_to_task = time_matrix[key_to_task]
            
            arrival_time = state['current_time'] + t_to_task
            start_time = max(arrival_time, task_tw_lower[task_idx])
            end_time = start_time + duration
            
            # Return to depot travel
            key_to_depot = f"{critical_task}_{num_tasks + 1}" if 'num_tasks' in locals() else f"{critical_task}_{problem_state['num_tasks'] + 1}"
            t_to_depot = time_matrix.get(key_to_depot, 0)
            
            # Feasibility Check A: Time (Planning Horizon and Time Window)
            if start_time > task_tw_upper[task_idx] or (end_time + t_to_depot) > planning_horizon:
                continue
                
            # Feasibility Check B: Fuel
            # Fuel = Current + Travel to Task + Service + Return to Depot
            fuel_to_task = t_to_task * tug_beta[k] * tugboat_hp[k]
            fuel_service = duration * tug_alpha[k] * tugboat_hp[k]
            fuel_to_depot = t_to_depot * tug_beta[k] * tugboat_hp[k]
            total_projected_fuel = curr_fuel + fuel_to_task + fuel_service + fuel_to_depot
            
            if total_projected_fuel > tug_fuel_cap[k]:
                continue
                
            candidate_tugs.append({
                'id': k,
                'hp': tugboat_hp[k],
                'ready_time': start_time,
                'cost_metric': fuel_to_task + fuel_service # Efficiency focus
            })

        if not candidate_tugs:
            continue

        # 3. Form a Synergistic Group
        # Sort by ready_time first, then efficiency
        candidate_tugs.sort(key=lambda x: (x['ready_time'], x['cost_metric']))
        
        selected_group = []
        accumulated_hp = 0.0
        
        for tug in candidate_tugs:
            selected_group.append(tug)
            accumulated_hp += tug['hp']
            
            # Check if requirements met
            if accumulated_hp >= req_hp:
                if len(selected_group) <= max_tugs:
                    # Found a valid group
                    group_ids = [t['id'] for t in selected_group]
                    final_start_time = max(t['ready_time'] for t in selected_group)
                    
                    # One final check: does the latest start time still respect the window?
                    if final_start_time <= task_tw_upper[task_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=group_ids,
                            task_id=critical_task,
                            start_time=final_start_time
                        ), algorithm_data
                else:
                    # Too many tugboats, try to optimize the group by removing low-HP contributors
                    selected_group.sort(key=lambda x: x['hp'])
                    while len(selected_group) > max_tugs or (accumulated_hp - selected_group[0]['hp'] >= req_hp):
                        removed = selected_group.pop(0)
                        accumulated_hp -= removed['hp']
                        if accumulated_hp >= req_hp and len(selected_group) <= max_tugs:
                            group_ids = [t['id'] for t in selected_group]
                            final_start_time = max(t['ready_time'] for t in selected_group)
                            if final_start_time <= task_tw_upper[task_idx]:
                                return AppendTaskOperator(group_ids, critical_task, final_start_time), algorithm_data
                    break # Move to next task if this group formation failed

    return None, algorithm_data