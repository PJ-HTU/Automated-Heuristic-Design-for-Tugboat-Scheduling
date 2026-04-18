from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def dynamic_robust_scheduling_j9v4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Robust Scheduling (DRS) - Version j9v4
    
    An enhanced constructive heuristic designed to minimize performance variance by 
    dynamically adjusting scoring logic based on instance-level statistics.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    # Instance Statistics for Adaptation
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States
    tug_states = []
    base_departure_counts = {abs(b)-1: 0 for b in range(-1, -problem_state['num_bases']-1, -1)}
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        curr_fuel, curr_time = 0.0, 0.0
        
        if not routes[k]:
            curr_node = str(base_id)
        else:
            base_departure_counts[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
                curr_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                s_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                curr_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = s_start + s_dur
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'remaining_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'beta': tugboat_beta[k],
            'alpha': tugboat_alpha[k], 'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Adaptive Scoring Weights
    # If time windows are tight, prioritize urgency. If resources are tight, prioritize fuel.
    urgency_weight = 4.0 + (1.0 - tw_tightness) * 3.0
    cost_weight = 1.0 + (1.0 / (resource_slack + 0.1))
    
    # 5. Pre-calculate Task "Difficulty" (Number of compatible tugboats)
    task_feasibility_count = {}
    for task_id in uncompleted_tasks_ids:
        count = 0
        for tug in tug_states:
            if f"{tug['node']}_{task_id}" in time_matrix: count += 1
        task_feasibility_count[task_id] = count

    # 6. Search for Best Operator
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_feasibility_count[t]))
    
    best_proposal = None
    best_score = -float('inf')
    
    # Check tasks in batches to balance global vs local optimality
    search_limit = 15
    candidate_pool = uncompleted_tasks_ids[:search_limit] if len(uncompleted_tasks_ids) > search_limit else uncompleted_tasks_ids

    for task_id in candidate_pool:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Identify Feasible Tugboats
        feasible_tugs = []
        for tug in tug_states:
            if tug['is_at_base'] and base_departure_counts[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            tk = f"{tug['node']}_{task_id}"
            if tk not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[tk]
            start = max(arrival, task_time_window_lower[t_idx])
            if start > task_time_window_upper[t_idx]: continue
            
            # Return path check
            base_dest = num_tasks + abs(tug['base_id'])
            rk = f"{task_id}_{base_dest}"
            if rk not in time_matrix: continue
            
            duration = task_service_time[t_idx]
            if start + duration + time_matrix[rk] > planning_horizon: continue
            
            fuel_needed = (time_matrix[tk] * tug['beta'] + duration * tug['alpha'] + time_matrix[rk] * tug['beta']) * tug['hp']
            if fuel_needed > tug['remaining_fuel']: continue
            
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arrival,
                'marginal_cost': (time_matrix[tk] * tug['beta'] + duration * tug['alpha']) * tug['hp'],
                'return_dist': time_matrix[rk]
            })
        
        if not feasible_tugs: continue
        
        # Coalition Building (Greedy with look-ahead)
        feasible_tugs.sort(key=lambda x: (x['marginal_cost'], x['return_dist']))
        
        current_hp = 0
        selected_tugs = []
        latest_arrival = 0
        total_marginal_cost = 0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= max_tugs: break
            selected_tugs.append(ft['k'])
            current_hp += ft['hp']
            latest_arrival = max(latest_arrival, ft['arrival'])
            total_marginal_cost += ft['marginal_cost']
            if current_hp >= req_hp: break
            
        if current_hp >= req_hp:
            start_time = max(latest_arrival, task_time_window_lower[t_idx])
            
            # Scoring Logic
            # 1. Urgency: How close to the deadline?
            urgency_val = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
            # 2. Cost: Relative to tugboat's capacity
            cost_val = total_marginal_cost / (sum(tugboat_fuel_capacity) / num_tugboats)
            # 3. Bottleneck: Reward serving tasks with few options
            bottleneck_bonus = 1.0 / (task_feasibility_count[task_id] + 1)
            
            score = (urgency_weight * urgency_val) - (cost_weight * cost_val) + (2.0 * bottleneck_bonus)
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=start_time
                )

    return best_proposal, {}