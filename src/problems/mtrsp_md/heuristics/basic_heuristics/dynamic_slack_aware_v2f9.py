from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def dynamic_slack_aware_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Slack-Aware Heuristic (DSAH) - Version v2f9
    
    Improves stability by dynamically adjusting weighting factors based on instance 
    statistics and incorporating look-ahead logic for idle time management.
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
    
    # Instance Stats for Adaptive Weighting
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    
    current_solution = problem_state['current_solution']
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times
    routes = current_solution.routes

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    # Normalization factor for fuel
    avg_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    avg_fuel_rate_service = (sum(tugboat_alpha) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    avg_fuel_rate_travel = (sum(tugboat_beta) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    ref_fuel = (1.5 * avg_fuel_rate_travel) + (2.0 * avg_fuel_rate_service) # ~3.5 hours of activity

    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(base_id)
        
        if routes[k]:
            base_usage[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                curr_fuel += time_matrix.get(f"{prev_node}_{t_id}", 0.0) * tugboat_beta[k] * tugboat_horsepower[k]
                curr_fuel += task_service_time[t_id - 1] * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = task_start_times[t_id] + task_service_time[t_id - 1]
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time, 
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'is_at_base': not routes[k]
        })

    # 4. Dynamic Weighting Logic
    # If slack is low, urgency is much more important. If slack is high, fuel efficiency matters.
    urgency_weight = 6.0 / (resource_slack + 0.1)
    cost_weight = 1.0 + (resource_slack * 0.5)
    
    best_proposal = None
    best_score = -float('inf')
    
    # Evaluate candidates
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    # Broaden search slightly for better stability
    candidates = uncompleted_tasks_ids[:30]
    
    for task_id in candidates:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[travel_key]
            start = max(arrival, task_time_window_lower[t_idx])
            
            if start > task_time_window_upper[t_idx]: continue
            
            # Check return home
            base_dest = num_tasks + abs(tug['base_id'])
            ret_key = f"{task_id}_{base_dest}"
            if ret_key not in time_matrix: continue
            
            duration = task_service_time[t_idx]
            if start + duration + time_matrix[ret_key] > planning_horizon: continue
            
            f_travel = time_matrix[travel_key] * tugboat_beta[tug['k']] * tug['hp']
            f_service = duration * tugboat_alpha[tug['k']] * tug['hp']
            f_return = time_matrix[ret_key] * tugboat_beta[tug['k']] * tug['hp']
            
            if (f_travel + f_service + f_return) > tug['rem_fuel']: continue
            
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arrival,
                'cost': f_travel + f_service, 'idle': start - tug['time']
            })
            
        if not feasible_tugs: continue
        
        # Build coalition: Greedy selection of best fit for this task
        feasible_tugs.sort(key=lambda x: (x['cost'] + x['idle'] * avg_fuel_rate_travel))
        
        coalition = []
        current_hp = 0.0
        for ft in feasible_tugs:
            if current_hp < req_hp or (len(coalition) < max_tugs_allowed and ft['hp'] > avg_hp * 0.8):
                coalition.append(ft)
                current_hp += ft['hp']
            if current_hp >= req_hp and len(coalition) >= 1:
                break
                
        if current_hp >= req_hp and len(coalition) <= max_tugs_allowed:
            start_time = max(max(t['arrival'] for t in coalition), task_time_window_lower[t_idx])
            total_coalition_cost = sum(t['cost'] for t in coalition)
            
            # Scoring
            urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
            cost_norm = total_coalition_cost / (ref_fuel * len(coalition))
            
            # Idle penalty: Penalize large gaps that fragment tugboat schedules
            avg_idle = sum(t['idle'] for t in coalition) / len(coalition)
            idle_norm = avg_idle / planning_horizon
            
            score = (urgency_weight * urgency) - (cost_weight * cost_norm) - (2.0 * idle_norm)
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=[t['k'] for t in coalition],
                    task_id=task_id,
                    start_time=start_time
                )

    return best_proposal, {}