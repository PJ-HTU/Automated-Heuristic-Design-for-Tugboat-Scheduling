from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_regret_adaptive_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Regret Adaptive Heuristic (RRAH) - Version v2f9
    
    Fixes feasibility issues by implementing strict fuel tracking, 
    correct base capacity counting, and synchronized coalition timing.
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
    base_capacity = problem_state['base_capacity'] # list indexed by 0..p-1
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Accurate Tugboat States
    # Base indexing: base_id is -1, -2... base_idx should be 0, 1...
    base_usage = {i: 0 for i in range(len(base_capacity))}
    tug_states = []
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(base_id)
        
        if routes[k]:
            base_usage[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
                curr_fuel += (travel_time * tugboat_beta[k] * tugboat_horsepower[k])
                # Service
                dur = task_service_time[t_id - 1]
                curr_fuel += (dur * tugboat_alpha[k] * tugboat_horsepower[k])
                curr_time = task_start_times[t_id] + dur
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'spent_fuel': curr_fuel, 'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Adaptive Urgency Logic
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    urgency_weight = 5.0 / (resource_slack + 0.2)
    
    best_proposal = None
    best_score = -float('inf')
    
    # Sort tasks by deadline (EDF)
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    for task_id in uncompleted_tasks_ids[:30]: # Look-ahead limit for efficiency
        t_idx = task_id - 1
        win_start = task_time_window_lower[t_idx]
        win_end = task_time_window_upper[t_idx]
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        duration = task_service_time[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            # C7: Base Departure Capacity
            if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            # C12 & C13: Time Propagation
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = max(tug['time'] + time_matrix[travel_key], win_start)
            if arrival_at_task > win_end: continue
            
            # Return to Base Check (C4 & C8 & C11)
            base_dest_node = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            if arrival_at_task + duration + return_travel_time > planning_horizon:
                continue
            
            # C14: Fuel Capacity (Total trip: spent + travel_to + service + return_to_base)
            f_to = time_matrix[travel_key] * tugboat_beta[tug['k']] * tug['hp']
            f_service = duration * tugboat_alpha[tug['k']] * tug['hp']
            f_return = return_travel_time * tugboat_beta[tug['k']] * tug['hp']
            
            if (tug['spent_fuel'] + f_to + f_service + f_return) > tugboat_fuel_capacity[tug['k']]:
                continue
                
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arrival_at_task,
                'cost': f_to + f_service, 'hp_waste': tug['hp'] - (req_hp/max_tugs)
            })
            
        if not feasible_tugs: continue
        
        # Greedy Coalition Formation
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['cost']))
        
        coalition = []
        current_hp = 0.0
        for ft in feasible_tugs:
            coalition.append(ft)
            current_hp += ft['hp']
            if current_hp >= req_hp:
                break
            if len(coalition) >= max_tugs:
                break
        
        if current_hp >= req_hp and len(coalition) <= max_tugs:
            start_time = max(c['arrival'] for c in coalition)
            
            # Re-verify window for the synchronized start time
            if start_time <= win_end:
                total_pure_cost = sum(c['cost'] for c in coalition)
                
                # Scoring: Priority to early deadlines, then low cost
                urgency = (planning_horizon - win_end) / planning_horizon
                norm_cost = total_pure_cost / 1000.0 # Heuristic scaling
                
                score = (urgency * urgency_weight) - norm_cost
                
                if score > best_score:
                    best_score = score
                    best_proposal = AppendTaskOperator(
                        tugboat_ids=[c['k'] for c in coalition],
                        task_id=task_id,
                        start_time=start_time
                    )

    return best_proposal, {}