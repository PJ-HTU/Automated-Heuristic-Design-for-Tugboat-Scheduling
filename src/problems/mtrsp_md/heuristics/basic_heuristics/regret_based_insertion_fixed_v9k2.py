import math
from typing import List, Dict, Tuple, Union

def regret_based_insertion_fixed_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-N Insertion heuristic with strict feasibility checks for:
    1. Fuel capacity (including return to home base).
    2. Base dispatch capacity (delta_b).
    3. Time windows and planning horizon.
    4. Multi-base return constraints.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Pre-calculate Tugboat States and Base Usage
    tug_states = [] # List of (node, time, fuel_used)
    base_dispatch_count = {} # Track delta_b
    
    # Initialize base counts
    for b_idx in range(1, problem_state['num_bases'] + 1):
        base_dispatch_count[-b_idx] = 0

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = current_sol.tugboat_base_assignment[k]
        hp_k = problem_state['tugboat_horsepower'][k]
        alpha_k = problem_state['tugboat_alpha'][k]
        beta_k = problem_state['tugboat_beta'][k]
        
        if not route:
            tug_states.append({'node': home_base, 'time': 0.0, 'fuel': 0.0})
        else:
            base_dispatch_count[home_base] += 1
            # Re-calculate cumulative fuel for the current route
            curr_fuel = 0.0
            prev_node = home_base
            curr_time = 0.0
            
            for task_id in route:
                # Travel to task
                t_travel = time_matrix.get(f"{prev_node}_{task_id}", 9999.0)
                curr_fuel += t_travel * beta_k * hp_k
                # Service
                s_duration = problem_state['task_service_time'][task_id-1]
                curr_time = current_sol.task_start_times[task_id]
                curr_fuel += s_duration * alpha_k * hp_k
                prev_node = task_id
                curr_time += s_duration
            
            tug_states.append({'node': prev_node, 'time': curr_time, 'fuel': curr_fuel})

    # 3. Evaluate Feasible Coalitions for each Uncompleted Task
    task_candidates = []
    
    for s_id in uncompleted_tasks:
        min_hp = problem_state['task_min_horsepower'][s_id-1]
        max_tugs = problem_state['task_max_tugs'][s_id-1]
        early_s = problem_state['task_time_window_lower'][s_id-1]
        late_s = problem_state['task_time_window_upper'][s_id-1]
        dur_s = problem_state['task_service_time'][s_id-1]
        
        feasible_tugs = []
        for k in range(num_tugboats):
            home_base = current_sol.tugboat_base_assignment[k]
            # Check Base Capacity if tugboat is currently at base
            if tug_states[k]['node'] == home_base:
                b_idx_in_list = abs(home_base) - 1
                if base_dispatch_count[home_base] >= problem_state['base_capacity'][b_idx_in_list]:
                    continue
            
            # Time and Fuel Check
            hp_k = problem_state['tugboat_horsepower'][k]
            fuel_cap = problem_state['tugboat_fuel_capacity'][k]
            
            # 1. Travel to task
            travel_to_key = f"{tug_states[k]['node']}_{s_id}"
            t_to = time_matrix.get(travel_to_key, 9999.0)
            arrival_time = tug_states[k]['time'] + t_to
            
            if arrival_time > late_s:
                continue
                
            start_time = max(arrival_time, early_s)
            fuel_to = t_to * problem_state['tugboat_beta'][k] * hp_k
            fuel_service = dur_s * problem_state['tugboat_alpha'][k] * hp_k
            
            # 2. Return to home base (Crucial for feasibility)
            # Node index for return: num_tasks + abs(home_base)
            dest_node = num_tasks + abs(home_base)
            travel_home_key = f"{s_id}_{dest_node}"
            t_home = time_matrix.get(travel_home_key, 9999.0)
            fuel_home = t_home * problem_state['tugboat_beta'][k] * hp_k
            
            total_fuel_needed = tug_states[k]['fuel'] + fuel_to + fuel_service + fuel_home
            total_time_needed = start_time + dur_s + t_home
            
            if total_fuel_needed <= fuel_cap and total_time_needed <= planning_horizon:
                cost = (fuel_to + fuel_service) # Marginal fuel cost
                feasible_tugs.append({
                    'id': k,
                    'ready_time': start_time,
                    'cost': cost
                })
        
        # Build coalitions
        feasible_tugs.sort(key=lambda x: x['cost'])
        coalition_options = []
        
        # Try a few different starting tugboats to get variety for Regret calculation
        for start_idx in range(min(len(feasible_tugs), 3)):
            curr_hp = 0.0
            curr_cost = 0.0
            selected_ids = []
            max_ready = 0.0
            
            for i in range(start_idx, len(feasible_tugs)):
                t = feasible_tugs[i]
                curr_hp += problem_state['tugboat_horsepower'][t['id']]
                curr_cost += t['cost']
                selected_ids.append(t['id'])
                max_ready = max(max_ready, t['ready_time'])
                
                if curr_hp >= min_hp:
                    if len(selected_ids) <= max_tugs:
                        coalition_options.append({'tugs': selected_ids, 'cost': curr_cost, 'time': max_ready})
                    break
        
        if coalition_options:
            coalition_options.sort(key=lambda x: x['cost'])
            regret = coalition_options[1]['cost'] - coalition_options[0]['cost'] if len(coalition_options) > 1 else 1000.0
            task_candidates.append({
                'task_id': s_id,
                'regret': regret,
                'best_option': coalition_options[0]
            })

    if not task_candidates:
        return None, algorithm_data

    # 4. Select task with maximum regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=best['best_option']['tugs'],
        task_id=best['task_id'],
        start_time=best['best_option']['time']
    ), algorithm_data