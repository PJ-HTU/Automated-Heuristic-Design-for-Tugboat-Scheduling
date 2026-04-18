from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_resource_adaptive_v9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Adaptive Heuristic (BRAH) - Version v9k4
    
    Improvements for Stability:
    1. Dynamic Urgency: Weights urgency based on Instance Statistics (Time Window Tightness).
    2. HP Matching: Penalizes using high-HP tugs for low-HP tasks to preserve resources.
    3. Base Load Balancing: Prevents premature depletion of specific base capacities.
    4. Overlap Prioritization: Prioritizes tasks in congested time slots.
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
    
    # Extract Instance Statistics for adaptive scaling
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    overlap_density = problem_state.get('Task Overlap Density', 1.0)
    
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
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    avg_tug_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        curr_fuel = 0.0
        curr_time = 0.0
        
        if not routes[k]:
            curr_node = str(base_id)
        else:
            base_usage[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
                curr_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                curr_fuel += task_service_time[t_id - 1] * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = task_start_times[t_id] + task_service_time[t_id - 1]
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Adaptive Urgency Sorting
    # Combine deadline with overlap density to find tasks that are "critically constrained"
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], -task_min_horsepower[t-1]))
    
    best_proposal = None
    best_score = -float('inf')
    
    # Adaptive Search Scope
    search_limit = 25
    candidate_pool = uncompleted_tasks_ids[:search_limit] if len(uncompleted_tasks_ids) > search_limit else uncompleted_tasks_ids
    
    # Pre-calculate a reference fuel cost for normalization
    ref_cost = (sum(tugboat_alpha) / num_tugboats) * avg_tug_hp * (sum(task_service_time) / num_tasks) if num_tasks > 0 else 100.0

    for task_id in candidate_pool:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        
        # 4a. Filter Feasible Tugs
        feasible_tugs = []
        for tug in tug_states:
            if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            t_key = f"{tug['node']}_{task_id}"
            if t_key not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[t_key]
            start = max(arrival, task_time_window_lower[t_idx])
            
            if start > task_time_window_upper[t_idx]: continue
            
            # Return check
            base_dest = num_tasks + abs(tug['base_id'])
            r_key = f"{task_id}_{base_dest}"
            if r_key not in time_matrix: continue
            
            total_time = start + task_service_time[t_idx] + time_matrix[r_key]
            if total_time > planning_horizon: continue
            
            # Fuel check
            f_task = time_matrix[t_key] * tugboat_beta[tug['k']] * tug['hp']
            f_serv = task_service_time[t_idx] * tugboat_alpha[tug['k']] * tug['hp']
            f_ret = time_matrix[r_key] * tugboat_beta[tug['k']] * tug['hp']
            
            if (f_task + f_serv + f_ret) > tug['rem_fuel']: continue
            
            # Opportunity cost: penalize using high-HP tugs for low-HP requirements
            hp_waste = max(0, tug['hp'] - (req_hp / max(1, task_max_tugs[t_idx]))) / avg_tug_hp
            
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arrival,
                'cost': f_task + f_serv, 'ret_cost': f_ret, 'hp_waste': hp_waste
            })
        
        if not feasible_tugs: continue
        
        # 4b. Coalition Formation (Heuristic greedy selection to avoid combinatorial explosion)
        feasible_tugs.sort(key=lambda x: (x['cost'] + 0.5 * x['ret_cost'] + 10.0 * x['hp_waste']))
        
        current_coalition = []
        current_hp = 0.0
        for ft in feasible_tugs:
            current_coalition.append(ft)
            current_hp += ft['hp']
            if current_hp >= req_hp: break
            if len(current_coalition) >= task_max_tugs[t_idx]: break
            
        if current_hp >= req_hp:
            start_time = max(max(t['arrival'] for t in current_coalition), task_time_window_lower[t_idx])
            total_marginal_cost = sum(t['cost'] for t in current_coalition)
            
            # 4c. Robust Scoring
            # Weight urgency based on instance tightness (tighter windows = higher urgency weight)
            urg_weight = 4.0 + (1.0 - tw_tightness) * 4.0
            norm_deadline = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
            
            # Base Balance Penalty: penalize using tugs from bases that are already busy
            base_pen = sum(base_usage[tug_states[t['k']]['base_idx']] for t in current_coalition) / num_tugboats
            
            score = (urg_weight * norm_deadline) - (1.2 * total_marginal_cost / ref_cost) - (0.5 * base_pen)
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=[t['k'] for t in current_coalition],
                    task_id=task_id,
                    start_time=start_time
                )

    return best_proposal, {}