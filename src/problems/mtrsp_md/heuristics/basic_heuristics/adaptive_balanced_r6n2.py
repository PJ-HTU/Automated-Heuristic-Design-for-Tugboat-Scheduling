from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def adaptive_balanced_r6n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Balanced Heuristic (ABH) - Version r6n2
    
    This heuristic improves stability by dynamically balancing urgency, fuel efficiency, 
    and resource availability based on instance-specific statistics.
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
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Instance Context
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # Calculate global tightness for adaptive weighting
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    # High tightness -> focus on urgency (5.0+); Low tightness -> focus on fuel (reduce urgency weight)
    urgency_weight = 3.0 + (4.0 * (1.0 - tw_tightness))
    
    # 3. Tugboat States
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    avg_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    avg_fuel_rate_service = (sum(tugboat_alpha) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    avg_fuel_rate_travel = (sum(tugboat_beta) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    ref_cost = (1.5 * avg_fuel_rate_travel) + (2.0 * avg_fuel_rate_service) # Reference for normalization

    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        curr_fuel, curr_time = 0.0, 0.0
        
        if not routes[k]:
            curr_node = str(base_id)
        else:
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
            'base_id': base_id, 'base_idx': base_idx, 'hp': tugboat_horsepower[k],
            'beta': tugboat_beta[k], 'alpha': tugboat_alpha[k], 'is_idle': not routes[k]
        })

    # 4. Task Selection
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_min_horsepower[t-1]))
    
    best_proposal = None
    best_score = -float('inf')
    
    # Search Scope: Check top 25% of tasks or at least 15 tasks
    search_limit = max(15, len(uncompleted_tasks_ids) // 4)
    candidates = uncompleted_tasks_ids[:search_limit] if len(uncompleted_tasks_ids) > search_limit else uncompleted_tasks_ids

    for task_id in candidates:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        win_start, win_end = task_time_window_lower[t_idx], task_time_window_upper[t_idx]
        duration = task_service_time[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            if tug['is_idle'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            tk = f"{tug['node']}_{task_id}"
            if tk not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[tk]
            start = max(arrival, win_start)
            if start > win_end or start + duration > planning_horizon: continue
            
            base_dest = num_tasks + abs(tug['base_id'])
            rk = f"{task_id}_{base_dest}"
            if rk not in time_matrix: continue
            
            f_task = time_matrix[tk] * tug['beta'] * tug['hp']
            f_serv = duration * tug['alpha'] * tug['hp']
            f_ret = time_matrix[rk] * tug['beta'] * tug['hp']
            
            if (f_task + f_serv + f_ret) > tug['rem_fuel']: continue
            if start + duration + time_matrix[rk] > planning_horizon: continue
            
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arrival,
                'cost': f_task + f_serv, 'ret_cost': f_ret,
                'base_bias': base_usage[tug['base_idx']] / base_capacity[tug['base_idx']]
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by arrival time first (to minimize delay) then by cost
        feasible_tugs.sort(key=lambda x: (max(x['arrival'], win_start), x['cost']))
        
        # Coalition Search
        local_best = None
        # Narrow subset to top 10 tugs to avoid combinatorial explosion and prioritize response time
        subset = feasible_tugs[:10]
        for r in range(1, min(len(subset), max_tugs) + 1):
            for combo in combinations(subset, r):
                total_hp = sum(t['hp'] for t in combo)
                if total_hp < req_hp: continue
                
                # Check HP efficiency: avoid wasting giant tugs on small tasks
                hp_waste_ratio = total_hp / req_hp if req_hp > 0 else 1.0
                if hp_waste_ratio > 2.5 and r > 1: continue 

                start_t = max(max(t['arrival'] for t in combo), win_start)
                if start_t > win_end: continue
                
                total_cost = sum(t['cost'] for t in combo)
                total_ret = sum(t['ret_cost'] for t in combo)
                avg_base_load = sum(t['base_bias'] for t in combo) / r
                
                # Composite metric for coalition quality
                metric = total_cost + (0.2 * total_ret) + (10.0 * avg_base_load)
                
                if local_best is None or metric < local_best['metric']:
                    local_best = {'tugs': [t['k'] for t in combo], 'start': start_t, 'metric': metric, 'cost': total_cost}

        if local_best:
            # Global scoring (Normalized)
            urgency = (planning_horizon - win_end) / planning_horizon
            cost_score = local_best['cost'] / (ref_cost * len(local_best['tugs']))
            
            # Final score: High urgency and low cost/HP-waste is better
            score = (urgency_weight * urgency) - (1.2 * cost_score)
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=local_best['tugs'],
                    task_id=task_id,
                    start_time=local_best['start']
                )

    return best_proposal, {}