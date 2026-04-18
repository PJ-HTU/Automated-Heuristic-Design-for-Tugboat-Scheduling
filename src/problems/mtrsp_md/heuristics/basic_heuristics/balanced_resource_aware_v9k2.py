from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_resource_aware_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource-Aware Heuristic (BRAH) - Version v9k2
    
    Improves stability by combining look-ahead slack analysis, soft base-pressure 
    penalties, and task-specific normalized cost scaling.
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

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States & Base Pressure
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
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
                # Travel + Service
                curr_fuel += time_matrix.get(f"{prev_node}_{t_id}", 0.0) * tugboat_beta[k] * tugboat_horsepower[k]
                curr_fuel += task_service_time[t_id - 1] * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = task_start_times[t_id] + task_service_time[t_id - 1]
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time, 
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx, 'hp': tugboat_horsepower[k],
            'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Global Stats for Normalization
    avg_fuel_rate = sum(tugboat_alpha) / num_tugboats * (sum(tugboat_horsepower) / num_tugboats) if num_tugboats > 0 else 1.0

    # 5. Candidate Evaluation
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    best_proposal = None
    best_score = -float('inf')
    
    # Adaptive scope: Check urgent tasks first, but expand if needed
    search_pools = [uncompleted_tasks_ids[:15], uncompleted_tasks_ids[15:40], uncompleted_tasks_ids[40:]]
    
    for pool in search_pools:
        if not pool or best_proposal: continue
        
        for task_id in pool:
            t_idx = task_id - 1
            req_hp = task_min_horsepower[t_idx]
            max_tugs = task_max_tugs[t_idx]
            win_start, win_end = task_time_window_lower[t_idx], task_time_window_upper[t_idx]
            duration = task_service_time[t_idx]
            
            # Identify Feasible Individual Tugs
            candidates = []
            for tug in tug_states:
                k = tug['k']
                if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                    continue
                
                t_key = f"{tug['node']}_{task_id}"
                if t_key not in time_matrix: continue
                
                arr_time = tug['time'] + time_matrix[t_key]
                start_t = max(arr_time, win_start)
                
                if start_t > win_end: continue
                
                # Return check
                base_dest = num_tasks + abs(tug['base_id'])
                ret_key = f"{task_id}_{base_dest}"
                if ret_key not in time_matrix: continue
                ret_time = time_matrix[ret_key]
                
                if start_t + duration + ret_time > planning_horizon: continue
                
                f_trip = (time_matrix[t_key] * tugboat_beta[k] + duration * tugboat_alpha[k] + ret_time * tugboat_beta[k]) * tug['hp']
                if f_trip > tug['rem_fuel']: continue
                
                candidates.append({
                    'k': k, 'hp': tug['hp'], 'arrival': arr_time,
                    'm_cost': (time_matrix[t_key] * tugboat_beta[k] + duration * tugboat_alpha[k]) * tug['hp'],
                    'r_cost': ret_time * tugboat_beta[k] * tug['hp'],
                    'base_idx': tug['base_idx']
                })
            
            if not candidates: continue
            
            # Sort by weighted cost (prefer low immediate cost and efficient return)
            candidates.sort(key=lambda x: x['m_cost'] + 0.2 * x['r_cost'])
            
            # Coalition Search (limited to top 10 candidates for stability/speed)
            best_coalition = None
            min_coalition_cost = float('inf')
            
            for r in range(1, min(len(candidates), max_tugs) + 1):
                for combo in combinations(candidates[:10], r):
                    if sum(c['hp'] for c in combo) < req_hp: continue
                    
                    actual_start = max(max(c['arrival'] for c in combo), win_start)
                    if actual_start > win_end: continue
                    
                    total_m_cost = sum(c['m_cost'] for c in combo)
                    # Penalty for using more tugs than necessary
                    resource_penalty = 1.0 + (0.05 * (len(combo) - 1))
                    
                    # Pressure penalty for bases near capacity
                    pressure_penalty = 0.0
                    for c in combo:
                        usage_ratio = base_usage[c['base_idx']] / max(1, base_capacity[c['base_idx']])
                        if usage_ratio > 0.8: pressure_penalty += 50.0
                    
                    adjusted_cost = (total_m_cost * resource_penalty) + pressure_penalty
                    
                    if adjusted_cost < min_coalition_cost:
                        min_coalition_cost = adjusted_cost
                        best_coalition = {
                            'tugs': [c['k'] for c in combo],
                            'start': actual_start,
                            'cost': total_m_cost
                        }
            
            if best_coalition:
                # Scoring for Global Selection
                # 1. Urgency: How close is the deadline relative to duration?
                slack = (win_end - win_start)
                urgency = (planning_horizon - win_end) / planning_horizon
                tightness = duration / (slack + 0.1)
                
                # 2. Cost: Normalized by a local task-specific scale
                norm_cost = best_coalition['cost'] / (avg_fuel_rate * (duration + 0.5))
                
                # Score: High urgency and tightness, low cost
                score = (4.0 * urgency) + (1.5 * min(2.0, tightness)) - (1.2 * norm_cost)
                
                if score > best_score:
                    best_score = score
                    best_proposal = AppendTaskOperator(
                        tugboat_ids=best_coalition['tugs'],
                        task_id=task_id,
                        start_time=best_coalition['start']
                    )
                    
    return best_proposal, {}