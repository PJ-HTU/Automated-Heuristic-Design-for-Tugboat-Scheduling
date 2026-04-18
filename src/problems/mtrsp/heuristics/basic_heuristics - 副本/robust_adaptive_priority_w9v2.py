from src.problems.mtrsp.components import *
import random
import math
from itertools import combinations

def robust_adaptive_priority_w9v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Priority Heuristic with Dynamic Scaling and Regret-based Logic.
    
    Improvements:
    - Continuous parameter scaling instead of discrete phases to reduce sensitivity.
    - Regret-based scoring to prioritize tasks with rapidly closing windows.
    - Soft-max selection (stochastic greediness) to improve robustness across instances.
    - Dynamic fuel safety margins based on distance to depot.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Initialize iteration data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate progress metrics (0.0 to 1.0)
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Continuous parameter scaling
    # Fuel weight decreases as deadline pressure increases
    fuel_weight = max(1.0, 3.5 - 2.5 * completion_rate)
    # Risk weight increases as we approach the end of the horizon
    risk_weight = 1.5 + 3.0 * completion_rate
    # Lookahead weight peaks in mid-game
    lookahead_weight = 2.0 + 2.0 * math.sin(math.pi * completion_rate)
    # Collaboration penalty transitions to a bonus in late game
    collab_adj = -25.0 * (1.0 - completion_rate) + 5.0 * completion_rate

    # Pre-calculate tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0
        fuel_used = 0.0
        
        if route:
            for t_id in route:
                travel = time_matrix.get(f'{curr_loc}_{t_id}', 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * travel
                start = current_solution.task_start_times[t_id]
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_id-1]
                curr_time = start + task_service_time[t_id-1]
                curr_loc = t_id
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used,
            'tasks_done': len(route)
        })

    def evaluate_task_options(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        viable = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            arrival = state['time'] + travel
            
            if arrival > task_tw_upper[t_idx]:
                continue
                
            service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_f = tugboat_beta[k] * tugboat_hp[k] * travel
            return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            total_f = state['fuel'] + travel_f + service_f + return_f
            if total_f > tugboat_fuel_cap[k]:
                continue
            
            # Efficiency score: work done per fuel unit
            eff = tugboat_hp[k] / (travel_f + service_f + 0.1)
            viable.append({'id': k, 'arrival': arrival, 'eff': eff, 'hp': tugboat_hp[k]})
        
        if not viable: return None
        
        # Determine best combination (Single or Multi)
        best_combo = None
        best_combo_score = -float('inf')
        
        # Sort by arrival time to minimize delays
        viable.sort(key=lambda x: x['arrival'])
        
        # 1. Check Singles
        for v in viable:
            if v['hp'] >= req_hp:
                start = max(v['arrival'], task_tw_lower[t_idx])
                # Score based on efficiency and minimal idle time
                score = v['eff'] * fuel_weight - (start - task_tw_lower[t_idx]) * 2.0
                if score > best_combo_score:
                    best_combo_score = score
                    best_combo = ([v['id']], start)
        
        # 2. Check Multi (only if single not found or late in game)
        if max_t > 1:
            for r in range(2, min(max_t + 1, len(viable) + 1)):
                # Heuristic: only check the earliest arriving tugboats to save computation
                for combo in combinations(viable[:max_t + 2], r):
                    total_hp = sum(c['hp'] for c in combo)
                    if total_hp < req_hp: continue
                    
                    start = max(max(c['arrival'] for c in combo), task_tw_lower[t_idx])
                    if start > task_tw_upper[t_idx]: continue
                    
                    avg_eff = sum(c['eff'] for c in combo) / r
                    score = avg_eff * fuel_weight - (start - task_tw_lower[t_idx]) * 2.5 + collab_adj
                    if score > best_combo_score:
                        best_combo_score = score
                        best_combo = ([c['id'] for c in combo], start)
                        
        return best_combo, best_combo_score

    # Evaluate all unassigned tasks
    candidates = []
    for task_id in unassigned_tasks:
        res = evaluate_task_options(task_id)
        if not res or not res[0]: continue
        
        (tugs, start), combo_score = res
        t_idx = task_id - 1
        
        # Risk: Inverse of slack time
        slack = task_tw_upper[t_idx] - start
        risk = 10.0 / (slack + 0.5)
        
        # Regret-like component: how many other tugboats could do this?
        # (Simplified: fewer options -> higher priority)
        options_count = sum(1 for k in range(num_tugboats) if tugboat_states[k]['time'] + 
                           time_matrix.get(f"{tugboat_states[k]['loc']}_{task_id}", 0.0) <= task_tw_upper[t_idx])
        regret_priority = 10.0 / (options_count + 1)
        
        total_priority = (combo_score + 
                          risk * risk_weight + 
                          regret_priority * lookahead_weight)
        
        candidates.append({
            'task_id': task_id,
            'tugboats': tugs,
            'start_time': start,
            'priority': total_priority
        })

    if not candidates:
        return None, algorithm_data

    # Robust Selection: Sort and pick from top 2 to avoid deterministic traps
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    # Use a small tournament selection or pick top
    selection_pool = candidates[:min(2, len(candidates))]
    selected = random.choice(selection_pool) if len(selection_pool) > 1 and random.random() < 0.1 else candidates[0]

    # Decide Operator
    tug_ids = selected['tugboats']
    t_id = selected['task_id']
    s_time = selected['start_time']
    
    # Safety check for Append vs Insert
    can_append = True
    for k in tug_ids:
        if current_solution.routes[k]:
            last_task = current_solution.routes[k][-1]
            finish_last = current_solution.task_start_times[last_task] + task_service_time[last_task-1]
            if s_time < finish_last:
                can_append = False
                break
    
    if can_append:
        operator = AppendTaskOperator(tugboat_ids=tug_ids, task_id=t_id, start_time=s_time)
    else:
        # Fallback to end of route insertion
        positions = [len(current_solution.routes[k]) for k in tug_ids]
        operator = InsertTaskOperator(tugboat_ids=tug_ids, task_id=t_id, positions=positions, start_time=s_time)
        
    return operator, algorithm_data