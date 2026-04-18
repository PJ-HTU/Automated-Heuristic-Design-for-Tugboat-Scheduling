from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatial_temporal_regret_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatial-Temporal Regret & Bottleneck Balancing (STR-BB) Heuristic.
    
    This heuristic focuses on 'Regret' - identifying tasks that are becoming 
    critically difficult to serve due to dwindling resource windows or 
    decreasing tugboat availability.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Tugboat and Base States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': b_id})

    # 4. Evaluate Task Feasibility and Potential Coalitions
    task_evaluations = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        hp_req = task_hp_req[t_idx]
        
        # Determine feasible tugs for this specific task
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base Departure Check
            if not routes[k] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability & Time Window
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[t_key]
            if arrival > task_tw_upper[t_idx]: continue
            
            # Return to Base Check
            ret_node = num_tasks + abs(tug['base'])
            r_key = f"{tid}_{ret_node}"
            if r_key not in time_matrix: continue
            
            # Fuel Constraint
            fuel_needed = (time_matrix[t_key] * tug_betas[k] * tug['hp']) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                          (time_matrix[r_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_needed <= tug_fuel_cap[k]:
                feasible_tugs.append({
                    'id': k, 'arr': arrival, 'hp': tug['hp'], 'cost': fuel_needed, 'base': tug['base']
                })
        
        if not feasible_tugs: continue
        
        # Build the most efficient coalition (prioritizing HP fit and early start)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
        best_coalition = None
        best_coalition_score = float('inf')
        
        # Heuristic search for coalition: limit search space to 10 most promising tugs
        search_tugs = feasible_tugs[:min(len(feasible_tugs), 10)]
        max_v = min(len(search_tugs), task_max_vessels[t_idx])
        
        for r in range(1, max_v + 1):
            for combo in combinations(search_tugs, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_req: continue
                
                start_t = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if start_t > task_tw_upper[t_idx]: continue
                
                # Check return horizon
                if any(start_t + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                # Evaluation Metrics
                hp_waste = total_hp - hp_req
                fuel_cost = sum(c['cost'] for c in combo)
                idle_time = sum(start_t - c['arr'] for c in combo)
                
                # Base Diversity: prefer using tugs from the same base to keep other bases free
                bases_involved = len(set(c['base'] for c in combo))
                
                # Score: Lower is better
                score = (fuel_cost * 0.1) + (hp_waste * 0.5) + (idle_time * 5.0) + (bases_involved * 2.0)
                
                if score < best_coalition_score:
                    best_coalition_score = score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': start_t, 'score': score}
        
        if best_coalition:
            # Regret Analysis: How many other tugboats can serve this task?
            # A task with very few feasible tugs has high regret if not picked now.
            regret_factor = 1.0 / (len(feasible_tugs) + 0.1)
            
            # Urgency: Remaining time in window
            urgency = 1.0 / (task_tw_upper[t_idx] - best_coalition['start'] + 0.5)
            
            # Task Importance: High HP tasks are harder to satisfy
            hp_importance = hp_req / max(task_hp_req)
            
            selection_priority = (regret_factor * 40.0) + (urgency * 20.0) + (hp_importance * 10.0) - (best_coalition['score'] * 0.01)
            
            task_evaluations.append({
                'task_id': tid,
                'op': AppendTaskOperator(best_coalition['tugs'], tid, best_coalition['start']),
                'priority': selection_priority
            })

    # 5. Select Task with Highest Priority
    if not task_evaluations:
        return None, {}
    
    task_evaluations.sort(key=lambda x: x['priority'], reverse=True)
    return task_evaluations[0]['op'], {}