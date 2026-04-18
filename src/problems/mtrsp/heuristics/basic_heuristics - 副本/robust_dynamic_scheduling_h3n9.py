from src.problems.mtrsp.components import *
import random
import math

def robust_dynamic_scheduling_h3n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Dynamic Scheduling Heuristic with Smooth Adaptive Weights.
    
    Improvements:
    - Replaces hard phase shifts with continuous weight functions.
    - Normalizes temporal urgency relative to the planning horizon.
    - Enhances fuel feasibility checks with dynamic buffers.
    - Uses a robust scoring system for tugboat-to-task matching.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem parameters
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
    
    # Initialize/Update algorithm data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Progress-based weight scaling (Smooth transitions)
    progress = len(assigned_tasks) / num_tasks
    # sigmoid-like weights
    w_fuel = 4.0 - (progress * 3.0)      # Decreases 4.0 -> 1.0
    w_urgency = 1.0 + (progress * 4.0)   # Increases 1.0 -> 5.0
    w_lookahead = 2.5                    # Stable lookahead
    
    # Calculate Tugboat States
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        fuel_sum = 0.0
        for tid in route:
            t_idx = tid - 1
            travel_t = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            fuel_sum += tugboat_beta[k] * tugboat_hp[k] * travel_t
            start_t = current_solution.task_start_times[tid]
            fuel_sum += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            curr_time = start_t + task_service_time[t_idx]
            curr_loc = tid
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc
        tug_fuel[k] = fuel_sum

    def get_eval(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # 1. Identify Candidate Tugboats
        candidates = []
        for k in range(num_tugboats):
            travel_t = time_matrix.get(f"{tug_locs[k]}_{task_id}", 0.0)
            arrival = tug_times[k] + travel_t
            if arrival > task_tw_upper[t_idx]:
                continue
                
            # Fuel check including return trip
            return_t = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_f = tugboat_beta[k] * tugboat_hp[k] * (travel_t + return_t)
            
            if tug_fuel[k] + service_f + travel_f > tugboat_fuel_cap[k] * 0.98:
                continue
                
            candidates.append({
                'id': k,
                'arrival': arrival,
                'hp': tugboat_hp[k],
                'fuel_cost': service_f + travel_f,
                'efficiency': req_hp / tugboat_hp[k] if tugboat_hp[k] >= req_hp else 1.0
            })
            
        if not candidates:
            return None

        # 2. Find Best Combination for this task
        best_combo = None
        best_combo_score = -float('inf')
        
        # Try Single
        for c in candidates:
            if c['hp'] >= req_hp:
                start_t = max(c['arrival'], task_tw_lower[t_idx])
                if start_t + task_service_time[t_idx] > planning_horizon: continue
                # Score: efficiency + early start preference
                score = (c['efficiency'] * 20.0) - (start_t * 0.5)
                if score > best_combo_score:
                    best_combo_score = score
                    best_combo = ([c['id']], start_t)
        
        # Try Multi (if no good single or if multi is much better)
        if max_k > 1 and len(candidates) > 1:
            candidates.sort(key=lambda x: x['arrival'])
            # Simple heuristic for collaboration: take top N needed to meet HP
            subset = []
            current_hp = 0
            for c in candidates:
                subset.append(c)
                current_hp += c['hp']
                if current_hp >= req_hp:
                    if len(subset) <= max_k:
                        start_t = max(max(s['arrival'] for s in subset), task_tw_lower[t_idx])
                        if start_t + task_service_time[t_idx] <= planning_horizon:
                            score = (req_hp / current_hp * 15.0) - (start_t * 0.8) - (len(subset) * 5.0)
                            if score > best_combo_score:
                                best_combo_score = score
                                best_combo = ([s['id'] for s in subset], start_t)
                    break
        
        if not best_combo:
            return None
            
        # 3. Task Urgency and Priority
        # Normalized window pressure
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        urgency = (planning_horizon - task_tw_upper[t_idx]) / planning_horizon
        window_pressure = 1.0 / (tw_width / planning_horizon + 0.05)
        
        # Lookahead: how many other unassigned tasks are reachable after this?
        reachable_after = 0
        end_t = best_combo[1] + task_service_time[t_idx]
        for other_id in unassigned_tasks:
            if other_id == task_id: continue
            dist = time_matrix.get(f"{task_id}_{other_id}", 100.0)
            if end_t + dist <= task_tw_upper[other_id - 1]:
                reachable_after += 1
        
        priority = (urgency * w_urgency * 10.0 + 
                    window_pressure * 5.0 + 
                    reachable_after * w_lookahead + 
                    best_combo_score * w_fuel)
        
        # Add small noise to reduce deterministic bias across iterations
        priority += random.uniform(0, 0.1)
        
        return {
            'task_id': task_id,
            'tugboats': best_combo[0],
            'start_time': best_combo[1],
            'priority': priority
        }

    # Evaluate all and pick the best
    task_evaluations = []
    for tid in unassigned_tasks:
        res = get_eval(tid)
        if res:
            task_evaluations.append(res)
            
    if not task_evaluations:
        return None, algorithm_data
        
    selected = max(task_evaluations, key=lambda x: x['priority'])
    
    # Check if we can use Append (cleaner) or must use Insert
    # Since we always calculate arrival based on the end of the current route,
    # Append is logically correct for a constructive heuristic.
    operator = AppendTaskOperator(
        tugboat_ids=selected['tugboats'] if len(selected['tugboats']) > 1 else selected['tugboats'][0],
        task_id=selected['task_id'],
        start_time=selected['start_time']
    )
    
    return operator, algorithm_data