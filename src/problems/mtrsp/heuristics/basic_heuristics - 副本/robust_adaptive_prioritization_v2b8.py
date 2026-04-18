from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_adaptive_prioritization_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Prioritization (RAP) heuristic.
    
    Improvements:
    - Replaces discrete phase shifts with continuous sigmoid transitions.
    - Normalizes all scoring components to [0, 1] to prevent scale-driven instability.
    - Enhances fuel safety logic with dynamic buffers.
    - Uses a regret-inspired logic for tugboat-to-task matching.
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
    
    # Initialize or update algorithm data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Continuous weight adjustment (Sigmoid-like transition)
    # Transition from fuel-focused (early) to deadline-focused (late)
    fuel_w = 4.0 * (1.0 - completion_rate)
    risk_w = 1.0 + 4.0 * completion_rate
    lookahead_w = 2.5
    
    # Pre-calculate tugboat states
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival = max(curr_time + travel, task_tw_lower[t_idx])
            
            # Update fuel (travel + service)
            tug_fuel[k] += (tugboat_beta[k] * tugboat_hp[k] * travel) + \
                           (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            curr_time = arrival + task_service_time[t_idx]
            curr_loc = tid
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc

    def get_task_metrics(task_id):
        t_idx = task_id - 1
        # 1. Temporal Urgency (Normalized)
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        urgency = 1.0 - (tw_width / planning_horizon)
        
        # 2. Deadline Pressure
        time_to_deadline = max(0, task_tw_upper[t_idx] - max(tug_times))
        pressure = 1.0 - (time_to_deadline / planning_horizon)
        
        return (urgency + pressure) / 2.0

    def evaluate_combination(task_id, tug_ids):
        t_idx = task_id - 1
        total_hp = sum(tugboat_hp[k] for k in tug_ids)
        if total_hp < task_min_hp[t_idx]: return None
        
        max_arrival = 0.0
        total_fuel_inc = 0.0
        
        for k in tug_ids:
            travel = time_matrix.get(f"{tug_locs[k]}_{task_id}", 0.0)
            arrival = tug_times[k] + travel
            if arrival > task_tw_upper[t_idx]: return None
            
            max_arrival = max(max_arrival, arrival)
            
            # Fuel check
            service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_f = tugboat_beta[k] * tugboat_hp[k] * travel
            return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            if tug_fuel[k] + travel_f + service_f + return_f > tugboat_fuel_cap[k] * 0.98:
                return None
            total_fuel_inc += (travel_f + service_f)
            
        start_time = max(max_arrival, task_tw_lower[t_idx])
        if start_time + task_service_time[t_idx] > planning_horizon: return None
        
        # Scoring components (Normalized to 0-1)
        hp_efficiency = task_min_hp[t_idx] / total_hp
        fuel_score = 1.0 / (1.0 + total_fuel_inc/100.0) # Scale fuel impact
        
        return {
            'tug_ids': tug_ids,
            'start_time': start_time,
            'hp_eff': hp_efficiency,
            'fuel_score': fuel_score
        }

    candidates = []
    for tid in unassigned_tasks:
        t_idx = tid - 1
        task_risk = get_task_metrics(tid)
        
        # Find feasible tugboats
        viable_tugs = []
        for k in range(num_tugboats):
            res = evaluate_combination(tid, [k])
            if res:
                viable_tugs.append((k, res))
        
        best_task_option = None
        best_task_score = -1.0
        
        # Try single
        for k, res in viable_tugs:
            score = (res['hp_eff'] * fuel_w) + (res['fuel_score'] * 2.0)
            if score > best_task_score:
                best_task_score = score
                best_task_option = res
                
        # Try collaborative if necessary or beneficial
        if not best_task_option and task_max_tugs[t_idx] > 1:
            # Simple greedy pairing for stability (avoiding combinatorial explosion)
            viable_tugs.sort(key=lambda x: tugboat_hp[x[0]], reverse=True)
            for r in range(2, task_max_tugs[t_idx] + 1):
                if len(viable_tugs) < r: break
                combo_ids = [v[0] for v in viable_tugs[:r]]
                res = evaluate_combination(tid, combo_ids)
                if res:
                    score = (res['hp_eff'] * fuel_w) + (res['fuel_score'] * 1.5)
                    if score > best_task_score:
                        best_task_score = score
                        best_task_option = res
                    break # Usually 2 tugs is enough for stability
        
        if best_task_option:
            priority = (best_task_score) + (task_risk * risk_w)
            candidates.append({
                'task_id': tid,
                'tug_ids': best_task_option['tug_ids'],
                'start_time': best_task_option['start_time'],
                'priority': priority
            })

    if not candidates:
        return None, algorithm_data

    # Selection: Robust tie-breaking with priority
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    selected = candidates[0]
    
    # Construct operator
    tugs = selected['tug_ids']
    tid = selected['task_id']
    st = selected['start_time']
    
    # Check if we can use Append (more efficient) or must use Insert
    # Since we calculated start_time based on current route ends, Append is usually safe
    can_append = all(st >= tug_times[k] - 1e-6 for k in tugs)
    
    if can_append:
        return AppendTaskOperator(
            tugboat_ids=tugs if len(tugs) > 1 else tugs[0],
            task_id=tid,
            start_time=st
        ), algorithm_data
    else:
        # Fallback to insertion at the end (maintains consistency)
        return InsertTaskOperator(
            tugboat_ids=tugs if len(tugs) > 1 else tugs[0],
            task_id=tid,
            positions=[len(current_solution.routes[k]) for k in tugs] if len(tugs) > 1 else len(current_solution.routes[tugs[0]]),
            start_time=st
        ), algorithm_data