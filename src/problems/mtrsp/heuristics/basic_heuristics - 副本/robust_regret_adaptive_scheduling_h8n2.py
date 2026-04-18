from src.problems.mtrsp.components import *
import math
import numpy as np

def robust_regret_adaptive_scheduling_h8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Regret-based Adaptive Scheduling Heuristic.
    
    Strategy:
    1. Regret-based Prioritization: Uses a 2-regret logic to identify tasks that must be 
       scheduled now or lost, reducing variance across tight-window instances.
    2. Dynamic Feature Normalization: Normalizes scores based on the current candidate 
       pool to ensure stable behavior across different instance scales.
    3. Resource-Aware Collaboration: Adjusts the cost of using multiple tugboats based 
       on the global ratio of required vs. available horsepower.
    4. Flexible Insertion: Prefers appending but maintains consistency with temporal constraints.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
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
    
    # Initialize/Update Algorithm Data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate current tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locs = [0] * num_tugboats
    tugboat_fuel_left = [tugboat_fuel_cap[k] for k in range(num_tugboats)]
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel_t = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival = curr_time + travel_t
            start = current_solution.task_start_times.get(tid, arrival)
            duration = task_service_time[t_idx]
            
            # Fuel calc
            f_travel = tugboat_beta[k] * tugboat_hp[k] * travel_t
            f_service = tugboat_alpha[k] * tugboat_hp[k] * duration
            tugboat_fuel_left[k] -= (f_travel + f_service)
            
            curr_time = start + duration
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locs[k] = curr_loc

    # Pre-calculate global resource pressure for adaptive collaboration penalty
    total_req_hp = sum(task_min_hp[t-1] for t in unassigned_tasks)
    total_avail_hp = sum(tugboat_hp)
    hp_pressure = total_req_hp / (total_avail_hp + 1.0)

    def evaluate_task_options(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        # Find all feasible single tugboats
        for k in range(num_tugboats):
            travel_t = time_matrix.get(f"{tugboat_end_locs[k]}_{task_id}", 0.0)
            arrival = tugboat_end_times[k] + travel_t
            if arrival > task_tw_upper[t_idx]: continue
            
            f_task = (tugboat_beta[k] * travel_t + tugboat_alpha[k] * task_service_time[t_idx]) * tugboat_hp[k]
            f_return = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            if f_task + f_return > tugboat_fuel_left[k]: continue
            
            start_t = max(arrival, task_tw_lower[t_idx])
            if start_t + task_service_time[t_idx] > planning_horizon: continue
            
            # Score components
            efficiency = req_hp / tugboat_hp[k] if tugboat_hp[k] >= req_hp else 0.0
            slack = task_tw_upper[t_idx] - start_t
            
            if tugboat_hp[k] >= req_hp:
                # Base score: balance efficiency, urgency, and fuel safety
                score = (efficiency * 40.0) + (1.0 / (travel_t + 0.5) * 10.0) + (tugboat_fuel_left[k] / tugboat_fuel_cap[k] * 20.0)
                candidates.append({'tugs': [k], 'start': start_t, 'score': score, 'is_collab': False})

        # Simple collaboration check (pairs only for performance/stability)
        if max_tugs >= 2:
            viable_for_collab = []
            for k in range(num_tugboats):
                travel_t = time_matrix.get(f"{tugboat_end_locs[k]}_{task_id}", 0.0)
                if tugboat_end_times[k] + travel_t <= task_tw_upper[t_idx]:
                    viable_for_collab.append(k)
            
            for i in range(len(viable_for_collab)):
                for j in range(i + 1, len(viable_for_collab)):
                    k1, k2 = viable_for_collab[i], viable_for_collab[j]
                    if tugboat_hp[k1] + tugboat_hp[k2] < req_hp: continue
                    
                    arr1 = tugboat_end_times[k1] + time_matrix.get(f"{tugboat_end_locs[k1]}_{task_id}", 0.0)
                    arr2 = tugboat_end_times[k2] + time_matrix.get(f"{tugboat_end_locs[k2]}_{task_id}", 0.0)
                    start_t = max(arr1, arr2, task_tw_lower[t_idx])
                    if start_t > task_tw_upper[t_idx] or start_t + task_service_time[t_idx] > planning_horizon: continue
                    
                    # Collaboration penalty scales with HP pressure
                    collab_penalty = 30.0 * hp_pressure 
                    efficiency = req_hp / (tugboat_hp[k1] + tugboat_hp[k2])
                    score = (efficiency * 40.0) + (tugboat_fuel_left[k1]/tugboat_fuel_cap[k1] * 10.0) + \
                            (tugboat_fuel_left[k2]/tugboat_fuel_cap[k2] * 10.0) - collab_penalty
                    candidates.append({'tugs': [k1, k2], 'start': start_t, 'score': score, 'is_collab': True})
        
        return sorted(candidates, key=lambda x: x['score'], reverse=True)

    task_rankings = []
    for tid in unassigned_tasks:
        options = evaluate_task_options(tid)
        if not options: continue
        
        # Calculate regret: Difference between best and second best score
        # If only one option, regret is high (urgent)
        best_score = options[0]['score']
        regret = best_score - options[1]['score'] if len(options) > 1 else best_score * 0.5
        
        # Add a "tightness" factor to regret
        tw_width = task_tw_upper[tid-1] - task_tw_lower[tid-1]
        urgency_multiplier = 1.0 + (1.0 / (tw_width + 1.0))
        
        task_rankings.append({
            'task_id': tid,
            'best_option': options[0],
            'regret_score': regret * urgency_multiplier
        })

    if not task_rankings:
        return None, algorithm_data

    # Select task with highest regret (most critical to schedule now)
    task_rankings.sort(key=lambda x: x['regret_score'], reverse=True)
    selected = task_rankings[0]
    
    best_op = selected['best_option']
    t_id = selected['task_id']
    tugs = best_op['tugs']
    start_time = best_op['start']

    # Determine if we can append or must insert
    # (Though we calculated based on ends, Insert is safer for consistency)
    is_append = True
    for k in tugs:
        if current_solution.routes[k] and start_time < tugboat_end_times[k]:
            is_append = False
            break
            
    if is_append:
        operator = AppendTaskOperator(
            tugboat_ids=tugs if len(tugs) > 1 else tugs[0],
            task_id=t_id,
            start_time=start_time
        )
    else:
        # Fallback to insertion at the end (maintains route logic)
        positions = [len(current_solution.routes[k]) for k in tugs]
        operator = InsertTaskOperator(
            tugboat_ids=tugs if len(tugs) > 1 else tugs[0],
            task_id=t_id,
            positions=positions if len(positions) > 1 else positions[0],
            start_time=start_time
        )

    return operator, algorithm_data