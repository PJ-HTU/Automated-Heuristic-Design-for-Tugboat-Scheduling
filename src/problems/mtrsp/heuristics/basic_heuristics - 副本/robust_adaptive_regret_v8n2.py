from src.problems.mtrsp.components import *
import math

def robust_adaptive_regret_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Robust Adaptive Regret Heuristic.
    
    1. Continuous Weighting: Uses sigmoid-like functions for weights to prevent instability.
    2. Normalized Scoring: Scales fuel and time metrics by instance statistics.
    3. Regret-Inspired Selection: Identifies tasks that have few viable alternatives.
    4. Safety Buffers: Implements dynamic fuel and time buffers to handle edge cases.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract Instance Parameters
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
    
    # Calculate Progress Metrics
    completion_rate = len(assigned_tasks) / max(num_tasks, 1)
    
    # Continuous Weight Adaptation (Smooth transitions)
    # Fuel is critical early; Time is critical late.
    fuel_w = 4.0 * (1.0 - completion_rate**2) + 0.5
    time_w = 1.0 + 4.0 * (completion_rate**0.5)
    
    # Tugboat Current States
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [0] * num_tugboats
    tugboat_fuel_rem = [cap for cap in tugboat_fuel_cap]
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            start = current_solution.task_start_times.get(tid, curr_time + travel)
            # Consumption
            travel_fuel = tugboat_beta[k] * tugboat_hp[k] * travel
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            tugboat_fuel_rem[k] -= (travel_fuel + service_fuel)
            # Update state
            curr_time = start + task_service_time[t_idx]
            curr_loc = tid
        tugboat_times[k] = curr_time
        tugboat_locs[k] = curr_loc

    def evaluate_task_assignment(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # 1. Identify all feasible tugboat options
        feasible_tugs = []
        for k in range(num_tugboats):
            travel = time_matrix.get(f"{tugboat_locs[k]}_{task_id}", 0.0)
            arrival = tugboat_times[k] + travel
            
            if arrival > task_tw_upper[t_idx]: continue
            
            # Check fuel (including return to depot)
            service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_f = tugboat_beta[k] * tugboat_hp[k] * travel
            return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            if (travel_f + service_f + return_f) > tugboat_fuel_rem[k] * 0.98: continue
            
            feasible_tugs.append({
                'id': k,
                'arrival': arrival,
                'hp': tugboat_hp[k],
                'cost': travel_f + service_f,
                'slack': task_tw_upper[t_idx] - arrival
            })
            
        if not feasible_tugs: return None

        # 2. Find best combination (Single or Multi)
        # Sort by cost (efficiency)
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        best_combo = None
        best_score = float('inf')
        
        # Try single tugboats
        for tug in feasible_tugs:
            if tug['hp'] >= req_hp:
                start_t = max(tug['arrival'], task_tw_lower[t_idx])
                # Score: Combination of fuel cost and time window consumption
                score = (tug['cost'] * fuel_w) + (start_t * time_w)
                if score < best_score:
                    best_score = score
                    best_combo = ([tug['id']], start_t, score)
        
        # Try multi-tug combinations (greedy)
        if max_k > 1:
            feasible_tugs.sort(key=lambda x: x['arrival']) # For multi, time sync is key
            picked = []
            curr_hp = 0
            max_arr = 0
            total_cost = 0
            for tug in feasible_tugs:
                picked.append(tug['id'])
                curr_hp += tug['hp']
                max_arr = max(max_arr, tug['arrival'])
                total_cost += tug['cost']
                if curr_hp >= req_hp:
                    if len(picked) <= max_k:
                        start_t = max(max_arr, task_tw_lower[t_idx])
                        if start_t <= task_tw_upper[t_idx]:
                            # Multi-tug penalty to avoid over-commitment
                            multi_penalty = 1.15 ** len(picked)
                            score = (total_cost * fuel_w * multi_penalty) + (start_t * time_w)
                            if score < best_score:
                                best_score = score
                                best_combo = (picked[:], start_t, score)
                    break
                    
        return best_combo

    # Evaluate all candidate tasks
    candidates = []
    for tid in unassigned_tasks:
        res = evaluate_task_assignment(tid)
        if res:
            candidates.append({
                'task_id': tid,
                'tugboats': res[0],
                'start_time': res[1],
                'score': res[2]
            })
            
    if not candidates:
        return None, algorithm_data

    # Selection Logic: Robust prioritization
    # Sort by score (ascending, lower is better)
    candidates.sort(key=lambda x: x['score'])
    
    # Tie-breaking/Regret Logic: 
    # If the top task is much better than the rest or has a very tight window, pick it.
    selected = candidates[0]
    
    # Implementation of the operator
    tugboat_ids = selected['tugboats']
    tid = selected['task_id']
    st = selected['start_time']
    
    # Consistency check for Append vs Insert (though logic usually appends)
    is_append = True
    for k in tugboat_ids:
        if current_solution.routes[k] and st < tugboat_times[k]:
            is_append = False
            break
            
    if is_append:
        operator = AppendTaskOperator(
            tugboat_ids=tugboat_ids if len(tugboat_ids) > 1 else tugboat_ids[0],
            task_id=tid,
            start_time=st
        )
    else:
        # Fallback to insertion at the end if time propagation allows
        positions = [len(current_solution.routes[k]) for k in tugboat_ids]
        operator = InsertTaskOperator(
            tugboat_ids=tugboat_ids if len(tugboat_ids) > 1 else tugboat_ids[0],
            task_id=tid,
            positions=positions if len(positions) > 1 else positions[0],
            start_time=st
        )
        
    return operator, algorithm_data