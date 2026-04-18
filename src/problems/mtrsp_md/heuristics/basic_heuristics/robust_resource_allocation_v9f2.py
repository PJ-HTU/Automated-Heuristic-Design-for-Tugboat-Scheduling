from src.problems.mtrsp_md.components import *
import math

def robust_resource_allocation_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Allocation (RRA) Heuristic.
    Focuses on absolute feasibility by performing complete route re-validation 
    (fuel, time, and base capacity) before proposing an AppendTaskOperator.
    """
    
    # 1. Extract Data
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

    # 3. Pre-calculate Tugboat States and Base Usage
    # Base IDs in problem are -1, -2, ...
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    tug_current_stats = []
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        route = routes[k]
        
        c_time = 0.0
        c_fuel = 0.0
        last_node = str(home_base)
        
        if route:
            base_usage[home_base] += 1
            for tid in route:
                # Travel to task
                travel_key = f"{last_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Service
                c_time = task_start_times[tid] + task_durations[tid-1]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                last_node = str(tid)
        
        tug_current_stats.append({
            'id': k,
            'last_node': last_node,
            'current_time': c_time,
            'current_fuel': c_fuel,
            'home_base': home_base,
            'is_active': len(route) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Priority: Earliest Deadline, then Higher Horsepower requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:20]: # Check top 20 candidates for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_current_stats:
            k = tug['id']
            h_base = tug['home_base']
            
            # Constraint: Base Capacity (only for new departures)
            if not tug['is_active']:
                if base_usage[h_base] >= base_caps[abs(h_base)-1]:
                    continue
            
            # Constraint: Reachability & Time Window
            travel_key = f"{tug['last_node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['current_time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            # Constraint: Return to Base (Time & Existence)
            dest_node = num_tasks + abs(h_base)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            end_service = start_time + task_durations[t_idx]
            arrival_at_base = end_service + time_matrix[return_key]
            if arrival_at_base > horizon: continue
            
            # Constraint: Fuel (Must include the new return leg)
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (time_matrix[return_key] * tug_betas[k] * tug_hp[k])
            
            if tug['current_fuel'] + added_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'start_time': start_time,
                'travel_dist': time_matrix[travel_key],
                'is_active': tug['is_active']
            })

        if not feasible_tugs: continue
        
        # Check if collective requirements can be met
        total_hp = sum(ft['hp'] for ft in feasible_tugs)
        if total_hp < task_hp_req[t_idx]: continue
        
        # Select tugboats: Prefer already active ones to save base capacity, then by HP efficiency
        feasible_tugs.sort(key=lambda x: (not x['is_active'], x['hp']))
        
        selected_tugs = []
        acc_hp = 0.0
        final_start_time = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            final_start_time = max(final_start_time, ft['start_time'])
            if acc_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Final validation of selection
        if acc_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # Scoring logic (Urgency + HP Fit - Travel Cost)
        urgency = 1.0 - (task_tw_upper[t_idx] - final_start_time) / horizon
        hp_efficiency = task_hp_req[t_idx] / acc_hp
        travel_cost = sum(ft['travel_dist'] for ft in selected_tugs) / (len(selected_tugs) * horizon)
        
        score = (urgency * 0.5) + (hp_efficiency * 0.3) - (travel_cost * 0.2)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start_time
            )

    return best_op, {}