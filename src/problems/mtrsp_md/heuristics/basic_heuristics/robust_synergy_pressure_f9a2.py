from src.problems.mtrsp_md.components import *
import math

def robust_synergy_pressure_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Synergy and Resource Pressure (RSRP) Heuristic.
    
    Fixes feasibility issues by strictly enforcing return-to-base fuel/time constraints 
    and accurately tracking tugboat state across the planning horizon.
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
    
    eps = 1e-7 # Small epsilon for float comparisons

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Current State of each Tugboat accurately
    tug_states = []
    # base_usage: maps base index (negative) to count of tugboats currently used
    base_usage = {-(i+1): 0 for i in range(len(base_caps))}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Perform task
                t_start = task_start_times[tid]
                c_time = t_start + task_durations[tid-1]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'home_base': home_base, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Capacity Check (only if tugboat hasn't started yet)
            if not routes[k]:
                if base_usage[tug['home_base']] >= base_caps[abs(tug['home_base'])-1]:
                    continue
            
            # Spatial connectivity
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: 
                continue
            
            # C12/C13: Time propagation
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Time Window Check
            if early_start > task_tw_upper[t_idx] + eps:
                continue
            
            # C4/C9: Return trip check (Critical for Origin Return)
            dest_node = num_tasks + abs(tug['home_base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix:
                continue
                
            # C14: Fuel Consumption Check (Must include return trip)
            travel_fuel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            return_fuel = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            total_after_task = tug['fuel'] + travel_fuel + service_fuel + return_fuel
            if total_after_task > tug['fuel_cap'] + eps:
                continue
            
            # C11: Planning Horizon Check (Must include service and return trip)
            if early_start + task_durations[t_idx] + time_matrix[ret_key] > horizon + eps:
                continue

            feasible_tugs_for_task.append({
                'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                'fuel_inc': travel_fuel + service_fuel,
                'home_base': tug['home_base']
            })

        # C2: Horsepower Requirement Check
        total_avail_hp = sum(ft['hp'] for ft in feasible_tugs_for_task)
        if total_avail_hp < task_hp_req[t_idx] - eps:
            continue

        # Selection Strategy: Efficient Coalitions
        # Sort by arrival time (priority) then fuel efficiency (secondary)
        feasible_tugs_for_task.sort(key=lambda x: (x['arr'], x['fuel_inc'] / (x['hp'] + 0.1)))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs_for_task:
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] - eps:
                break
        
        # Re-check HP after greedy selection (might fail due to vessel count limit)
        if current_hp < task_hp_req[t_idx] - eps:
            continue
            
        actual_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Logic
        # 1. Resource Pressure: How difficult is this task to satisfy?
        rpi = task_hp_req[t_idx] / (total_avail_hp + 1e-6)
        # 2. Urgency: Time remaining in window
        urgency = 1.0 - (task_tw_upper[t_idx] - actual_start) / horizon
        # 3. Efficiency: HP provided per fuel unit
        total_fuel_inc = sum(st['fuel_inc'] for st in selected_tugs)
        efficiency = current_hp / (total_fuel_inc + 1.0)
        
        score = (rpi * 20.0) + (urgency * 10.0) + (efficiency * 5.0)
        
        task_candidates.append({
            'op': AppendTaskOperator([st['id'] for st in selected_tugs], tid, actual_start),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # Select candidate with highest heuristic score
    best_candidate = max(task_candidates, key=lambda x: x['score'])
    return best_candidate['op'], {}