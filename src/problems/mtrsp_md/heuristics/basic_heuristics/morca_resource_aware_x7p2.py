from src.problems.mtrsp_md.components import *
import math

def morca_resource_aware_x7p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Objective Resource-Constraint Aware (MORCA) Heuristic.
    
    Synthesizes current resource slack with spatio-temporal urgency. 
    It introduces a 'Fuel-to-Work' efficiency metric and dynamic base balancing 
    to preserve high-utility tugboats for future complex tasks.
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

    # 3. Assess Tugboat Availability and Base Loads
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
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Candidates using MORCA Logic
    best_op = None
    max_utility = -float('inf')
    
    # Sort tasks by a combination of HP demand and urgency
    uncompleted.sort(key=lambda x: (task_tw_lower[x-1], task_hp_req[x-1]))

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if not started, check if base can dispatch more
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability Check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check (Must return to home base node n - b)
            ret_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            travel_fuel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            return_fuel = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            total_trip_fuel = travel_fuel + service_fuel + return_fuel
            if tug['fuel'] + total_trip_fuel > tug['fuel_cap']: continue
            
            # Check time horizon
            if early_start + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            # Efficiency metric: ratio of 'useful work' (service) to 'waste' (travel)
            efficiency = service_fuel / (travel_fuel + 0.1)
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'efficiency': efficiency, 'travel_time': time_matrix[travel_key],
                'fuel_pct': (tug['fuel'] + total_trip_fuel) / tug['fuel_cap']
            })

        if not feasible_tugs: continue

        # Coalition Building: Prioritize efficiency and HP-matching
        # Sort by efficiency (desc) and travel time (asc)
        feasible_tugs.sort(key=lambda x: (-x['efficiency'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_tug_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_tug_arr = max(max_tug_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Calculate Final Utility Score
        start_time = max(max_tug_arr, task_tw_lower[t_idx])
        
        # Factor 1: Task Scarcity (inverse of feasible tugs count)
        scarcity_score = 15.0 / (len(feasible_tugs) + 1.0)
        
        # Factor 2: Temporal Flexibility Loss
        # How much of the remaining window does this start time consume?
        window_tightness = (start_time - task_tw_lower[t_idx]) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
        temporal_cost = 5.0 * window_tightness
        
        # Factor 3: Efficiency & Fuel health
        avg_efficiency = sum(t['efficiency'] for t in selected_tugs) / len(selected_tugs)
        avg_fuel_usage = sum(t['fuel_pct'] for t in selected_tugs) / len(selected_tugs)
        resource_score = (3.0 * avg_efficiency) - (4.0 * avg_fuel_usage)
        
        # Factor 4: Base Balancing Penalty
        base_balance_penalty = 0.0
        for st in selected_tugs:
            if not routes[st['id']]: # Only penalize if starting a new route
                b_idx = abs(tug_bases[st['id']]) - 1
                base_balance_penalty += 2.0 * (base_usage[tug_bases[st['id']]] / base_caps[b_idx])

        total_utility = scarcity_score + resource_score - temporal_cost - base_balance_penalty
        
        if total_utility > max_utility:
            max_utility = total_utility
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=start_time
            )

    return best_op, {}