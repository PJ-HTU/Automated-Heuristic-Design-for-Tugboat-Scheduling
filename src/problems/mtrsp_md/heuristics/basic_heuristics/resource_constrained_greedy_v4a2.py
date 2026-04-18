from src.problems.mtrsp_md.components import *
import math

def resource_constrained_greedy_v4a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Resource-Constrained Greedy Heuristic (RCG).
    
    Fixes feasibility by implementing strict look-ahead checks for fuel and time,
    ensuring that every assigned tugboat can return to its specific home base
    within the planning horizon and fuel capacity.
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
    tug_bases = problem_state['tugboat_base_assignment'] # Base indices: -1, -2, ...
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

    # 3. Calculate Current Tugboat States (Rigorous Validation)
    tug_states = []
    # base_usage: mapping base index (e.g., -1) to count
    base_usage = {-(i+1): 0 for i in range(len(base_caps))}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Base origin node is home_base (negative)
        # Base destination node is num_tasks + abs(home_base)
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task entrance
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Service at task
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'home_base': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    best_op = None
    max_score = -float('inf')
    
    # 4. Evaluate Tasks
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Capacity Check
            if not tug['in_use']:
                base_idx = abs(tug['home_base']) - 1
                if base_usage[tug['home_base']] >= base_caps[base_idx]:
                    continue
            
            # C12/C13: Reachability and Time Window
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # Feasibility Check: Can start before time window closes?
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # C4/C11: Return to base check
            dest_node = num_tasks + abs(tug['home_base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            travel_to_task = time_matrix[travel_key]
            travel_to_base = time_matrix[return_key]
            service_duration = task_durations[t_idx]
            
            # Time check: Finish task + return to base within horizon
            if earliest_start + service_duration + travel_to_base > horizon: continue
            
            # C14: Total Fuel Capacity Check
            # (Current fuel) + (Travel to task) + (Service) + (Travel back to base)
            added_fuel = (travel_to_task * tug_betas[k] * tug['hp']) + \
                         (service_duration * tug_alphas[k] * tug['hp']) + \
                         (travel_to_base * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + added_fuel > tug_fuel_cap[k]: continue
            
            # If all checks pass, tugboat is feasible for this task
            feasible_tugs.append({
                'id': k, 
                'hp': tug['hp'], 
                'arrival': arr_time,
                'idle': earliest_start - tug['time'],
                'base': tug['home_base']
            })

        # C1/C2: Minimum Horsepower and Max Vessel Constraints
        if not feasible_tugs: continue
        
        # Sort by efficiency (minimal idle time and smaller HP to preserve large tugs)
        feasible_tugs.sort(key=lambda x: (x['idle'], x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            accumulated_hp += ft['hp']
            latest_arrival = max(latest_arrival, ft['arrival'])
            
            if accumulated_hp >= task_hp_req[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the coalition
        if accumulated_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        actual_start = max(latest_arrival, task_tw_lower[t_idx])
        if actual_start > task_tw_upper[t_idx]: continue

        # 5. Scoring Logic (Prioritize Urgency and Efficiency)
        # Weighting: Tasks ending soon and requiring fewer resources are better
        urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 1e-6)
        efficiency = 1.0 / (actual_start + 1e-6)
        hp_utilization = task_hp_req[t_idx] / (accumulated_hp + 1e-6)
        
        score = (urgency * 10.0) + (efficiency * 5.0) + (hp_utilization * 2.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}