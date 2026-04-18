from src.problems.mtrsp_md.components import *
import math

def robust_spatio_temporal_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved Spatio-Temporal Greedy Heuristic with rigorous feasibility tracking.
    Ensures total fuel, time, and base capacity constraints are met across the entire route.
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

    # 3. Precise State Tracking (Re-simulate routes to ensure cumulative feasibility)
    tug_states = []
    base_usage = {} # Tracks how many tugboats have departed from each base
    
    for k in range(num_tugboats):
        home_base = tug_bases[k] # e.g., -1, -2
        base_usage[home_base] = base_usage.get(home_base, 0)
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Service task
                # Use actual start time from solution for accuracy
                actual_start = task_start_times[tid]
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                c_time = actual_start + task_durations[t_idx]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_field': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (latest start time)
    candidates = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Departure Capacity
            if not tug['in_field']:
                # Indexing base_caps: base -1 is index 0, -2 is index 1...
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id']) - 1]:
                    continue
            
            # C12/C13: Time Propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Must start before window closes
            if arr_time > task_tw_upper[t_idx]: continue
            
            potential_start = max(arr_time, task_tw_lower[t_idx])
            finish_time = potential_start + task_durations[t_idx]
            
            # C4/C8: Return to Base Feasibility (Origin Return)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            return_travel_t = time_matrix[ret_key]
            if finish_time + return_travel_t > horizon: continue
            
            # C14: Cumulative Fuel Capacity Check
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                         (return_travel_t * tug_betas[k] * tug['hp'])
            
            # Note: We replace the previous 'return fuel' with the new one
            if tug['fuel'] + added_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'in_field': tug['in_field']
            })

        if not feasible_tugs: continue
        
        # Sort tugs: Prefer those already in the field to conserve base capacity, 
        # then by arrival time to minimize waiting.
        feasible_tugs.sort(key=lambda x: (0 if x['in_field'] else 1, x['arr']))
        
        selected_tugs = []
        req_hp = task_hp_req[t_idx]
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= req_hp and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # C1 & C2: Quantity and HP Requirements
        if current_hp < req_hp or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Scoring Logic (Multi-objective)
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Efficiency: minimize extra HP and travel time
        hp_waste = current_hp - req_hp
        idle_time = sum(sync_start - ft['arr'] for ft in selected_tugs)
        
        # Urgency: prioritize tasks that must start soon
        urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 0.1)
        
        # Score = Urgency - Penalties
        score = (urgency * 100) - (hp_waste * 0.01) - (idle_time * 2.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}