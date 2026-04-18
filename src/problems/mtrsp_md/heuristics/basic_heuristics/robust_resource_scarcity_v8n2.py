from src.problems.mtrsp_md.components import *
import math

def robust_resource_scarcity_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Scarcity & Regret-Based Heuristic.
    Focuses on hard feasibility constraints (Fuel, Time, Base Capacity) 
    while prioritizing tasks with limited service options.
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

    EPS = 1e-6

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Precise Tugboat State Calculation
    # We need current time, current fuel, and current node for each tugboat
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel = 0.0
        c_time = 0.0
        c_node = home_base
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = home_base
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Serve task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = tid
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Reachability Analysis (for Scarcity Scoring)
    task_reachability = {}
    for tid in uncompleted:
        t_idx = tid - 1
        count = 0
        for tug in tug_states:
            reach_key = f"{tug['node']}_{tid}"
            if reach_key in time_matrix:
                arr = tug['time'] + time_matrix[reach_key]
                if arr <= task_tw_upper[t_idx] + EPS:
                    count += 1
        task_reachability[tid] = count

    # 5. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort by scarcity and urgency
    uncompleted.sort(key=lambda x: (task_reachability[x], task_tw_upper[x-1]))
    
    for tid in uncompleted[:20]: # Search window for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if not tug['in_use']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Time & Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix:
                continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start for this specific tug
            tug_start_min = max(arr_time, task_tw_lower[t_idx])
            
            if tug_start_min > task_tw_upper[t_idx] + EPS:
                continue
            
            # C4/C11: Return to Home Base Path & Horizon Check
            dest_node = num_tasks + abs(tug['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            travel_to_base_time = time_matrix[return_key]
            finish_time = tug_start_min + task_durations[t_idx]
            if finish_time + travel_to_base_time > horizon + EPS:
                continue
                
            # C14: Fuel Capacity (Total trip: current + travel to task + service + return to base)
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            fuel_to_base = travel_to_base_time * tug_betas[k] * tug['hp']
            
            total_projected_fuel = tug['fuel'] + fuel_to_task + fuel_service + fuel_to_base
            if total_projected_fuel > tug_fuel_cap[k] + EPS:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'efficiency': tug['hp'] / (task_hp_req[t_idx] + 1)
            })

        if not feasible_tugs:
            continue

        # Coalition Building: Sort by arrival time then efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], x['efficiency']))
        
        selected_tugs = []
        total_hp = 0.0
        required_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            total_hp += ft['hp']
            if total_hp >= required_hp - EPS or len(selected_tugs) >= max_vessels:
                break
        
        # Final Feasibility Check for the Coalition
        if total_hp < required_hp - EPS:
            continue
            
        # Synchronized start time for all tugs in coalition
        sync_start = max([t['arr'] for t in selected_tugs] + [task_tw_lower[t_idx]])
        
        # Double check sync_start against upper window
        if sync_start > task_tw_upper[t_idx] + EPS:
            continue

        # Scoring Logic (Scarcity + Urgency - Cost)
        scarcity = 50.0 / (task_reachability[tid] + 1)
        urgency = 20.0 * (1.0 - (task_tw_upper[t_idx] / horizon))
        cost = sum(t['travel_time'] for t in selected_tugs)
        
        score = scarcity + urgency - cost
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}