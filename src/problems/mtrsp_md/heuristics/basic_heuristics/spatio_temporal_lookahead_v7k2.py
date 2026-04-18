from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_lookahead_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Greedy Lookahead (STGL) Heuristic.
    
    Focuses on geographic clustering and opportunity costs to complement 
    urgency-based heuristics. It prioritizes tasks that act as gateways 
    to other pending tasks while minimizing the 'deadhead' travel back to bases.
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

    # 3. Calculate Global Geographic Density for Uncompleted Tasks
    # A task is more 'valuable' if it is near other uncompleted tasks.
    task_density = {}
    for t1 in uncompleted:
        neighbors = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            dist = time_matrix.get(f"{t1}_{t2}", horizon)
            if dist < horizon * 0.15: # Within 15% of horizon
                neighbors += 1
        task_density[t1] = neighbors

    # 4. Determine Tugboat States and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_field': len(routes[k]) > 0
        })

    # 5. Evaluate Proposals
    best_op = None
    max_score = -float('inf')
    
    # Filter candidates: prioritize urgency but allow density to influence the pool
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_density[x]))[:25]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_field'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path and Fuel
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            fuel_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                        (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                        (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_trip > tug_fuel_cap[k]: continue
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            # Opportunity Cost: How far is this task's exit from the tug's home base?
            return_dist = time_matrix[ret_key]
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'return_dist': return_dist,
                'in_field': tug['in_field']
            })

        if not feasible_tugs: continue
        
        # Sort tugs by a mix of immediate travel and "in-field" priority
        # We prefer tugs already out to save base capacity
        feasible_tugs.sort(key=lambda x: (0 if x['in_field'] else 1, x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Temporal Urgency (0-10)
        urgency = 10.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 2. Spatial Density (Bonus for tasks in clusters)
        density_bonus = task_density[tid] * 1.5
        
        # 3. Travel Efficiency (Penalty for long transit)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        travel_penalty = 5.0 * (avg_travel / (horizon * 0.2 + 1e-6))
        
        # 4. Home-Base Proximity (Penalty for ending far from home)
        avg_return = sum(t['return_dist'] for t in selected_tugs) / len(selected_tugs)
        return_penalty = 3.0 * (avg_return / (horizon * 0.5 + 1e-6))

        # 5. Resource Efficiency (Bonus for using precisely enough HP)
        hp_efficiency = 2.0 * (task_hp_req[t_idx] / current_hp)

        total_score = urgency + density_bonus + hp_efficiency - travel_penalty - return_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}