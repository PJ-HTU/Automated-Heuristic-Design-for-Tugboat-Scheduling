from src.problems.mtrsp_md.components import *
import math

def robust_regret_temporal_v9m4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved Regret-Based Spatio-Temporal Heuristic with strict feasibility checks.
    Fixes fuel look-ahead, base capacity, and coalition synchronization issues.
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

    # 3. Calculate Current Tugboat States (Strictly)
    tug_states = []
    # base_usage tracks how many tugboats from each base have already started a route
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        b_idx = abs(home_base)
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                leg_time = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                curr_fuel += leg_time * tug_betas[k] * tug_hp[k]
                # Service task
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                # Update time to end of service
                curr_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel_used': curr_fuel, 'base': home_base, 'b_idx': b_idx
        })

    # 4. Evaluate Task Feasibility and Regret
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for ts in tug_states:
            k = ts['id']
            # C7/C8: Base Capacity Check (only if tugboat hasn't started yet)
            if not routes[k] and base_usage[ts['base']] >= base_caps[ts['b_idx']-1]:
                continue
            
            # C12: Travel Time to Task
            travel_key = f"{ts['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arrival_time = ts['time'] + time_matrix[travel_key]
            earliest_possible_start = max(arrival_time, task_tw_lower[t_idx])
            
            # C10: Time Window Check
            if earliest_possible_start > task_tw_upper[t_idx]: continue
            
            # C11 & C4: Return to Base Check (Look-ahead)
            # Must be able to return to home base after this task
            dest_node = num_tasks + ts['b_idx']
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            finish_time = earliest_possible_start + task_durations[t_idx]
            if finish_time + return_travel_time > horizon: continue
            
            # C14: Fuel Capacity Check (Look-ahead)
            # Fuel = current + travel_to + service + travel_back
            fuel_to = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_back = return_travel_time * tug_betas[k] * tug_hp[k]
            
            total_fuel_needed = ts['fuel_used'] + fuel_to + fuel_service + fuel_back
            if total_fuel_needed > tug_fuel_cap[k]: continue
            
            feasible_tugs_for_task.append({
                'id': k, 
                'arrival': arrival_time, 
                'hp': tug_hp[k],
                'incremental_cost': fuel_to + fuel_service
            })
            
        if not feasible_tugs_for_task: continue
        
        # Build potential coalitions (Greedy by arrival time to minimize idle)
        feasible_tugs_for_task.sort(key=lambda x: x['arrival'])
        
        coalitions = []
        for i in range(len(feasible_tugs_for_task)):
            current_group = []
            total_hp = 0.0
            for j in range(i, len(feasible_tugs_for_task)):
                current_group.append(feasible_tugs_for_task[j])
                total_hp += feasible_tugs_for_task[j]['hp']
                
                if total_hp >= task_hp_req[t_idx]:
                    if len(current_group) <= task_max_vessels[t_idx]:
                        # Valid Coalition Found
                        start_time = max(max(c['arrival'] for c in current_group), task_tw_lower[t_idx])
                        # Secondary check: does synchronized start still allow return?
                        # (Necessary because start_time might be later than individual arrival)
                        valid_sync = True
                        for member in current_group:
                            # Re-check C11 with synchronized start
                            if start_time + task_durations[t_idx] + return_travel_time > horizon:
                                valid_sync = False; break
                        
                        if valid_sync:
                            coalitions.append({
                                'tugs': [m['id'] for m in current_group],
                                'start': start_time,
                                'cost': sum(m['incremental_cost'] for m in current_group)
                            })
                    break # Reached HP req, stop adding to this specific group
        
        if not coalitions: continue
        
        # Sort coalitions for this task by cost
        coalitions.sort(key=lambda x: x['cost'])
        best_c = coalitions[0]
        
        # Regret: Cost difference to the next best coalition
        regret = (coalitions[1]['cost'] - best_c['cost']) if len(coalitions) > 1 else 200.0
        # Urgency: How close are we to the latest start time
        urgency = (horizon - (task_tw_upper[t_idx] - best_c['start'])) / horizon
        
        score = (regret * 0.5) + (urgency * 100.0) - (best_c['cost'] * 0.001)
        
        task_candidates.append({
            'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start']),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # Pick task with highest combined regret/urgency score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}