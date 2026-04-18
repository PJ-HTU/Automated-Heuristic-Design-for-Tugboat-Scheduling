from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_synergy_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Robust Synergy Insertion (RSI) - Version k8f2
    
    Fixes feasibility by:
    1. Comprehensive fuel/time simulation for every coalition member.
    2. Strict base capacity tracking accounting for existing routes.
    3. Safety buffers for floating point comparisons.
    4. Synchronized start time validation across all assigned tugboats.
    """
    
    # 1. Data Extraction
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

    # 2. Identify Candidates
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Precise Base Usage Tracking
    # Map base ID (e.g., -1) to index (0)
    base_usage = {}
    for b_id in range(1, problem_state['num_bases'] + 1):
        base_usage[-b_id] = 0
        
    for k in range(num_tugboats):
        if len(routes[k]) > 0:
            base_usage[tug_bases[k]] += 1

    # 4. Evaluate Tasks
    best_operator = None
    best_global_score = -float('inf')
    
    # Sort tasks by urgency (latest start time)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))
    
    # Safety epsilon for float comparisons
    EPS = 1e-6

    for tid in uncompleted[:15]: # Evaluation window
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            hp = tug_hp[k]
            
            # Base Capacity check: if tug is not yet used, check if base can send more
            if len(routes[k]) == 0:
                b_idx = abs(b_id) - 1
                if base_usage[b_id] >= base_caps[b_idx]:
                    continue
            
            # Calculate state of tugboat k after its current route
            curr_time = 0.0
            prev_node = str(b_id)
            accumulated_fuel = 0.0
            
            valid_route = True
            for r_tid in routes[k]:
                r_idx = r_tid - 1
                travel_key = f"{prev_node}_{r_tid}"
                if travel_key not in time_matrix:
                    valid_route = False; break
                
                # Transit to task
                accumulated_fuel += time_matrix[travel_key] * tug_betas[k] * hp
                # Service at task
                accumulated_fuel += task_durations[r_idx] * tug_alphas[k] * hp
                # Update time
                curr_time = task_start_times[r_tid] + task_durations[r_idx]
                prev_node = str(r_tid)
            
            if not valid_route: continue
            
            # Check feasibility of adding 'tid' to this tug
            to_task_key = f"{prev_node}_{tid}"
            if to_task_key not in time_matrix: continue
            
            arrival_at_task = max(curr_time + time_matrix[to_task_key], task_tw_lower[t_idx])
            
            # Temporary fuel check (transit to task + service)
            fuel_to_task = time_matrix[to_task_key] * tug_betas[k] * hp
            fuel_service = task_durations[t_idx] * tug_alphas[k] * hp
            
            # Return path check (Must return to home base)
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            fuel_return = time_matrix[return_key] * tug_betas[k] * hp
            
            # Total potential fuel if this was the last task
            total_fuel = accumulated_fuel + fuel_to_task + fuel_service + fuel_return
            
            # Time check for return
            return_time = arrival_at_task + task_durations[t_idx] + time_matrix[return_key]
            
            if total_fuel <= tug_fuel_cap[k] + EPS and return_time <= horizon + EPS and arrival_at_task <= task_tw_upper[t_idx] + EPS:
                feasible_tugs.append({
                    'id': k, 
                    'hp': hp, 
                    'earliest_start': arrival_at_task,
                    'acc_fuel_before': accumulated_fuel,
                    'fuel_to_task': fuel_to_task,
                    'fuel_service': fuel_service,
                    'fuel_return': fuel_return,
                    'return_key': return_key
                })

        if not feasible_tugs: continue

        # 5. Synergy Coalition Search
        # Sort by efficiency (HP provided per fuel unit)
        feasible_tugs.sort(key=lambda x: (x['fuel_to_task'] + x['fuel_service']) / x['hp'])
        
        best_coalition = None
        current_task_best_score = -float('inf')
        
        # Try combinations of tugboats to satisfy HP requirement
        max_v = task_max_vessels[t_idx]
        for r in range(1, min(len(feasible_tugs), max_v) + 1):
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 10)], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                # The start time must be the maximum of all earliest starts in the coalition
                sync_start = max(c['earliest_start'] for c in combo)
                
                if sync_start > task_tw_upper[t_idx] + EPS: continue
                
                # Double-check fuel and horizon for EVERY tug with the synchronized start time
                coalition_valid = True
                total_coalition_fuel = 0
                for c in combo:
                    # Re-calculate return time with sync_start
                    c_return_time = sync_start + task_durations[t_idx] + time_matrix[c['return_key']]
                    if c_return_time > horizon + EPS:
                        coalition_valid = False; break
                    
                    # Fuel is independent of sync_start (waiting doesn't consume fuel in this model)
                    # but we track it for scoring
                    total_coalition_fuel += (c['fuel_to_task'] + c['fuel_service'])

                if not coalition_valid: continue
                
                # Score: Efficiency + Temporal Tightness
                wait_penalty = sum(sync_start - c['earliest_start'] for c in combo)
                score = -(total_coalition_fuel * 0.05 + wait_penalty * 2.0)
                
                if score > current_task_best_score:
                    current_task_best_score = score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}

        if best_coalition:
            # 6. Global Priority Scoring
            # Prioritize tasks with fewer feasible options (bottleneck) and higher urgency
            options_count = len(feasible_tugs)
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            
            global_score = (20.0 / (options_count + 1)) + (10.0 * urgency) + (0.1 * current_task_best_score)
            
            if global_score > best_global_score:
                best_global_score = global_score
                best_operator = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_operator, {}