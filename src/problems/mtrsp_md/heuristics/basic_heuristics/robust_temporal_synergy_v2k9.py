from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_temporal_synergy_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Temporal Synergy (RTS) Heuristic.
    
    Fixes feasibility by:
    1. Cumulative fuel tracking (entire route + task + return).
    2. Correct base capacity logic (only new routes consume capacity).
    3. Strict return-to-base timing validation.
    4. Precise start-time synchronization for collaborative tasks.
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

    # 3. Calculate True Current State of Tugs
    tug_states = []
    # Base usage: how many tugboats from each base have already started a route?
    base_usage = {} 
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if b_id not in base_usage: base_usage[b_id] = 0
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                # Time update (use actual scheduled start time)
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id})

    # 4. Evaluate Task Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted by urgency (earliest deadline first)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))

    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        potential_tugs = []
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Constraint: Base Capacity (C7)
            # Only count if the tugboat hasn't started yet
            if not routes[k]:
                if base_usage.get(b_id, 0) >= base_caps[abs(b_id)-1]:
                    continue
            
            # Travel Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start for THIS tug
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # Return to Base Feasibility (C4, C9, C11)
            # Destination node mapping: n - b
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            travel_to_fuel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            return_fuel = time_matrix[return_key] * tug_betas[k] * tug_hp[k]
            
            total_fuel_after = tug['fuel'] + travel_to_fuel + service_fuel + return_fuel
            
            # Constraint: Fuel Capacity (C14)
            if total_fuel_after > tug_fuel_cap[k]: continue
            
            # Constraint: Planning Horizon (C11)
            if earliest_start + task_durations[t_idx] + time_matrix[return_key] > horizon: continue
            
            potential_tugs.append({
                'id': k, 
                'earliest_start': earliest_start, 
                'hp': tug_hp[k],
                'cost': travel_to_fuel + service_fuel,
                'efficiency': tug_hp[k] / (tug_betas[k] + 0.01)
            })
            
        if not potential_tugs: continue
        
        # coalition search
        potential_tugs.sort(key=lambda x: (x['earliest_start'], -x['efficiency']))
        
        # Try to find a valid coalition
        # We limit search to top 8 candidates for efficiency
        search_space = potential_tugs[:8]
        best_coalition = None
        best_c_score = -float('inf')
        
        for r in range(1, min(len(search_space), task_max_vessels[t_idx]) + 1):
            for combo in combinations(search_space, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                # All tugs must start at the same time (synchronized)
                # The start time is the max of all arrival times and the window opening
                actual_start = max(max(c['earliest_start'] for c in combo), task_tw_lower[t_idx])
                
                if actual_start > task_tw_upper[t_idx]: continue
                
                # Check if this start time violates horizon for any member (due to return trip)
                feasible_for_all = True
                for c in combo:
                    dest_node = num_tasks + abs(tug_bases[c['id']])
                    if actual_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                        feasible_for_all = False
                        break
                if not feasible_for_all: continue

                # Scoring
                hp_waste = total_hp - hp_needed
                avg_cost = sum(c['cost'] for c in combo) / r
                # Prefer less waste and lower fuel
                c_score = -(hp_waste * 2.0) - (avg_cost * 0.01) - (actual_start * 5.0)
                
                if c_score > best_c_score:
                    best_c_score = c_score
                    best_coalition = ([c['id'] for c in combo], actual_start)

        if best_coalition:
            # Task priority score: favor urgency and harder tasks
            task_priority = (horizon - task_tw_upper[t_idx]) + (hp_needed * 0.1)
            total_score = task_priority + best_c_score
            
            if total_score > max_score:
                max_score = total_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition[0],
                    task_id=tid,
                    start_time=best_coalition[1]
                )

    return best_op, {}