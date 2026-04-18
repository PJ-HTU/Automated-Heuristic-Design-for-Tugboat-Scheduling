from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_feasible_v9m5(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Feasible Heuristic (RFH) - Version v9m5
    
    Fixes critical feasibility issues by:
    1. Strict state tracking: Re-calculates exact fuel and time for every tugboat.
    2. Mandatory Return Check: Ensures every assignment has a valid path back to the home base.
    3. Global Base Capacity: Correctly tracks base departures across the entire solution.
    4. Collaborative Synchronization: Ensures all tugboats in a coalition meet timing and fuel constraints.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted_tasks:
        return None, {}

    # 3. Calculate Accurate Tugboat States
    tug_states = []
    # Base index is abs(b_id) - 1. Track how many tugboats have already left their base.
    base_usage = {b_idx: 0 for b_idx in range(len(base_cap))}
    
    for k in range(num_tugboats):
        b_id = tug_base_map[k]
        b_idx = abs(b_id) - 1
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev_node = str(b_id)
            for t_id in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{t_id}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_beta[k] * tug_hp[k]
                
                # Service
                # Use actual start time from solution for precision
                s_time = task_start_times[t_id]
                curr_fuel += task_durations[t_id-1] * tug_alpha[k] * tug_hp[k]
                curr_time = s_time + task_durations[t_id-1]
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time, 
            'fuel_used': curr_fuel, 'b_id': b_id, 'b_idx': b_idx,
            'hp': tug_hp[k], 'is_at_base': not routes[k]
        })

    # 4. Scoring logic for task selection
    best_op = None
    best_global_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (earliest deadline first)
    uncompleted_tasks.sort(key=lambda t: (task_tw_upper[t-1], task_hp_req[t-1]))
    
    for t_id in uncompleted_tasks[:15]: # Search window for efficiency
        t_idx = t_id - 1
        req_hp = task_hp_req[t_idx]
        max_allowed_tugs = task_max_tugs[t_idx]
        
        feasible_candidates = []
        for state in tug_states:
            k = state['k']
            # C7: Base Departure Capacity
            if state['is_at_base'] and base_usage[state['b_idx']] >= base_cap[state['b_idx']]:
                continue
            
            # C12/C13: Time Propagation
            tk = f"{state['node']}_{t_id}"
            if tk not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[tk]
            # Must be able to start before upper window
            if arr_time > task_tw_upper[t_idx]: continue
            
            # C4 & C14: Return to Base & Fuel Capacity
            # Every task addition must leave enough fuel and time to return to origin base
            dest_node = str(num_tasks + abs(state['b_id']))
            rk = f"{t_id}_{dest_node}"
            if rk not in time_matrix: continue
            
            ret_travel_time = time_matrix[rk]
            service_dur = task_durations[t_idx]
            
            # Potential start time (earliest possible)
            p_start = max(arr_time, task_tw_lower[t_idx])
            
            # C11: Planning Horizon
            if p_start + service_dur + ret_travel_time > planning_horizon: continue
            
            # C14: Fuel check (Travel to task + Service + Return to base)
            fuel_to_task = time_matrix[tk] * tug_beta[k] * state['hp']
            fuel_service = service_dur * tug_alpha[k] * state['hp']
            fuel_return = ret_travel_time * tug_beta[k] * state['hp']
            
            if state['fuel_used'] + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k]:
                continue
                
            feasible_candidates.append({
                'k': k, 'hp': state['hp'], 'arr': arr_time, 
                'cost': fuel_to_task + fuel_service, 'ret_cost': fuel_return
            })
            
        if not feasible_candidates: continue
        
        # Try to form a coalition
        # Sort by HP efficiency and arrival time
        feasible_candidates.sort(key=lambda x: (x['arr'], x['cost']))
        
        best_task_coalition = None
        min_task_cost = float('inf')
        
        # Greedy coalition building for the task
        for r in range(1, min(len(feasible_candidates), max_allowed_tugs) + 1):
            for combo in combinations(feasible_candidates[:8], r): # Limit combo search
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < req_hp: continue
                
                # The task start time is the max arrival time of all tugboats in coalition
                final_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                
                # Re-verify feasibility for all members with the synchronized start time
                valid_coalition = True
                total_coalition_cost = 0
                for c in combo:
                    if final_start > task_tw_upper[t_idx]:
                        valid_coalition = False; break
                    # Re-check planning horizon with synchronized start
                    if final_start + service_dur + (c['ret_cost']/(tug_beta[c['k']]*tug_hp[c['k']])) > planning_horizon:
                        valid_coalition = False; break
                    total_coalition_cost += c['cost']
                
                if valid_coalition and total_coalition_cost < min_task_cost:
                    min_task_cost = total_coalition_cost
                    best_task_coalition = {'tugs': [c['k'] for c in combo], 'start': final_start}
                    break # Found a valid one for this size r
            if best_task_coalition: break

        if best_task_coalition:
            # Objective: Maximize completion (Penalty Weight) then minimize fuel
            # We use a score where higher is better for selecting the operator
            # Priority: Smallest upper window (urgency) and lower cost
            urgency_score = (planning_horizon - task_tw_upper[t_idx]) / planning_horizon
            cost_efficiency = 1.0 / (1.0 + min_task_cost)
            
            score = (urgency_score * 100.0) + cost_efficiency
            
            if score > best_global_score:
                best_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_task_coalition['tugs'],
                    task_id=t_id,
                    start_time=best_task_coalition['start']
                )

    return best_op, {}