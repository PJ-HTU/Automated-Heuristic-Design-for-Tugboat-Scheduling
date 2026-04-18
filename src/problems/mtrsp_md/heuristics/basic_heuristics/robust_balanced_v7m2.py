from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_balanced_v7m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Balanced Heuristic (RBH) - Version v7m2
    
    Fixes:
    - Correct cumulative fuel tracking (Total = Previous + Trip + Service + Return).
    - Accurate Base Capacity tracking (counts active tugboats per base).
    - Strict Time-Window and Planning Horizon enforcement including return trip.
    - Safe node indexing for multi-base return nodes (n - b).
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity'] # indices 0 to p-1 map to bases -1 to -p
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Current Tugboat States (Crucial for Feasibility)
    tug_states = []
    base_usage = {} # Correctly count how many tugs are dispatched from each base
    
    for k in range(num_tugboats):
        b_id = tugboat_base_assignment[k] # e.g., -1, -2
        b_idx = abs(b_id) - 1
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] = base_usage.get(b_id, 0) + 1
            prev = str(b_id)
            for t_id in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Service task
                s_start = task_start_times[t_id]
                dur = task_service_time[t_id - 1]
                c_fuel += dur * tugboat_alpha[k] * tugboat_horsepower[k]
                
                c_time = s_start + dur
                prev = str(t_id)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 
            'fuel_consumed': c_fuel, 'b_id': b_id, 'b_idx': b_idx,
            'hp': tugboat_horsepower[k], 'is_active': (len(routes[k]) > 0)
        })

    # 4. Sort tasks by urgency (EDD rule)
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_time_window_lower[t-1]))
    
    best_op = None
    best_score = -float('inf')
    
    # Heuristic weights
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    w_urgency = 5.0
    w_cost = 1.0 + tw_tightness

    # Search through a limited pool of tasks to maintain efficiency
    search_limit = min(len(uncompleted_tasks_ids), 20)
    for t_id in uncompleted_tasks_ids[:search_limit]:
        t_idx = t_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            k = tug['k']
            # C7: Base Capacity Check (only if tug is not already active)
            if not tug['is_active']:
                if base_usage.get(tug['b_id'], 0) >= base_capacity[tug['b_idx']]:
                    continue
            
            # Time Propagation
            tk = f"{tug['node']}_{t_id}"
            if tk not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk]
            earliest_start = max(arr_time, task_time_window_lower[t_idx])
            
            # C10: Latest Start Time Check
            if earliest_start > task_time_window_upper[t_idx]: continue
            
            # C11 & C4: Return to Base Check (Must be able to return after this task)
            dur = task_service_time[t_idx]
            dest_node = num_tasks + abs(tug['b_id']) # n - b where b is negative
            rk = f"{t_id}_{dest_node}"
            if rk not in time_matrix: continue
            
            ret_time = time_matrix[rk]
            if earliest_start + dur + ret_time > planning_horizon: continue
            
            # C14: Fuel Capacity Check (Total cumulative fuel)
            fuel_to_task = time_matrix[tk] * tugboat_beta[k] * tug['hp']
            fuel_service = dur * tugboat_alpha[k] * tug['hp']
            fuel_return = ret_time * tugboat_beta[k] * tug['hp']
            
            total_projected_fuel = tug['fuel_consumed'] + fuel_to_task + fuel_service + fuel_return
            if total_projected_fuel > tugboat_fuel_capacity[k]: continue
            
            feasible_tugs.append({
                'k': k, 'hp': tug['hp'], 'arrival': arr_time,
                'marginal_fuel': fuel_to_task + fuel_service,
                'return_time': ret_time
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by arrival time and fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['marginal_fuel']))
        
        # Try to form a coalition (subset search)
        # We only consider the best few tugs to keep it fast
        candidates = feasible_tugs[:min(len(feasible_tugs), 10)]
        for r in range(1, min(len(candidates), max_tugs) + 1):
            for combo in combinations(candidates, r):
                if sum(c['hp'] for c in combo) < req_hp: continue
                
                # Shared start time for collaborative task
                actual_start = max(max(c['arrival'] for c in combo), task_time_window_lower[t_idx])
                
                # Re-verify planning horizon for all in combo with the synchronized start
                if any(actual_start + task_service_time[t_idx] + c['return_time'] > planning_horizon for c in combo):
                    continue
                
                # Calculate Score (Higher is better)
                # Prioritize: High Urgency (low upper bound), Low Fuel Cost
                total_fuel = sum(c['marginal_fuel'] for c in combo)
                urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
                
                score = (w_urgency * urgency) - (w_cost * (total_fuel / 1000.0))
                
                if score > best_score:
                    best_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[c['k'] for c in combo],
                        task_id=t_id,
                        start_time=actual_start
                    )
        
        # If we found a valid operator for the most urgent task, return it immediately to ensure progress
        if best_op:
            return best_op, {}

    return best_op, {}