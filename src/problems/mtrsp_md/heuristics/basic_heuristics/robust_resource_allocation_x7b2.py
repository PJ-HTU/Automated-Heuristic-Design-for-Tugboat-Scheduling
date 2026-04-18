from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_resource_allocation_x7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Heuristic (RRAH) - Version x7b2
    
    Fixes:
    1. Accurate Fuel Tracking: Calculates total route fuel (Base -> Tasks -> New Task -> Base).
    2. Base Capacity Logic: Only counts new departures towards base capacity.
    3. Time Window Safety: Includes small epsilon buffers for temporal feasibility.
    4. Collaborative Validation: Ensures all tugs in a coalition meet individual constraints.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_t_lower = problem_state['task_time_window_lower']
    task_t_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_max = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted_tasks:
        return None, {}

    # 3. Pre-calculate Base Usage (Only for tugboats starting their first task)
    base_indices = {b_id: i for i, b_id in enumerate(sorted(list(set(tug_base_map))))}
    active_base_usage = [0] * len(base_cap)
    for k in range(num_tugboats):
        if routes[k]:
            b_id = tug_base_map[k]
            active_base_usage[abs(b_id) - 1] += 1

    # 4. Calculate Current Tugboat States (Cumulative)
    # Important: We must know the fuel spent *without* the return trip to evaluate 
    # the cost of adding a new task properly.
    tug_current_stats = []
    for k in range(num_tugboats):
        b_id = tug_base_map[k]
        c_time = 0.0
        c_fuel_no_return = 0.0
        prev_node = str(b_id)
        
        for t_id in routes[k]:
            t_idx = t_id - 1
            # Travel to task
            travel_time = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
            c_fuel_no_return += travel_time * tug_beta[k] * tug_hp[k]
            # Service
            c_fuel_no_return += task_dur[t_idx] * tug_alpha[k] * tug_hp[k]
            c_time = task_start_times[t_id] + task_dur[t_idx]
            prev_node = str(t_id)
            
        tug_current_stats.append({
            'k': k,
            'last_node': prev_node,
            'available_time': c_time,
            'fuel_spent_so_far': c_fuel_no_return,
            'is_at_base': (not routes[k])
        })

    # 5. Strategic Search
    # Sort tasks by deadline (Urgency)
    uncompleted_tasks.sort(key=lambda t: (task_t_upper[t-1], task_t_lower[t-1]))
    
    best_op = None
    max_score = -float('inf')
    
    # Limit search for efficiency
    for task_id in uncompleted_tasks[:20]:
        t_idx = task_id - 1
        
        potential_tugs = []
        for k in range(num_tugboats):
            stat = tug_current_stats[k]
            b_id = tug_base_map[k]
            b_idx = abs(b_id) - 1
            
            # Constraint: Base departure capacity
            if stat['is_at_base'] and active_base_usage[b_idx] >= base_cap[b_idx]:
                continue
                
            # Constraint: Reachability
            travel_key = f"{stat['last_node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival = stat['available_time'] + time_matrix[travel_key]
            start_time = max(arrival, task_t_lower[t_idx])
            
            # Constraint: Task Time Window
            if start_time > task_t_upper[t_idx] + 1e-6: continue
            
            # Constraint: Return to Base (Final node is num_tasks + abs(base_id))
            finish_time = start_time + task_dur[t_idx]
            base_dest_node = num_tasks + abs(b_id)
            return_key = f"{task_id}_{base_dest_node}"
            if return_key not in time_matrix: continue
            
            total_time_with_return = finish_time + time_matrix[return_key]
            if total_time_with_return > planning_horizon + 1e-6: continue
            
            # Constraint: Fuel Capacity
            # Total = (Previous tasks) + (Travel to new task) + (Service) + (Return to base)
            new_travel_fuel = time_matrix[travel_key] * tug_beta[k] * tug_hp[k]
            service_fuel = task_dur[t_idx] * tug_alpha[k] * tug_hp[k]
            return_fuel = time_matrix[return_key] * tug_beta[k] * tug_hp[k]
            
            total_fuel_needed = stat['fuel_spent_so_far'] + new_travel_fuel + service_fuel + return_fuel
            if total_fuel_needed > tug_fuel_max[k] + 1e-6: continue
            
            potential_tugs.append({
                'k': k,
                'hp': tug_hp[k],
                'arrival': arrival,
                'marginal_fuel': new_travel_fuel + service_fuel
            })
            
        if not potential_tugs: continue
        
        # Sort tugs by fuel efficiency per HP
        potential_tugs.sort(key=lambda x: x['marginal_fuel'] / x['hp'] if x['hp'] > 0 else 0)
        
        # Coalition Building
        best_coalition = None
        min_coalition_fuel = float('inf')
        
        # Try finding the smallest set of efficient tugs that meet HP requirement
        for r in range(1, min(len(potential_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(potential_tugs[:min(len(potential_tugs), 6)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                # The task start time is the max of all tug arrivals and the window start
                c_start = max(max(c['arrival'] for c in combo), task_t_lower[t_idx])
                if c_start > task_t_upper[t_idx] + 1e-6: continue
                
                c_fuel = sum(c['marginal_fuel'] for c in combo)
                if c_fuel < min_coalition_fuel:
                    min_coalition_fuel = c_fuel
                    best_coalition = {'tugs': [c['k'] for c in combo], 'start': c_start}
            if best_coalition: break # Found sufficient coalition at size r

        if best_coalition:
            # Score: High priority for early deadlines, low priority for high fuel consumption
            urgency = (planning_horizon - task_t_upper[t_idx]) / planning_horizon
            # Normalize fuel: assume 1000kg is a standard "high" cost unit
            cost_factor = min_coalition_fuel / 1000.0
            score = (urgency * 10.0) - cost_factor
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=task_id,
                    start_time=best_coalition['start']
                )

    return best_op, {}