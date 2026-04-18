from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_resource_allocation_x7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Allocation Heuristic (RRA).
    
    Fixes feasibility by:
    1. Rigorous fuel accounting (including mandatory return-to-base leg).
    2. Strict base capacity management (departures = arrivals).
    3. Precise time-window and planning horizon propagation.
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

    # 3. Calculate Current State precisely
    # Track current fuel and time for each tugboat
    tug_current_status = []
    # Base usage: count how many tugboats from each base are already dispatched
    base_usage = {b_idx: 0 for b_idx in range(1, problem_state['num_bases'] + 1)}
    
    for k in range(num_tugboats):
        b_val = tug_bases[k] # e.g., -1, -2
        b_idx = abs(b_val)
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_val)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_val)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_current_status.append({'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_idx': b_idx, 'b_val': b_val})

    # 4. Evaluate Tasks
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (earliest deadline)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    for tid in uncompleted[:15]: # Search window for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            status = tug_current_status[k]
            b_idx = status['b_idx']
            b_val = status['b_val']
            
            # Constraint: Base Capacity (C7/C8)
            # If tugboat is currently at base, using it increases base dispatch count
            if not routes[k] and base_usage[b_idx] >= base_caps[b_idx-1]:
                continue
            
            # Constraint: Travel Time to Task (C12/C13)
            travel_key = f"{status['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_at_task = status['time'] + travel_time
            earliest_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Constraint: Latest Start Time (C10)
            if earliest_start > task_tw_upper[t_idx] + 1e-6: continue
            
            # Constraint: Planning Horizon (C11)
            finish_time = earliest_start + task_durations[t_idx]
            if finish_time > horizon + 1e-6: continue
            
            # Constraint: Return to Home Base (C4/C9/C14)
            # Must be able to return to node n + |b|
            dest_node = num_tasks + b_idx
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            if finish_time + return_travel_time > horizon + 1e-6: continue
            
            # Fuel Calculation (Trip to task + Service + Essential Return Trip)
            fuel_to_task = travel_time * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = return_travel_time * tug_betas[k] * tug_hp[k]
            
            total_fuel_needed = status['fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_fuel_needed > tug_fuel_cap[k] + 1e-6: continue
            
            # Tugboat is feasible for this task
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'arrival': arrival_at_task,
                'cost': fuel_to_task + fuel_service,
                'efficiency': (fuel_to_task + fuel_service) / tug_hp[k]
            })

        # Check if HP requirement can be met (C2) and max tugs limit (C1)
        if not feasible_tugs or sum(t['hp'] for t in feasible_tugs) < task_hp_req[t_idx]:
            continue
            
        # 5. Coalition Building (Greedy approach to satisfy HP with minimum tugs)
        feasible_tugs.sort(key=lambda x: x['efficiency'])
        
        selected_tugs = []
        current_hp = 0.0
        for tug in feasible_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            if current_hp >= task_hp_req[t_idx]:
                break
        
        if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
            # Calculate synchronized start time for the coalition
            actual_start = max(max(t['arrival'] for t in selected_tugs), task_tw_lower[t_idx])
            
            # Final verification of start time against deadline
            if actual_start <= task_tw_upper[t_idx] + 1e-6:
                # Scoring: prioritize urgency and efficiency
                urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
                cost_score = sum(t['cost'] for t in selected_tugs)
                
                # Combine into global heuristic score
                score = (urgency_score * 500) - (cost_score * 0.01)
                
                if score > max_score:
                    max_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[t['id'] for t in selected_tugs],
                        task_id=tid,
                        start_time=actual_start
                    )

    return best_op, {}