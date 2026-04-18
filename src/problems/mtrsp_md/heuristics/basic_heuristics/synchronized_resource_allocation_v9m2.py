from src.problems.mtrsp_md.components import *
import math

def synchronized_resource_allocation_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Synchronized Resource Allocation (SRA).
    
    A robust heuristic that ensures feasibility by strictly validating:
    1. Multi-tugboat synchronization (all tugs arrive before start).
    2. Correct fuel consumption (including origin-return logic).
    3. Base capacity limits (departure and arrival).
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

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Current Base Loads
    # Base b uses origin node b (negative). Capacity is checked against these.
    num_problem_bases = len(base_caps) + 1
    base_usage = {b_id: 0 for b_id in range(-1, -num_problem_bases, -1)}
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[tug_bases[k]] += 1

    # 4. Evaluate Candidates
    candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            # C7/C8: Base Capacity Check (only if tugboat is not already active)
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # Determine current position and time
            if not routes[k]:
                curr_node = str(b_id)
                curr_time = 0.0
                accumulated_fuel = 0.0
            else:
                last_task = routes[k][-1]
                curr_node = str(last_task)
                curr_time = task_start_times[last_task] + task_durations[last_task-1]
                # Re-calculate fuel for existing route (excluding base return)
                accumulated_fuel = 0.0
                prev = str(b_id)
                for r_tid in routes[k]:
                    leg_time = time_matrix.get(f"{prev}_{r_tid}", 0.0)
                    accumulated_fuel += leg_time * tug_betas[k] * tug_hp[k] # Travel
                    accumulated_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k] # Service
                    prev = str(r_tid)

            # Check travel to new task
            travel_key = f"{curr_node}_{tid}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = curr_time + time_matrix[travel_key]
            if arrival_at_task > task_tw_upper[t_idx]: continue
            
            # Check return to base from new task
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            # Comprehensive Fuel Check (Route + New Task + Return)
            new_service_fuel = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            new_travel_fuel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            return_fuel = time_matrix[return_key] * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = accumulated_fuel + new_travel_fuel + new_service_fuel + return_fuel
            if total_projected_fuel > tug_fuel_cap[k]: continue
            
            # Planning Horizon Check
            if max(arrival_at_task, task_tw_lower[t_idx]) + task_durations[t_idx] + time_matrix[return_key] > horizon:
                continue

            feasible_tugs.append({
                'id': k,
                'arrival': arrival_at_task,
                'hp': tug_hp[k],
                'cost': time_matrix[travel_key] # Heuristic cost: travel time
            })
            
        if not feasible_tugs: continue
        
        # Sort by arrival time and travel efficiency
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['cost']))
        
        # Build coalition
        selected_ids = []
        required_hp = task_hp_req[t_idx]
        current_hp = 0.0
        latest_arrival = 0.0
        
        for ft in feasible_tugs:
            selected_ids.append(ft['id'])
            current_hp += ft['hp']
            latest_arrival = max(latest_arrival, ft['arrival'])
            if current_hp >= required_hp and len(selected_ids) <= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the group
        if current_hp >= required_hp and len(selected_ids) <= task_max_vessels[t_idx]:
            start_time = max(latest_arrival, task_tw_lower[t_idx])
            
            # Scoring: Priority to high HP requirement and tight windows
            # Higher score = better candidate
            urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
            utilization = current_hp / (required_hp + 1.0)
            score = (urgency * 100) + (required_hp / 1000.0) - (latest_arrival / horizon) - utilization
            
            candidates.append({
                'op': AppendTaskOperator(tugboat_ids=selected_ids, task_id=tid, start_time=start_time),
                'score': score
            })

    if not candidates:
        return None, {}

    # Return best candidate
    best_candidate = max(candidates, key=lambda x: x['score'])
    return best_candidate['op'], {}