from src.problems.mtrsp_md.components import *
import math

def robust_feasible_scheduler_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Feasible Scheduler (RFS) - Version v9k2
    
    A constructive heuristic focused on strict feasibility. It maintains accurate 
    state tracking for each tugboat (time, fuel, and base capacity) to ensure 
    that any task appended is globally feasible for all assigned tugboats.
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
    base_capacity = problem_state['base_capacity']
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

    # 3. Accurately Calculate Current Tugboat States (Time, Fuel, Base Usage)
    tug_states = []
    # base_id is 1-based negative index: -1, -2...
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tugboat_base_assignment[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for t_id in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Service
                s_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                curr_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
                
                # Update time and node (tugboat is at task exit location)
                curr_time = s_start + s_dur
                curr_node = str(t_id)
                prev_node = curr_node
                
        tug_states.append({
            'k': k, 
            'node': curr_node, 
            'time': curr_time,
            'used_fuel': curr_fuel,
            'base_id': b_id,
            'hp': tugboat_horsepower[k],
            'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Filter and Prioritize Tasks
    # Sort by Earliest Start Time and Tightness (Deadline - Duration)
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_lower[t-1], task_time_window_upper[t-1]))

    best_proposal = None
    best_score = -float('inf')

    # Limit search breadth for efficiency
    for task_id in uncompleted_tasks_ids[:20]:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        duration = task_service_time[t_idx]
        
        feasible_tugs_for_task = []
        for tug in tug_states:
            k = tug['k']
            # C7 & C8: Base Capacity Check
            if tug['is_at_base'] and base_usage[tug['base_id']] >= base_capacity[abs(tug['base_id']) - 1]:
                continue
            
            # Connection check
            tk = f"{tug['node']}_{task_id}"
            if tk not in time_matrix: continue
            
            # Time check (Arrival at task entrance)
            arrival_at_task = tug['time'] + time_matrix[tk]
            earliest_start = max(arrival_at_task, task_time_window_lower[t_idx])
            if earliest_start > task_time_window_upper[t_idx]:
                continue
            
            # C11 & Return Path Check (Task exit to home base)
            base_dest_node = num_tasks + abs(tug['base_id'])
            rk = f"{task_id}_{base_dest_node}"
            if rk not in time_matrix: continue
            
            finish_time = earliest_start + duration
            return_arrival = finish_time + time_matrix[rk]
            if return_arrival > planning_horizon:
                continue
                
            # C14: Fuel Check (Total route fuel including return)
            # fuel = existing + travel_to_task + service + travel_to_base
            fuel_to_task = time_matrix[tk] * tugboat_beta[k] * tugboat_horsepower[k]
            fuel_service = duration * tugboat_alpha[k] * tugboat_horsepower[k]
            fuel_return = time_matrix[rk] * tugboat_beta[k] * tugboat_horsepower[k]
            
            total_projected_fuel = tug['used_fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_projected_fuel > tugboat_fuel_capacity[k]:
                continue
                
            feasible_tugs_for_task.append({
                'k': k,
                'arrival': arrival_at_task,
                'hp': tug['hp'],
                'cost': fuel_to_task + fuel_service
            })
            
        if not feasible_tugs_for_task:
            continue
            
        # 5. Coalition Building (Greedy Selection)
        # Sort tugs by arrival time first to minimize task start time, then by cost
        feasible_tugs_for_task.sort(key=lambda x: (x['arrival'], x['cost']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        sum_cost = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft['k'])
            accumulated_hp += ft['hp']
            latest_arrival = max(latest_arrival, ft['arrival'])
            sum_cost += ft['cost']
            
            if accumulated_hp >= req_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Final Verification of requirements (C1, C2)
        if accumulated_hp >= req_hp and len(selected_tugs) <= max_tugs:
            actual_start_time = max(latest_arrival, task_time_window_lower[t_idx])
            
            # Simple but effective scoring: prioritize tasks that finish earlier and cost less
            # High score is better
            score = -(actual_start_time * 2.0 + sum_cost * 0.001)
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=actual_start_time
                )

    return best_proposal, {}