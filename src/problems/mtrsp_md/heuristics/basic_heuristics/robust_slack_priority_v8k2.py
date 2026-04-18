from src.problems.mtrsp_md.components import *
import math

def robust_slack_priority_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Slack-Priority Heuristic (RSPH) - Version v8k2
    
    Fixes feasibility issues by implementing rigorous look-ahead fuel validation,
    correct base capacity tracking, and synchronized coalition start times.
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
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times
    routes = current_solution.routes

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Current Tugboat States and Base Occupancy
    tug_states = []
    # Base indices in problem_state are -1, -2... map to 0, 1...
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(base_id)
        
        if routes[k]:
            base_usage[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                # Travel to task
                move_key = f"{prev_node}_{t_id}"
                curr_fuel += time_matrix.get(move_key, 0.0) * tugboat_beta[k] * tugboat_horsepower[k]
                # Service fuel
                curr_fuel += task_service_time[t_id - 1] * tugboat_alpha[k] * tugboat_horsepower[k]
                # Time update
                curr_time = task_start_times[t_id] + task_service_time[t_id - 1]
                prev_node = str(t_id)
            curr_node = prev_node
        
        # Calculate fuel needed to return home from current position
        base_dest = num_tasks + abs(base_id)
        return_home_key = f"{curr_node}_{base_dest}"
        fuel_to_return_now = time_matrix.get(return_home_key, 0.0) * tugboat_beta[k] * tugboat_horsepower[k]

        tug_states.append({
            'k': k, 
            'node': curr_node, 
            'time': curr_time, 
            'fuel_consumed_so_far': curr_fuel,
            'fuel_to_return_from_curr': fuel_to_return_now,
            'base_id': base_id, 
            'base_idx': base_idx,
            'hp': tugboat_horsepower[k]
        })

    # 4. Evaluate Candidates with Strict Feasibility
    best_proposal = None
    best_score = -float('inf')
    
    # Sort tasks by urgency (earliest deadline first)
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    for task_id in uncompleted_tasks_ids[:20]: # Check top 20 urgent tasks
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_tugs_for_task = []
        for tug in tug_states:
            k = tug['k']
            # Check Base Capacity (C7): Only if tugboat is starting its first task
            if not routes[k] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            # Travel Time Check (C12, C13)
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arrival_at_task, task_time_window_lower[t_idx])
            
            # Time Window Check (C10)
            if earliest_start > task_time_window_upper[t_idx]: continue
            
            # Return Trip Check (C11, C14)
            base_dest = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest}"
            if return_key not in time_matrix: continue
            
            finish_time = earliest_start + task_service_time[t_idx]
            return_arrival = finish_time + time_matrix[return_key]
            if return_arrival > planning_horizon: continue
            
            # Strict Fuel Check (C14)
            # Fuel = (Existing consumed) + (Travel to task) + (Service) + (Travel back to base)
            f_to_task = time_matrix[travel_key] * tugboat_beta[k] * tugboat_horsepower[k]
            f_service = task_service_time[t_idx] * tugboat_alpha[k] * tugboat_horsepower[k]
            f_return = time_matrix[return_key] * tugboat_beta[k] * tugboat_horsepower[k]
            
            total_projected_fuel = tug['fuel_consumed_so_far'] + f_to_task + f_service + f_return
            if total_projected_fuel > tugboat_fuel_capacity[k]: continue
            
            feasible_tugs_for_task.append({
                'k': k, 'hp': tug['hp'], 'arrival': arrival_at_task,
                'cost': f_to_task + f_service, 'idle': earliest_start - tug['time']
            })
            
        if not feasible_tugs_for_task: continue
        
        # Sort tugs by cost and idle time to select coalition
        feasible_tugs_for_task.sort(key=lambda x: (x['arrival'], x['cost']))
        
        # Build Coalition
        coalition = []
        current_hp = 0.0
        for ft in feasible_tugs_for_task:
            coalition.append(ft)
            current_hp += ft['hp']
            if current_hp >= req_hp:
                break
        
        # Final Coalition Validation
        if current_hp >= req_hp and len(coalition) <= max_tugs:
            # All tugs in coalition must start at the same time (the latest arrival)
            actual_start = max(max(t['arrival'] for t in coalition), task_time_window_lower[t_idx])
            
            # Re-verify this synchronized start time doesn't violate upper window
            if actual_start <= task_time_window_upper[t_idx]:
                # Scoring: Priority to urgent tasks with lower resource consumption
                urgency = 1.0 / (task_time_window_upper[t_idx] - task_time_window_lower[t_idx] + 0.1)
                total_cost = sum(t['cost'] for t in coalition)
                score = (urgency * 100) - (total_cost * 0.01)
                
                if score > best_score:
                    best_score = score
                    best_proposal = AppendTaskOperator(
                        tugboat_ids=[t['k'] for t in coalition],
                        task_id=task_id,
                        start_time=actual_start
                    )

    return best_proposal, {}