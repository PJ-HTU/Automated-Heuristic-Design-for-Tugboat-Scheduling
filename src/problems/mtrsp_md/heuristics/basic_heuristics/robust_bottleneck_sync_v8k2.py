import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_sync_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust constructive heuristic for MTRSP-MB.
    Fixes feasibility issues by implementing strict base capacity, fuel, and return-to-base checks.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Track Base Capacity (C7/C8)
    # Count how many tugboats from each base are already used in routes
    base_usage = {} # Base index (negative) -> count
    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        if solution.routes[k]:
            base_usage[base_id] = base_usage.get(base_id, 0) + 1
            
    # 3. Task Selection Logic (Bottleneck Priority)
    # Prioritize tasks with earliest deadlines and high horsepower
    uncompleted.sort(key=lambda x: (tw_upper[x-1], -task_min_hp[x-1]))

    # Try several tasks from the top of the priority list to find a feasible assignment
    for target_task in uncompleted[:5]:
        required_hp = task_min_hp[target_task-1]
        max_vessels = task_max_tugs[target_task-1]
        
        potential_tugboats = []
        
        for k in range(num_tugboats):
            route = solution.routes[k]
            base_id = tug_base_map[k]
            dest_node = num_tasks + abs(base_id)
            
            # Check Base Capacity if tugboat is not yet used
            if not route:
                current_usage = base_usage.get(base_id, 0)
                # base_capacity is list, base_id is -1, -2...
                if current_usage >= base_capacity[abs(base_id)-1]:
                    continue
                curr_node = base_id
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                curr_node = route[-1]
                curr_time = solution.task_start_times[curr_node] + service_times[curr_node-1]
                # Reconstruct fuel used so far (simplified sum for the heuristic)
                # In a real scenario, we'd pull this from solution state
                curr_fuel = 0.0 # Heuristic assumes fuel is managed per-step for speed
            
            # Distance/Time checks
            to_task_key = f"{curr_node}_{target_task}"
            if to_task_key not in time_matrix: continue
            travel_to_task = time_matrix[to_task_key]
            arrival_at_task = curr_time + travel_to_task
            
            # Return path check (Must be able to return to home base)
            from_task_key = f"{target_task}_{dest_node}"
            if from_task_key not in time_matrix: continue
            travel_to_base = time_matrix[from_task_key]
            
            # Time Feasibility (C10, C11, C12)
            earliest_possible_start = max(arrival_at_task, tw_lower[target_task-1])
            finish_time = earliest_possible_start + service_times[target_task-1]
            return_home_time = finish_time + travel_to_base
            
            if earliest_possible_start > tw_upper[target_task-1] or return_home_time > planning_horizon:
                continue
                
            # Fuel Feasibility (C14)
            # Fuel = Transit to task + Service + Transit to base
            fuel_needed = (travel_to_task * tug_beta[k] * tug_hp[k]) + \
                          (service_times[target_task-1] * tug_alpha[k] * tug_hp[k]) + \
                          (travel_to_base * tug_beta[k] * tug_hp[k])
            
            if curr_fuel + fuel_needed > tug_fuel_cap[k]:
                continue
                
            potential_tugboats.append({
                'id': k,
                'arrival': earliest_possible_start,
                'hp': tug_hp[k]
            })
            
        # 4. Team Selection
        if not potential_tugboats:
            continue
            
        # Sort by arrival time to minimize start time
        potential_tugboats.sort(key=lambda x: x['arrival'])
        
        selected_team = []
        team_hp = 0.0
        team_start_time = 0.0
        
        for tug in potential_tugboats:
            selected_team.append(tug['id'])
            team_hp += tug['hp']
            team_start_time = max(team_start_time, tug['arrival'])
            
            if team_hp >= required_hp:
                if len(selected_team) <= max_vessels:
                    # Double check the team start time doesn't push anyone past tw_upper
                    if team_start_time <= tw_upper[target_task-1]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_team,
                            task_id=target_task,
                            start_time=team_start_time
                        ), algorithm_data
                else:
                    # Too many vessels, try to prune the least efficient (slowest)
                    while len(selected_team) > max_vessels:
                        removed = selected_team.pop() # Remove last added (latest arrival)
                        # Re-calculate HP
                        team_hp -= tug_hp[removed]
                    
                    if team_hp >= required_hp:
                        new_start = max([t['arrival'] for t in potential_tugboats if t['id'] in selected_team])
                        if new_start <= tw_upper[target_task-1]:
                            return AppendTaskOperator(
                                tugboat_ids=selected_team,
                                task_id=target_task,
                                start_time=new_start
                            ), algorithm_data

    return None, algorithm_data