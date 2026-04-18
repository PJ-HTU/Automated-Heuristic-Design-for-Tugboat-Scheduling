from src.problems.mtrsp.components import *
from typing import Union
from itertools import combinations

def nearest_neighbor_insertion_48f7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator, None], dict]:
    """Nearest Neighbor Insertion heuristic for MTRSP.
    
    Constructs solution by: (1) starting with task closest to depot, (2) iteratively selecting unassigned task nearest to any assigned task exit, (3) assigning tugboats minimizing fuel, (4) inserting at best position.
    
    Hyper-parameters in **kwargs:
    - fuel_margin (float, default=1.1): Safety margin for fuel capacity
    - time_margin (float, default=0.95): Safety margin for time windows
    
    Args:
        problem_state (dict): Contains num_tasks, num_tugboats, task_max_tugs, task_min_horsepower, task_time_window_lower, task_time_window_upper, task_service_time, tugboat_horsepower, tugboat_fuel_capacity, tugboat_alpha, tugboat_beta, time_matrix, planning_horizon, current_solution
        algorithm_data (dict): Not used
        **kwargs: Hyper-parameters
    
    Returns:
        InsertTaskOperator or AppendTaskOperator for next task insertion, and empty dict.
        Returns None, {} when all tasks assigned or no feasible insertion exists.
    """
    fuel_margin = kwargs.get('fuel_margin', 1.1)
    time_margin = kwargs.get('time_margin', 0.95)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, {}
    
    def calc_service_fuel(tug_id, task_id):
        return tugboat_alpha[tug_id] * tugboat_horsepower[tug_id] * task_service_time[task_id - 1]
    
    def calc_travel_fuel(tug_id, from_node, to_node):
        key = f"{from_node}_{to_node}"
        if key not in time_matrix:
            return float('inf')
        return tugboat_beta[tug_id] * tugboat_horsepower[tug_id] * time_matrix[key]
    
    def calc_tug_fuel(tug_id):
        route = current_solution.routes[tug_id]
        if not route:
            return 0.0
        fuel = calc_travel_fuel(tug_id, 0, route[0])
        for i, tid in enumerate(route):
            fuel += calc_service_fuel(tug_id, tid)
            if i < len(route) - 1:
                fuel += calc_travel_fuel(tug_id, route[i], route[i + 1])
        fuel += calc_travel_fuel(tug_id, route[-1], num_tasks + 1)
        return fuel
    
    def calc_earliest_start(tug_id, task_id, pos):
        route = current_solution.routes[tug_id]
        if pos == 0:
            return time_matrix.get(f"0_{task_id}", float('inf'))
        prev_task = route[pos - 1]
        prev_start = current_solution.task_start_times.get(prev_task, 0)
        prev_svc = task_service_time[prev_task - 1]
        travel = time_matrix.get(f"{prev_task}_{task_id}", float('inf'))
        return prev_start + prev_svc + travel
    
    # Select nearest task
    selected_task = None
    if not assigned_tasks:
        min_dist = float('inf')
        for tid in unassigned_tasks:
            key = f"0_{tid}"
            if key in time_matrix and time_matrix[key] < min_dist:
                min_dist = time_matrix[key]
                selected_task = tid
    else:
        min_dist = float('inf')
        for tid in unassigned_tasks:
            for atid in assigned_tasks:
                key = f"{atid}_{tid}"
                if key in time_matrix and time_matrix[key] < min_dist:
                    min_dist = time_matrix[key]
                    selected_task = tid
    
    if selected_task is None:
        return None, {}
    
    task_idx = selected_task - 1
    required_hp = task_min_horsepower[task_idx]
    max_tugs = task_max_tugs[task_idx]
    tw_lower = task_time_window_lower[task_idx]
    tw_upper = task_time_window_upper[task_idx] * time_margin
    svc_time = task_service_time[task_idx]
    
    best_option = None
    best_fuel = float('inf')
    
    # Try tugboat combinations
    for num_tugs in range(1, min(max_tugs, num_tugboats) + 1):
        for tug_combo in combinations(range(num_tugboats), num_tugs):
            tug_list = list(tug_combo)
            if sum(tugboat_horsepower[t] for t in tug_list) < required_hp:
                continue
            
            if num_tugs == 1:
                tug_id = tug_list[0]
                route = current_solution.routes[tug_id]
                for pos in range(len(route) + 1):
                    earliest = calc_earliest_start(tug_id, selected_task, pos)
                    if earliest > tw_upper:
                        continue
                    start = max(earliest, tw_lower)
                    if start + svc_time > planning_horizon:
                        continue
                    
                    if pos < len(route):
                        next_task = route[pos]
                        travel_next = time_matrix.get(f"{selected_task}_{next_task}", float('inf'))
                        next_earliest = start + svc_time + travel_next
                        if next_earliest > task_time_window_upper[next_task - 1]:
                            continue
                    
                    add_fuel = calc_service_fuel(tug_id, selected_task)
                    if pos == 0:
                        if route:
                            add_fuel += calc_travel_fuel(tug_id, 0, selected_task) + calc_travel_fuel(tug_id, selected_task, route[0]) - calc_travel_fuel(tug_id, 0, route[0])
                        else:
                            add_fuel += calc_travel_fuel(tug_id, 0, selected_task) + calc_travel_fuel(tug_id, selected_task, num_tasks + 1)
                    elif pos == len(route):
                        add_fuel += calc_travel_fuel(tug_id, route[-1], selected_task) + calc_travel_fuel(tug_id, selected_task, num_tasks + 1) - calc_travel_fuel(tug_id, route[-1], num_tasks + 1)
                    else:
                        add_fuel += calc_travel_fuel(tug_id, route[pos - 1], selected_task) + calc_travel_fuel(tug_id, selected_task, route[pos]) - calc_travel_fuel(tug_id, route[pos - 1], route[pos])
                    
                    if calc_tug_fuel(tug_id) + add_fuel > tugboat_fuel_capacity[tug_id] * fuel_margin:
                        continue
                    
                    if add_fuel < best_fuel:
                        best_fuel = add_fuel
                        best_option = (tug_list, pos, start)
            else:
                # Multi-tugboat: append to all routes
                total_fuel = sum(calc_service_fuel(t, selected_task) for t in tug_list)
                max_earliest = 0
                feasible = True
                for tug_id in tug_list:
                    route = current_solution.routes[tug_id]
                    if route:
                        earliest = calc_earliest_start(tug_id, selected_task, len(route))
                        max_earliest = max(max_earliest, earliest)
                        old_return = calc_travel_fuel(tug_id, route[-1], num_tasks + 1)
                        new_travel = calc_travel_fuel(tug_id, route[-1], selected_task) + calc_travel_fuel(tug_id, selected_task, num_tasks + 1)
                        total_fuel += new_travel - old_return
                    else:
                        earliest = time_matrix.get(f"0_{selected_task}", float('inf'))
                        max_earliest = max(max_earliest, earliest)
                        total_fuel += calc_travel_fuel(tug_id, 0, selected_task) + calc_travel_fuel(tug_id, selected_task, num_tasks + 1)
                
                if max_earliest > tw_upper:
                    feasible = False
                start = max(max_earliest, tw_lower)
                if start + svc_time > planning_horizon:
                    feasible = False
                
                for tug_id in tug_list:
                    route = current_solution.routes[tug_id]
                    add_fuel_tug = calc_service_fuel(tug_id, selected_task)
                    if route:
                        add_fuel_tug += calc_travel_fuel(tug_id, route[-1], selected_task) + calc_travel_fuel(tug_id, selected_task, num_tasks + 1) - calc_travel_fuel(tug_id, route[-1], num_tasks + 1)
                    else:
                        add_fuel_tug += calc_travel_fuel(tug_id, 0, selected_task) + calc_travel_fuel(tug_id, selected_task, num_tasks + 1)
                    if calc_tug_fuel(tug_id) + add_fuel_tug > tugboat_fuel_capacity[tug_id] * fuel_margin:
                        feasible = False
                        break
                
                if feasible and total_fuel < best_fuel:
                    best_fuel = total_fuel
                    best_option = (tug_list, -1, start)
    
    if best_option is None:
        return None, {}
    
    tugs, pos, start = best_option
    if pos == -1:
        return AppendTaskOperator(tugboat_ids=tugs, task_id=selected_task, start_time=start), {}
    else:
        return InsertTaskOperator(tugboat_ids=tugs[0], task_id=selected_task, positions=pos, start_time=start), {}