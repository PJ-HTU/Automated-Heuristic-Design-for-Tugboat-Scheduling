import math
from typing import List, Dict, Union, Tuple

def bottleneck_aware_feasible_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Heuristic focusing on bottleneck tasks with rigorous feasibility look-ahead.
    Checks time windows, base capacity, fuel limits, and the return-to-base requirement.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Bottleneck Score (Tightness and HP requirement)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        window = tw_upper[idx] - tw_lower[idx]
        score = task_min_hp[idx] / (window + 0.5)
        task_scores.append((t_id, score))
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 4. Track current tugboat status and base usage
    tug_status = {}
    base_usage = {} # base_id -> count of active tugboats
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        base_usage[home_base] = base_usage.get(home_base, 0)
        
        if not route:
            tug_status[k] = {'node': home_base, 'time': 0.0, 'fuel': 0.0}
        else:
            base_usage[home_base] += 1
            last_task = route[-1]
            # Calculate cumulative fuel and time for the existing route
            current_time = current_sol.task_start_times[last_task] + service_time[last_task-1]
            
            # Reconstruct fuel (Service + Transit)
            total_fuel = 0.0
            prev_node = home_base
            for r_task in route:
                # Transit to task
                total_fuel += time_matrix.get(f"{prev_node}_{r_task}", 0) * beta[k] * tug_hp[k]
                # Service
                total_fuel += service_time[r_task-1] * alpha[k] * tug_hp[k]
                prev_node = r_task
            
            tug_status[k] = {'node': last_task, 'time': current_time, 'fuel': total_fuel}

    # 5. Greedy Assignment with Hard Constraints
    for target_task, _ in task_scores:
        idx_t = target_task - 1
        req_hp = task_min_hp[idx_t]
        max_tugs = task_max_tugs[idx_t]
        
        potential_tugs = []
        for k in range(num_tugboats):
            status = tug_status[k]
            home_base = tug_base[k]
            dest_node = num_tasks + abs(home_base)
            
            # Check Base Capacity (Constraint C7/C8)
            if not current_sol.routes[k] and base_usage.get(home_base, 0) >= base_cap[abs(home_base)-1]:
                continue

            # Time check: Current -> Task Start
            key_arrival = f"{status['node']}_{target_task}"
            if key_arrival not in time_matrix: continue
            
            travel_to_time = time_matrix[key_arrival]
            arrival_time = status['time'] + travel_to_time
            start_time = max(arrival_time, tw_lower[idx_t])
            
            # Feasibility: Task Time Window (C10)
            if start_time > tw_upper[idx_t]: continue
            
            # Feasibility: Planning Horizon (C11)
            finish_time = start_time + service_time[idx_t]
            if finish_time > planning_horizon: continue
                
            # Feasibility: Return to Base (C4/C13)
            key_return = f"{target_task}_{dest_node}"
            if key_return not in time_matrix: continue
            return_home_time = finish_time + time_matrix[key_return]
            if return_home_time > planning_horizon: continue

            # Feasibility: Fuel Capacity (C14)
            fuel_to = travel_to_time * beta[k] * tug_hp[k]
            fuel_service = service_time[idx_t] * alpha[k] * tug_hp[k]
            fuel_back = time_matrix[key_return] * beta[k] * tug_hp[k]
            total_projected_fuel = status['fuel'] + fuel_to + fuel_service + fuel_back
            
            if total_projected_fuel > fuel_cap[k]: continue

            potential_tugs.append({
                'id': k,
                'start': start_time,
                'hp': tug_hp[k],
                'cost': travel_to_time * beta[k] * tug_hp[k]
            })

        # Sort tugboats by arrival time then fuel cost
        potential_tugs.sort(key=lambda x: (x['start'], x['cost']))
        
        selected_ids = []
        current_hp = 0.0
        max_start = 0.0
        
        for p_tug in potential_tugs:
            selected_ids.append(p_tug['id'])
            current_hp += p_tug['hp']
            max_start = max(max_start, p_tug['start'])
            
            if current_hp >= req_hp:
                if len(selected_ids) <= max_tugs:
                    # Final collaborative check: can all tugs start at max_start?
                    # Since tw_upper is the same for all, and max_start is the latest arrival:
                    if max_start <= tw_upper[idx_t]:
                        from Solution_Module import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=target_task,
                            start_time=max_start
                        ), algorithm_data
                break # HP met but too many tugs or invalid window

    return None, algorithm_data