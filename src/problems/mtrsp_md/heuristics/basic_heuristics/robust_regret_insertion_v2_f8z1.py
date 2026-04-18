import math
from typing import List, Dict, Union, Tuple

def robust_regret_insertion_v2_f8z1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-2 Insertion Heuristic with strict feasibility checks for time, 
    fuel, and base capacity.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    thp = problem_state['tugboat_horsepower']
    t_fuel_cap = problem_state['tugboat_fuel_capacity']
    t_beta = problem_state['tugboat_beta']
    t_alpha = problem_state['tugboat_alpha']
    base_assign = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Calculate current base utilization
    base_usage = {} # base_idx -> count
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_idx = abs(base_assign[k]) - 1
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1

    best_insertions = []

    for task_id in uncompleted_tasks:
        task_idx = task_id - 1
        feasible_costs = []
        
        for k in range(num_tugboats):
            # Constraint: Tugboat Horsepower (Simple single-tugboat feasibility)
            if thp[k] < task_min_hp[task_idx]:
                continue
                
            route = current_sol.routes[k]
            base_node = base_assign[k]
            dest_node = num_tasks + abs(base_node)
            
            # Constraint: Base Capacity (only if this is the first task for this tugboat)
            if len(route) == 0:
                b_idx = abs(base_node) - 1
                if base_usage.get(b_idx, 0) >= base_cap[b_idx]:
                    continue

            for pos in range(len(route) + 1):
                # 1. Time Propagation Check
                temp_route = route[:pos] + [task_id] + route[pos:]
                temp_times = {}
                curr_node = base_node
                curr_time = 0.0
                possible = True
                
                for node in temp_route:
                    travel_key = f"{curr_node}_{node}"
                    travel_time = time_matrix.get(travel_key, 1e6)
                    arrival = curr_time + travel_time
                    start = max(arrival, tw_lower[node-1])
                    
                    if start > tw_upper[node-1] or start + serv_time[node-1] > planning_horizon:
                        possible = False
                        break
                    
                    temp_times[node] = start
                    curr_time = start + serv_time[node-1]
                    curr_node = node
                
                if not possible:
                    continue
                
                # Check return to base time
                final_travel = time_matrix.get(f"{curr_node}_{dest_node}", 1e6)
                if curr_time + final_travel > planning_horizon:
                    continue

                # 2. Fuel Capacity Check
                total_fuel = 0.0
                curr_node = base_node
                for node in temp_route:
                    # Travel in
                    d_in = time_matrix.get(f"{curr_node}_{node}", 1e6)
                    total_fuel += d_in * t_beta[k] * thp[k]
                    # Service
                    total_fuel += serv_time[node-1] * t_alpha[k] * thp[k]
                    curr_node = node
                # Travel to base
                d_back = time_matrix.get(f"{curr_node}_{dest_node}", 1e6)
                total_fuel += d_back * t_beta[k] * thp[k]
                
                if total_fuel > t_fuel_cap[k]:
                    continue

                # 3. Calculate Marginal Cost
                # For simplicity in regret, use total added fuel
                prev_node = base_node if pos == 0 else route[pos-1]
                next_node = dest_node if pos == len(route) else route[pos]
                
                c_in = time_matrix.get(f"{prev_node}_{task_id}", 1e6) * t_beta[k] * thp[k]
                c_out = time_matrix.get(f"{task_id}_{next_node}", 1e6) * t_beta[k] * thp[k]
                c_serv = serv_time[task_idx] * t_alpha[k] * thp[k]
                c_saved = time_matrix.get(f"{prev_node}_{next_node}", 0) * t_beta[k] * thp[k]
                
                marginal_cost = c_in + c_out + c_serv - c_saved
                feasible_costs.append((marginal_cost, k, pos, temp_times[task_id]))

        if feasible_costs:
            feasible_costs.sort(key=lambda x: x[0])
            regret = feasible_costs[1][0] - feasible_costs[0][0] if len(feasible_costs) > 1 else 1e7
            best_insertions.append({
                'task_id': task_id,
                'regret': regret,
                'k': feasible_costs[0][1],
                'pos': feasible_costs[0][2],
                'start_time': feasible_costs[0][3]
            })

    if not best_insertions:
        return None, algorithm_data

    # Select task with max regret
    best_insertions.sort(key=lambda x: x['regret'], reverse=True)
    target = best_insertions[0]
    
    op = InsertTaskOperator(
        tugboat_ids=[target['k']],
        task_id=target['task_id'],
        positions=[target['pos']],
        start_time=target['start_time']
    )
    
    return op, algorithm_data