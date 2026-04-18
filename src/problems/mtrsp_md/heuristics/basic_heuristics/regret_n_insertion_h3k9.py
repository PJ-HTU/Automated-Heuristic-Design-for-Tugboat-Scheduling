import math
from typing import List, Dict, Union, Tuple

def regret_n_insertion_h3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic.
    Strategy: For each uncompleted task, calculate the insertion cost into all feasible 
    routes/positions. The task with the largest difference (regret) between the 
    best and second-best insertion cost is selected and inserted.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    thp = problem_state['tugboat_horsepower']
    t_beta = problem_state['tugboat_beta']
    t_alpha = problem_state['tugboat_alpha']
    base_assign = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i+1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Heuristic Logic: Calculate Regret for each uncompleted task
    best_insertions = [] # List of (task_id, regret_value, best_tugboat_ids, best_pos, best_time)

    for task_idx in uncompleted_tasks:
        task_id = task_idx + 1
        feasible_costs = []
        
        # We simplify the search: find the best single tugboat or pair that can serve the task
        # To maintain diversity, we look at inserting the task into existing routes
        for k in range(num_tugboats):
            # Check if tugboat k can satisfy horsepower or if it needs help
            # (Simplification: find best single insertion first)
            route = current_sol.routes[k]
            base_id = base_assign[k]
            
            # Evaluate every possible insertion position in the route
            for pos in range(len(route) + 1):
                # Calculate arrival time and travel cost increase
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = (num_tasks - base_id) if pos == len(route) else route[pos]
                
                # Check Time Feasibility
                # Time from prev to task
                travel_in = time_matrix.get(f"{prev_node}_{task_id}", 9999)
                start_time_at_task = travel_in # Minimal if coming from base
                if pos > 0:
                    prev_start = current_sol.task_start_times[prev_node]
                    start_time_at_task = prev_start + serv_time[prev_node-1] + travel_in
                
                actual_start = max(start_time_at_task, tw_lower[task_idx])
                
                # Pruning
                if actual_start > tw_upper[task_idx]:
                    continue
                
                # Check impact on next node in route
                travel_out = time_matrix.get(f"{task_id}_{next_node}", 9999)
                arrival_at_next = actual_start + serv_time[task_idx] + travel_out
                
                feasible_next = True
                if pos < len(route):
                    if arrival_at_next > tw_upper[next_node-1]:
                        feasible_next = False
                
                if not feasible_next:
                    continue

                # Cost calculation (Fuel)
                # Extra fuel = fuel(prev->task) + fuel(task->next) - fuel(prev->next) + service_fuel
                c_in = travel_in * t_beta[k] * thp[k]
                c_out = travel_out * t_beta[k] * thp[k]
                c_serv = serv_time[task_idx] * t_alpha[k] * thp[k]
                c_saved = time_matrix.get(f"{prev_node}_{next_node}", 0) * t_beta[k] * thp[k]
                
                marginal_cost = c_in + c_out + c_serv - c_saved
                
                # Check if tugboat alone is enough
                if thp[k] >= task_min_hp[task_idx]:
                    feasible_costs.append((marginal_cost, [k], [pos], actual_start))
                else:
                    # Strategy: Cluster-based logic - ignore multi-tugboat complex combinations 
                    # for this iteration to keep it fast, or find the cheapest partner
                    pass

        # Calculate Regret-2
        if len(feasible_costs) >= 2:
            feasible_costs.sort(key=lambda x: x[0])
            regret = feasible_costs[1][0] - feasible_costs[0][0]
            best_insertions.append((task_id, regret, feasible_costs[0][1], feasible_costs[0][2], feasible_costs[0][3]))
        elif len(feasible_costs) == 1:
            # High regret if only one option exists
            best_insertions.append((task_id, 1e6, feasible_costs[0][1], feasible_costs[0][2], feasible_costs[0][3]))

    if not best_insertions:
        return None, algorithm_data

    # 3. Select task with highest regret
    best_insertions.sort(key=lambda x: x[1], reverse=True)
    target_task = best_insertions[0]
    
    # 4. Generate Operator
    # target_task = (task_id, regret, tugboat_ids, positions, start_time)
    op = InsertTaskOperator(
        tugboat_ids=target_task[2],
        task_id=target_task[0],
        positions=target_task[3],
        start_time=target_task[4]
    )
    
    return op, algorithm_data