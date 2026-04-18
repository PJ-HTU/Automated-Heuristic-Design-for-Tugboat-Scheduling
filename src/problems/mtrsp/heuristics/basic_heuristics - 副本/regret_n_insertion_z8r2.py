from src.problems.mtrsp.components import *
import numpy as np

def regret_n_insertion_z8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Regret-2 Insertion heuristic.
    Identifies the task that has the largest difference between its best 
    and second-best insertion cost across all tugboats and positions.
    """
    sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](sol)
    
    if not unassigned:
        return None, algorithm_data

    # Parameters from state
    num_tugs = problem_state['num_tugboats']
    hp_tugs = problem_state['tugboat_horsepower']
    min_hp_req = problem_state['task_min_horsepower']
    max_tugs_req = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    
    task_regrets = []

    for task_id in unassigned:
        possible_costs = []
        idx = task_id - 1
        
        # We simplify by looking for the best single-tugboat insertion
        # Collaborative logic can be complex for regret; we prioritize filling slots
        for k in range(num_tugs):
            # Check if tugboat k alone can satisfy HP (common case or first step)
            if hp_tugs[k] < min_hp_req[idx]:
                continue
            
            route = sol.routes[k]
            # Try every insertion position
            for pos in range(len(route) + 1):
                # Calculate timing
                prev_node = 0 if pos == 0 else route[pos-1]
                next_node = problem_state['num_tasks'] + 1 if pos == len(route) else route[pos]
                
                # Arrival Time
                if pos == 0:
                    arrival = time_matrix.get(f"0_{task_id}", 0)
                else:
                    # Time after finishing prev task
                    prev_start = sol.task_start_times[prev_node]
                    prev_dur = serv_time[prev_node-1]
                    travel = time_matrix.get(f"{prev_node}_{task_id}", 0)
                    arrival = prev_start + prev_dur + travel
                
                start_time = max(arrival, tw_lower[idx])
                
                # Window Feasibility
                if start_time > tw_upper[idx]:
                    continue
                
                # Propagation Feasibility (can we still reach next node?)
                finish_time = start_time + serv_time[idx]
                travel_to_next = time_matrix.get(f"{task_id}_{next_node}", 0)
                if pos < len(route):
                    if finish_time + travel_to_next > sol.task_start_times[next_node]:
                        continue
                elif finish_time + travel_to_next > problem_state['planning_horizon']:
                    continue

                # Fuel Calculation (Simplified Delta)
                # Cost = Service Fuel + Transit Change
                serv_fuel = alpha[k] * hp_tugs[k] * serv_time[idx]
                
                # Transit Delta: (Base->Task + Task->Next) - (Base->Next)
                t_prev_task = time_matrix.get(f"{prev_node}_{task_id}", 0)
                t_task_next = time_matrix.get(f"{task_id}_{next_node}", 0)
                t_prev_next = time_matrix.get(f"{prev_node}_{next_node}", 0)
                transit_delta = beta[k] * hp_tugs[k] * (t_prev_task + t_task_next - t_prev_next)
                
                total_delta = serv_fuel + transit_delta
                possible_costs.append((total_delta, k, pos, start_time))

        if not possible_costs:
            continue
            
        # Sort costs to find Best and Second Best
        possible_costs.sort(key=lambda x: x[0])
        
        best_cost = possible_costs[0][0]
        second_best_cost = possible_costs[1][0] if len(possible_costs) > 1 else problem_state['penalty_weight']
        
        regret = second_best_cost - best_cost
        task_regrets.append({
            'task_id': task_id,
            'regret': regret,
            'best_k': possible_costs[0][1],
            'best_pos': possible_costs[0][2],
            'best_time': possible_costs[0][3]
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with MAX regret
    target = max(task_regrets, key=lambda x: x['regret'])
    
    operator = InsertTaskOperator(
        tugboat_ids=target['best_k'],
        task_id=target['task_id'],
        positions=target['best_pos'],
        start_time=target['best_time']
    )
    
    return operator, algorithm_data