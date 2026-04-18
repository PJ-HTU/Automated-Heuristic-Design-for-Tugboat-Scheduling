from src.problems.mtrsp.components import *
import math

def regret_based_insertion_v8q2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a 2-Regret Insertion Heuristic.
    Calculates the regret value (cost_second_best - cost_best) for each unassigned task
    across all feasible insertion positions and selects the task with the maximum regret.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    current_solution = problem_state['current_solution']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    beta = problem_state['tugboat_beta']

    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_req = task_max_tugs[idx]
        
        # We consider potential single-tugboat insertions for simplicity in calculating regret
        # Find all feasible (tugboat, position) pairs
        insertion_costs = []
        
        for k in range(num_tugboats):
            if tugboat_hp[k] < min_hp_req:
                continue # Skip if single tugboat can't meet HP (simplification for regret)
                
            route = current_solution.routes[k]
            # Try all positions in the route
            for pos in range(len(route) + 1):
                # Calculate arrival time and feasibility
                if pos == 0:
                    prev_loc = 0
                    prev_time = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_loc = prev_task
                    # Estimation: use start time + service time
                    prev_time = current_solution.task_start_times[prev_task] + task_service_time[prev_task-1]

                travel_key = f"{prev_loc}_{task_id}"
                arrival_time = prev_time + time_matrix.get(travel_key, 0.0)
                start_time = max(arrival_time, task_tw_lower[idx])
                
                # Check Time Window and Horizon
                if start_time > task_tw_upper[idx]:
                    continue
                
                # Check next task constraint if inserting in middle
                feasible_seq = True
                if pos < len(route):
                    next_task = route[pos]
                    travel_after = f"{task_id}_{next_task}"
                    next_arrival = start_time + task_service_time[idx] + time_matrix.get(travel_after, 0.0)
                    if next_arrival > current_solution.task_start_times[next_task]:
                        feasible_seq = False
                
                if feasible_seq:
                    # Cost defined as incremental transit fuel
                    added_dist = time_matrix.get(travel_key, 0.0)
                    cost = added_dist * beta[k] * tugboat_hp[k]
                    insertion_costs.append((cost, k, pos, start_time))

        if not insertion_costs:
            continue

        # Sort costs to find best and second best
        insertion_costs.sort(key=lambda x: x[0])
        
        best_cost = insertion_costs[0][0]
        second_best_cost = insertion_costs[1][0] if len(insertion_costs) > 1 else best_cost + 5000 # Penalty for having only one option
        
        regret_value = second_best_cost - best_cost
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_k': insertion_costs[0][1],
            'best_pos': insertion_costs[0][2],
            'best_start': insertion_costs[0][3]
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with Maximum Regret
    best_candidate = max(task_regrets, key=lambda x: x['regret'])
    
    operator = InsertTaskOperator(
        tugboat_ids=best_candidate['best_k'],
        task_id=best_candidate['task_id'],
        positions=best_candidate['best_pos'],
        start_time=best_candidate['best_start']
    )

    return operator, algorithm_data