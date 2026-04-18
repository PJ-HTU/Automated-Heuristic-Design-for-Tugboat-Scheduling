from src.problems.mtrsp.components import *
import math

def regret_n_insertion_k9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Regret-2 insertion strategy for the MTRSP.
    
    Strategy: For each unassigned task, find the best and second-best insertion positions.
    Calculate the 'regret' value (Cost_2nd_best - Cost_best). 
    Select the task with the highest regret to insert first.
    """
    # 1. Initialization and Data Extraction
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    tug_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    
    current_sol = problem_state['current_solution']
    regret_scores = []

    # 2. Evaluate each unassigned task
    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Candidate insertion costs for this task
        insertion_options = []

        # Simplify: Evaluate single tugboat insertions for efficiency in this heuristic
        # (Collaborative logic can be extended here by checking pairs/triplets)
        for k in range(num_tugboats):
            if tug_hp[k] < min_hp_needed:
                continue
                
            route = current_sol.routes[k]
            # Try every position in the route
            for pos in range(len(route) + 1):
                # Calculate arrival and start time
                if pos == 0:
                    prev_loc = '0'
                    prev_time = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_loc = str(prev_task)
                    # Estimate finish time of previous task
                    prev_time = current_sol.task_start_times[prev_task] + task_service_time[prev_task-1]
                
                travel_key = f"{prev_loc}_{task_id}"
                if travel_key not in time_matrix: continue
                
                arrival_time = prev_time + time_matrix[travel_key]
                start_time = max(arrival_time, task_tw_lower[idx])
                
                # Feasibility Check: Time Window
                if start_time > task_tw_upper[idx]:
                    continue
                
                # Feasibility Check: Subsequent tasks in route
                if pos < len(route):
                    next_task = route[pos]
                    travel_after = time_matrix.get(f"{task_id}_{next_task}", 0)
                    if start_time + task_service_time[idx] + travel_after > task_tw_upper[next_task-1]:
                        continue

                # Calculate Fuel delta (Transit + Service)
                service_fuel = alpha[k] * tug_hp[k] * task_service_time[idx]
                
                # Transit delta: [prev->task + task->next] - [prev->next]
                d1 = time_matrix[travel_key]
                d2 = 0.0
                d_old = 0.0
                if pos < len(route):
                    d2 = time_matrix.get(f"{task_id}_{route[pos]}", 0)
                    d_old = time_matrix.get(f"{prev_loc}_{route[pos]}", 0)
                else:
                    d2 = time_matrix.get(f"{task_id}_{num_tugboats + 1}", 0)
                    d_old = time_matrix.get(f"{prev_loc}_{num_tugboats + 1}", 0)
                
                transit_fuel = beta[k] * tug_hp[k] * (d1 + d2 - d_old)
                cost_delta = service_fuel + transit_fuel
                
                insertion_options.append({
                    'cost': cost_delta,
                    'tug_id': k,
                    'pos': pos,
                    'start_time': start_time
                })

        # 3. Calculate Regret Value
        if not insertion_options:
            continue
            
        insertion_options.sort(key=lambda x: x['cost'])
        
        best_cost = insertion_options[0]['cost']
        if len(insertion_options) >= 2:
            second_best_cost = insertion_options[1]['cost']
            regret = second_best_cost - best_cost
        else:
            # High regret for tasks that only have one feasible spot
            regret = 1e6 
            
        regret_scores.append({
            'task_id': task_id,
            'regret': regret,
            'best_op': insertion_options[0]
        })

    # 4. Selection
    if not regret_scores:
        return None, algorithm_data
        
    # Pick task with highest regret
    regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    winner = regret_scores[0]
    op_data = winner['best_op']
    
    target_operator = InsertTaskOperator(
        tugboat_ids=op_data['tug_id'],
        task_id=winner['task_id'],
        positions=op_data['pos'],
        start_time=op_data['start_time']
    )

    return target_operator, algorithm_data