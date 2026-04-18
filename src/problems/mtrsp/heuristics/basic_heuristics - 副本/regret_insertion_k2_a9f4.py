from src.problems.mtrsp.components import *
import math

def regret_insertion_k2_a9f4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a 2-regret insertion heuristic. 
    Selects the unassigned task that has the largest difference (regret) 
    between its second-best and best insertion costs.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    beta = problem_state['tugboat_beta']
    alpha = problem_state['tugboat_alpha']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        possible_insertions = []
        
        # To simplify collaborative logic for regret, we evaluate single best tugboat 
        # or minimal set of tugboats needed to cover horsepower.
        # For diversity, we check all tugboats as primary candidates.
        for k in range(num_tugs):
            route = problem_state['current_solution'].routes[k]
            # Try every position in the route
            for pos in range(len(route) + 1):
                # Calculate arrival and feasibility
                if pos == 0:
                    prev_loc = 0
                    prev_time = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_loc = prev_task
                    # Estimation of finish time
                    prev_time = problem_state['current_solution'].task_start_times[prev_task] + task_dur[prev_task-1]
                
                travel_key = f"{prev_loc}_{task_id}"
                if travel_key not in time_matrix: continue
                
                arrival_time = prev_time + time_matrix[travel_key]
                start_time = max(arrival_time, task_tw_l[idx])
                
                # Check Time Window and Planning Horizon
                if start_time > task_tw_u[idx] or (start_time + task_dur[idx]) > problem_state['planning_horizon']:
                    continue
                
                # Check Horsepower (if single tugboat is enough)
                is_feasible = (tug_hp[k] >= task_min_hp[idx])
                
                # Calculate Cost (Transit fuel + Service fuel)
                # For regret, we focus on the incremental transit cost
                transit_cost = beta[k] * tug_hp[k] * time_matrix[travel_key]
                service_cost = alpha[k] * tug_hp[k] * task_dur[idx]
                
                if is_feasible:
                    possible_insertions.append({
                        'tug_ids': [k],
                        'positions': [pos],
                        'cost': transit_cost + service_cost,
                        'start_time': start_time
                    })

        # Sort insertions by cost
        possible_insertions.sort(key=lambda x: x['cost'])
        
        if not possible_insertions:
            continue
            
        # If only one feasible spot, regret is against a large penalty (W)
        if len(possible_insertions) == 1:
            regret_val = problem_state['penalty_weight']
        else:
            regret_val = possible_insertions[1]['cost'] - possible_insertions[0]['cost']
            
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_val,
            'best_op': possible_insertions[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with maximum regret
    best_target = max(task_regrets, key=lambda x: x['regret'])
    
    op_data = best_target['best_op']
    operator = InsertTaskOperator(
        tugboat_ids=op_data['tug_ids'],
        task_id=best_target['task_id'],
        positions=op_data['positions'],
        start_time=op_data['start_time']
    )

    return operator, algorithm_data