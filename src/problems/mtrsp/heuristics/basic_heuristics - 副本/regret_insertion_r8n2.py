from src.problems.mtrsp.components import *
import math

def regret_insertion_r8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Regret-2 Insertion Heuristic: Prioritizes tasks that have a high cost difference 
    between their best and second-best feasible insertion positions.
    """
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    unassigned = problem_state['get_unassigned_tasks']()
    
    if not unassigned:
        return None, algorithm_data

    task_regrets = []

    for task_id in unassigned:
        # Task parameters (1-indexed for logic, 0-indexed for data lists)
        idx = task_id - 1
        max_tugs_needed = problem_state['task_max_tugs'][idx]
        min_hp_req = problem_state['task_min_horsepower'][idx]
        window_start = problem_state['task_time_window_lower'][idx]
        window_end = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        feasible_insertions = []

        # Evaluate all tugboats for potential insertion
        for k in range(num_tugs):
            tug_hp = problem_state['tugboat_horsepower'][k]
            tug_alpha = problem_state['tugboat_alpha'][k]
            tug_beta = problem_state['tugboat_beta'][k]
            route = problem_state['current_solution'].routes[k]
            
            # Try every position in the route (0 to len(route))
            for pos in range(len(route) + 1):
                # Determine arrival time and travel distance change
                # For simplicity in regret calculation, we estimate local cost increase
                prev_node = 0 if pos == 0 else route[pos-1]
                next_node = (num_tasks + 1) if pos == len(route) else route[pos]
                
                # Time calculations
                if pos == 0:
                    arr_time = problem_state['time_matrix'].get(f'0_{task_id}', 0)
                else:
                    # Time when finishes prev task + travel
                    prev_finish = problem_state['current_solution'].task_start_times[prev_node] + problem_state['task_service_time'][prev_node-1]
                    travel = problem_state['time_matrix'].get(f'{prev_node}_{task_id}', 0)
                    arr_time = prev_finish + travel
                
                start_time = max(arr_time, window_start)
                
                # Feasibility Check: Time window and fuel
                if start_time > window_end:
                    continue
                
                # Check downstream impact (simplified look-ahead)
                # If there's a next node, check if we can still reach it
                if pos < len(route):
                    arrival_at_next = start_time + duration + problem_state['time_matrix'].get(f'{task_id}_{next_node}', 0)
                    if arrival_at_next > problem_state['task_time_window_upper'][next_node-1]:
                        continue

                # Cost Calculation: Transit fuel increase
                # New: prev->task + task->next. Old: prev->next
                d_p_t = problem_state['time_matrix'].get(f'{prev_node}_{task_id}', 0)
                d_t_n = problem_state['time_matrix'].get(f'{task_id}_{next_node}', 0)
                d_p_n = problem_state['time_matrix'].get(f'{prev_node}_{next_node}', 0)
                
                transit_increase = (d_p_t + d_t_n - d_p_n) * tug_beta * tug_hp
                service_fuel = duration * tug_alpha * tug_hp
                total_increase = transit_increase + service_fuel
                
                feasible_insertions.append({
                    'tug_id': k,
                    'pos': pos,
                    'cost': total_increase,
                    'start_time': start_time,
                    'hp': tug_hp
                })

        if not feasible_insertions:
            continue

        # Sort by cost (ascending)
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Check if we can satisfy HP requirement
        # To simplify Regret-2, we look at the best single-tug if possible, 
        # or the best valid combination if collaborative is mandatory.
        best_cost = feasible_insertions[0]['cost']
        second_best_cost = feasible_insertions[1]['cost'] if len(feasible_insertions) > 1 else problem_state['penalty_weight']
        
        regret_value = second_best_cost - best_cost
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_op': feasible_insertions[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # Selection: Task with MAX regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    target = task_regrets[0]
    best_op = target['best_op']
    
    # Handle multi-tugboat requirement logic
    task_idx = target['task_id'] - 1
    if best_op['hp'] < problem_state['task_min_horsepower'][task_idx]:
        # If the best single tug isn't enough, we search for a partner
        # This is a simplified collaborative logic for the heuristic move
        tug_ids = [best_op['tug_id']]
        positions = [best_op['pos']]
        current_hp = best_op['hp']
        
        # Try to find additional nearest tugboats (greedy addition to satisfy regret choice)
        for other in range(num_tugs):
            if other == best_op['tug_id'] or len(tug_ids) >= problem_state['task_max_tugs'][task_idx]:
                continue
            tug_ids.append(other)
            positions.append(0) # Simplistically append to start or end
            current_hp += problem_state['tugboat_horsepower'][other]
            if current_hp >= problem_state['task_min_horsepower'][task_idx]:
                break
        
        return InsertTaskOperator(
            tugboat_ids=tug_ids,
            task_id=target['task_id'],
            positions=positions,
            start_time=best_op['start_time']
        ), algorithm_data

    # Return standard single insertion
    return InsertTaskOperator(
        tugboat_ids=best_op['tug_id'],
        task_id=target['task_id'],
        positions=best_op['pos'],
        start_time=best_op['start_time']
    ), algorithm_data