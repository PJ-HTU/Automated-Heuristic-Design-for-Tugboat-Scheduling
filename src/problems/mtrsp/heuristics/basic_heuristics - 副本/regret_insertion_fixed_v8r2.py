import math
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def regret_insertion_fixed_v8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-2 Insertion heuristic for MTRSP.
    Ensures feasibility by checking:
    1. Time Windows (a_s, b_s)
    2. Planning Horizon (including return to depot)
    3. Fuel Capacity (Service + Transit + Return to base)
    4. Collaborative Horsepower and Max Tug limits
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    alphas = problem_state['tugboat_alpha']
    betas = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    task_candidates = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        service_t = problem_state['task_service_time'][idx]
        tw_low = problem_state['task_time_window_lower'][idx]
        tw_high = problem_state['task_time_window_upper'][idx]
        
        # 1. Evaluate each tugboat's individual feasibility for this task
        feasible_tugs_info = []
        for k in range(num_tugboats):
            # Current state of tugboat k
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Travel time from current location (task exit or depot) to new task entrance
            travel_key = f"{curr_loc}_{task_id}"
            travel_t = time_matrix.get(travel_key, 1e6)
            arrival_t = curr_time + travel_t
            
            # Earliest start is max of arrival and time window opening
            ready_t = max(arrival_t, tw_low)
            
            # Check if start time is within window
            if ready_t > tw_high:
                continue
            
            # Check if service completion + return to depot is within horizon
            return_key = f"{task_id}_{problem_state['num_tasks'] + 1}"
            return_t = time_matrix.get(return_key, 1e6)
            if ready_t + service_t + return_t > horizon:
                continue
                
            # Fuel Check: (Current) + (Travel to task) + (Service) + (Return to depot)
            # Note: Current fuel already includes return from previous task, 
            # so we subtract that old return and add the new path.
            old_return_t = 0
            if curr_loc != 0:
                old_return_key = f"{curr_loc}_{problem_state['num_tasks'] + 1}"
                old_return_t = time_matrix.get(old_return_key, 0)
            
            added_travel_fuel = betas[k] * tugboat_hp[k] * travel_t
            service_fuel = alphas[k] * tugboat_hp[k] * service_t
            return_fuel = betas[k] * tugboat_hp[k] * return_t
            old_return_fuel = betas[k] * tugboat_hp[k] * old_return_t
            
            total_fuel_after = curr_fuel - old_return_fuel + added_travel_fuel + service_fuel + return_fuel
            
            if total_fuel_after <= fuel_caps[k]:
                feasible_tugs_info.append({
                    'id': k,
                    'ready_time': ready_t,
                    'hp': tugboat_hp[k],
                    'route_len': state['num_tasks_assigned']
                })

        if not feasible_tugs_info:
            continue

        # 2. Find best collaborative combinations
        # Sort by ready_time to find the earliest synchronized start
        feasible_tugs_info.sort(key=lambda x: x['ready_time'])
        
        possible_insertions = []
        for i in range(len(feasible_tugs_info)):
            current_hp = 0
            selected_tugs = []
            max_ready_time = 0
            
            # Try forming a group starting from tugboat i
            for j in range(i, len(feasible_tugs_info)):
                info = feasible_tugs_info[j]
                selected_tugs.append(info['id'])
                current_hp += info['hp']
                max_ready_time = max(max_ready_time, info['ready_time'])
                
                if current_hp >= min_hp_req:
                    if len(selected_tugs) <= max_tugs_allowed:
                        # Cost function: prioritize earlier start time and fewer tugboats
                        cost = max_ready_time + (len(selected_tugs) * 0.5)
                        possible_insertions.append({
                            'tugs': list(selected_tugs),
                            'time': max_ready_time,
                            'cost': cost
                        })
                    break # HP requirement met for this starting i

        possible_insertions.sort(key=lambda x: x['cost'])
        
        if possible_insertions:
            best_cost = possible_insertions[0]['cost']
            # Regret-2 Calculation
            second_best_cost = possible_insertions[1]['cost'] if len(possible_insertions) > 1 else best_cost + 100.0
            regret = second_best_cost - best_cost
            
            task_candidates.append({
                'task_id': task_id,
                'regret': regret,
                'best_op': possible_insertions[0]
            })

    if not task_candidates:
        return None, algorithm_data

    # 3. Select task with maximum regret to minimize future insertion difficulty
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    target = task_candidates[0]
    
    best_op = target['best_op']
    tugs = best_op['tugs']
    positions = []
    for k in tugs:
        state = problem_state['get_tugboat_state'](k)
        positions.append(state['num_tasks_assigned'])

    operator = InsertTaskOperator(
        tugboat_ids=tugs,
        task_id=target['task_id'],
        positions=positions,
        start_time=best_op['time']
    )

    return operator, algorithm_data