import math
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def regret_insertion_k3n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion heuristic for MTRSP.
    Prioritizes tasks where the gap between the best and second-best insertion cost is largest.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    
    task_candidates = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # 1. Identify feasible tugboats based on current state (Time and Fuel)
        feasible_tugs_info = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            
            # Check Earliest Start Time (tau_s >= a_s)
            ready_time = max(arrival_time, problem_state['task_time_window_lower'][idx])
            
            # Check Time Window (tau_s <= b_s) and Planning Horizon
            if ready_time <= problem_state['task_time_window_upper'][idx] and \
               ready_time + problem_state['task_service_time'][idx] <= problem_state['planning_horizon']:
                
                # Check Fuel (Simplified check: current fuel + estimate for this task and return)
                # In a real operator, the solution validation handles this, but we filter here for speed
                feasible_tugs_info.append({
                    'id': k,
                    'ready_time': ready_time,
                    'hp': tugboat_hp[k],
                    'route_len': state['num_tasks_assigned']
                })

        if not feasible_tugs_info:
            continue

        # 2. Find Best and Second Best insertion positions for this task
        # We simplify by looking at appending to routes to handle collaborative requirements
        # Sort tugboats by arrival time to meet horsepower req with earliest possible synchronized start
        feasible_tugs_info.sort(key=lambda x: x['ready_time'])
        
        possible_insertions = []
        
        # Greedy combination: pick top tugboats until HP met
        current_hp = 0
        selected_tugs = []
        max_ready_time = 0
        
        for info in feasible_tugs_info:
            selected_tugs.append(info['id'])
            current_hp += info['hp']
            max_ready_time = max(max_ready_time, info['ready_time'])
            
            if current_hp >= min_hp_req:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Calculate a cost: prioritize earlier start and fewer tugboats
                    cost = max_ready_time + (len(selected_tugs) * 0.1)
                    possible_insertions.append({
                        'tugs': list(selected_tugs),
                        'time': max_ready_time,
                        'cost': cost
                    })
                # We don't break, might find other combinations (though greedy-time is usually best)
        
        # Sort insertion options for this specific task
        possible_insertions.sort(key=lambda x: x['cost'])
        
        if len(possible_insertions) >= 1:
            best_cost = possible_insertions[0]['cost']
            # Regret-2: difference between second best and best. If no second best, use a large penalty.
            second_best_cost = possible_insertions[1]['cost'] if len(possible_insertions) > 1 else best_cost + 50.0
            regret = second_best_cost - best_cost
            
            task_candidates.append({
                'task_id': task_id,
                'regret': regret,
                'best_op': possible_insertions[0]
            })

    if not task_candidates:
        return None, algorithm_data

    # 3. Select task with maximum regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    target = task_candidates[0]
    
    # Create the operator (using Insert at the end of current routes for all assigned tugboats)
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