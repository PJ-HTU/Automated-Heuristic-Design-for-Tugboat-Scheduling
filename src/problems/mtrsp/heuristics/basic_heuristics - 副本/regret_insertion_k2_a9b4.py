from src.problems.mtrsp.components import *
import math

def regret_insertion_k2_a9b4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[BaseOperator, dict]:
    """
    Implements a 2-regret insertion heuristic. 
    Prioritizes tasks that have the largest cost difference between their best 
    and second-best insertion positions across all available tugboats.
    """
    
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    tugboat_horsepower = problem_state['tugboat_horsepower']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_service_time = problem_state['task_service_time']
    task_tw_low = problem_state['task_time_window_lower']
    task_tw_up = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    regret_scores = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        possible_insertions = []
        
        # We try to find the best insertion for this task
        # Simplified for MTRSP: We look for the best tugboat(s) to append this task
        for k in range(num_tugboats):
            # Check individual feasibility (basic time and fuel)
            state = problem_state.get('get_tugboat_state')(k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Key for time matrix
            loc_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(loc_key, 1e6)
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_low[idx])
            
            # Check time window and planning horizon
            if start_time > task_tw_up[idx] or (start_time + task_service_time[idx]) > problem_state['planning_horizon']:
                continue
                
            # Check if this tugboat alone or in combination could work
            # For simplicity in this heuristic, we evaluate the 'cost' as arrival time + travel fuel
            # A lower cost is better.
            cost = start_time + (travel_time * 0.1) # weight travel time slightly
            
            # Check fuel (simplified check)
            fuel_used = problem_state.get('get_tugboat_fuel_used')(k)
            # Rough estimate of additional fuel
            added_fuel = (problem_state['tugboat_beta'][k] * tugboat_horsepower[k] * travel_time) + \
                         (problem_state['tugboat_alpha'][k] * tugboat_horsepower[k] * task_service_time[idx])
            
            if fuel_used + added_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue
                
            possible_insertions.append({
                'tugboat_id': k,
                'cost': cost,
                'start_time': start_time
            })

        # Sort insertions by cost
        possible_insertions.sort(key=lambda x: x['cost'])
        
        # Handle collaborative requirement
        # If min_hp requires more than the best tugboat, we need to find a set
        # For the purpose of this regret heuristic, we calculate regret based on the best valid assignment
        valid_assignment = None
        
        # Try to find the best tugboat or group of tugboats to satisfy HP
        if possible_insertions:
            cumulative_hp = 0
            selected_tugs = []
            best_start_time = 0
            
            # Greedy selection of best available tugs for this task to form a 'best option'
            for ins in possible_insertions:
                selected_tugs.append(ins['tugboat_id'])
                cumulative_hp += tugboat_horsepower[ins['tugboat_id']]
                best_start_time = max(best_start_time, ins['start_time'])
                if cumulative_hp >= task_min_hp[idx] and len(selected_tugs) <= task_max_tugs[idx]:
                    valid_assignment = (selected_tugs, best_start_time, ins['cost'])
                    break
        
        if valid_assignment:
            # To calculate 2-regret, we need a second-best assignment
            # We define second-best as the best assignment excluding the primary tugboat used in the first
            second_best_cost = problem_state['penalty_weight'] # Default to penalty if no 2nd option
            
            remaining_insertions = [ins for ins in possible_insertions if ins['tugboat_id'] != valid_assignment[0][0]]
            if remaining_insertions:
                cum_hp_2 = 0
                sel_tugs_2 = []
                for ins in remaining_insertions:
                    sel_tugs_2.append(ins['tugboat_id'])
                    cum_hp_2 += tugboat_horsepower[ins['tugboat_id']]
                    if cum_hp_2 >= task_min_hp[idx] and len(sel_tugs_2) <= task_max_tugs[idx]:
                        second_best_cost = ins['cost']
                        break
            
            regret_value = second_best_cost - valid_assignment[2]
            regret_scores.append({
                'task_id': task_id,
                'tugboat_ids': valid_assignment[0],
                'start_time': valid_assignment[1],
                'regret': regret_value
            })

    if not regret_scores:
        return None, algorithm_data

    # Select task with MAX regret
    best_candidate = max(regret_scores, key=lambda x: x['regret'])
    
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['tugboat_ids'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start_time']
    )

    return operator, algorithm_data