from src.problems.mtrsp.components import *
import math

def regret_insertion_k9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Regret-2 Insertion strategy. 
    Selects the task that has the largest difference between its best and second-best 
    insertion costs to minimize future opportunity costs.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    
    task_regret_data = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        feasible_insertions = []
        
        # We simplify the search by looking for single-tugboat or minimal-tugboat feasible insertions
        # to identify the "bottleneck" nature of tasks.
        for k in range(num_tugboats):
            # Constraint check: Horsepower
            if tugboat_hp[k] < task_min_hp[idx]:
                continue
            
            # Get current route state
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Distance/Time calculation
            travel_key = f"{curr_loc}_{task_id}" if curr_loc != 0 else f"0_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = curr_time + travel_time
            
            # Feasibility: Time Window
            start_time = max(arrival_time, tw_lower[idx])
            if start_time > tw_upper[idx]:
                continue
                
            # Feasibility: Fuel
            # Rough estimate: current_fuel + travel_to + service + return_to_depot
            return_key = f"{task_id}_{num_tasks + 1}" # num_tasks is available in state
            return_travel = time_matrix.get(return_key, 1e6)
            
            fuel_cons = problem_state['get_tugboat_fuel_used'](k)
            added_fuel = (problem_state['tugboat_beta'][k] * tugboat_hp[k] * travel_time) + \
                         (problem_state['tugboat_alpha'][k] * tugboat_hp[k] * service_time[idx])
            
            if fuel_cons + added_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue

            # Cost for Regret: Fuel increase
            feasible_insertions.append({
                'tugboat_id': k,
                'start_time': start_time,
                'cost': added_fuel,
                'pos': state['num_tasks_assigned']
            })
        
        # Sort insertions by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        if len(feasible_insertions) >= 2:
            regret_value = feasible_insertions[1]['cost'] - feasible_insertions[0]['cost']
            task_regret_data.append((regret_value, task_id, feasible_insertions[0]))
        elif len(feasible_insertions) == 1:
            # High priority: if only one tugboat can do it, regret is effectively the penalty
            regret_value = problem_state['penalty_weight'] 
            task_regret_data.append((regret_value, task_id, feasible_insertions[0]))

    if not task_regret_data:
        return None, algorithm_data

    # Select task with MAX regret
    task_regret_data.sort(key=lambda x: x[0], reverse=True)
    best_regret_task = task_regret_data[0]
    
    chosen_task_id = best_regret_task[1]
    best_ins = best_regret_task[2]

    operator = InsertTaskOperator(
        tugboat_ids=best_ins['tugboat_id'],
        task_id=chosen_task_id,
        positions=best_ins['pos'],
        start_time=best_ins['start_time']
    )

    return operator, algorithm_data