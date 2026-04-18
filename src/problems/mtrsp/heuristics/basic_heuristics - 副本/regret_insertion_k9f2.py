import math
from typing import List, Dict, Tuple, Union
from src.problems.mtrsp.components import Solution, AppendTaskOperator, InsertTaskOperator

def regret_insertion_k9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic for MTRSP.
    Focuses on tasks that have the most to lose if not scheduled in their best position.
    """
    # 1. Extract environment information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    num_tugboats = problem_state['num_tugboats']
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper to calculate insertion cost (transit fuel + service fuel)
    def calculate_insertion_cost(task_id: int, tugboat_ids: List[int], start_time: float) -> float:
        cost = 0.0
        for k in tugboat_ids:
            state = problem_state['get_tugboat_state'](k, current_sol)
            prev_loc = state['current_location']
            
            # Transit cost to task
            key = f"{prev_loc}_{task_id}"
            if key in problem_state['time_matrix']:
                travel_time = problem_state['time_matrix'][key]
                cost += problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * travel_time
            
            # Service cost
            cost += (problem_state['tugboat_alpha'][k] * 
                     problem_state['tugboat_horsepower'][k] * 
                     problem_state['task_service_time'][task_id - 1])
        return cost

    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        max_tugs = problem_state['task_max_tugs'][idx]
        min_hp = problem_state['task_min_horsepower'][idx]
        
        # Determine best tugboat combination for this task based on earliest availability
        available_tugs = []
        for k in range(num_tugboats):
            arr_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            ready_time = max(arr_time, problem_state['task_time_window_lower'][idx])
            
            if ready_time <= problem_state['task_time_window_upper'][idx]:
                # Check fuel (rough estimate for current step)
                current_fuel = problem_state['get_tugboat_fuel_used'](k, current_sol)
                # Potential fuel is current + service + transit to (ignoring return for local heuristic)
                if current_fuel < problem_state['tugboat_fuel_capacity'][k] * 0.9:
                    available_tugs.append((k, ready_time, problem_state['tugboat_horsepower'][k]))

        # Sort tugboats by arrival time to find earliest possible start
        available_tugs.sort(key=lambda x: x[1])
        
        insertion_options = []
        
        # Greedy combination search: find minimal tugboats to satisfy HP
        # For Regret-2, we look for the best and second-best tugboat assignments
        # To simplify, we treat "appending to current routes" as the primary insertion point
        for i in range(len(available_tugs)):
            selected_tugs = []
            current_hp = 0.0
            latest_arrival = 0.0
            
            # Try forming a group starting with tug i
            for j in range(i, len(available_tugs)):
                k_id, r_time, hp = available_tugs[j]
                selected_tugs.append(k_id)
                current_hp += hp
                latest_arrival = max(latest_arrival, r_time)
                
                if current_hp >= min_hp and len(selected_tugs) <= max_tugs:
                    cost = calculate_insertion_cost(task_id, selected_tugs, latest_arrival)
                    insertion_options.append((cost, selected_tugs, latest_arrival))
                    break
                if len(selected_tugs) >= max_tugs:
                    break
        
        insertion_options.sort(key=lambda x: x[0])
        
        if len(insertion_options) >= 2:
            regret = insertion_options[1][0] - insertion_options[0][0]
            task_regrets.append((regret, task_id, insertion_options[0]))
        elif len(insertion_options) == 1:
            # If only one option, give it a high priority (penalty-based regret)
            regret = problem_state['penalty_weight'] * 0.1
            task_regrets.append((regret, task_id, insertion_options[0]))

    if not task_regrets:
        return None, algorithm_data

    # Choose task with Max Regret
    task_regrets.sort(key=lambda x: x[0], reverse=True)
    best_regret, best_task_id, best_option = task_regrets[0]
    best_cost, best_tugs, best_time = best_option

    # Create the operator
    operator = AppendTaskOperator(
        tugboat_ids=best_tugs,
        task_id=best_task_id,
        start_time=best_time
    )

    return operator, algorithm_data