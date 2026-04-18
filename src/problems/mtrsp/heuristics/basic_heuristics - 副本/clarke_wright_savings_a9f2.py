from src.problems.mtrsp.components import *
import math

def clarke_wright_savings_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Clarke-Wright Savings-inspired heuristic for MTRSP.
    Focuses on spatial-temporal efficiency by calculating 'savings' 
    of connecting two tasks rather than returning to the depot.
    """
    # 1. Initialization and Input Extraction
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    unassigned = problem_state['get_unassigned_tasks']()
    
    if not unassigned:
        return None, algorithm_data

    # 2. Calculate Savings Matrix (only for unassigned tasks)
    # Savings(i, j) = Travel(Depot, i) + Travel(j, Depot) - Travel(i, j)
    # In MTRSP, we must account for task exit/entrance locations
    savings = []
    for i in unassigned:
        for j in unassigned:
            if i == j: continue
            
            # Get travel times from matrix
            # 0 is depot, n+1 is return depot
            key_0_i = f"0_{i}"
            key_j_depot = f"{j}_{num_tasks + 1}"
            key_i_j = f"{i}_{j}"
            
            if all(k in time_matrix for k in [key_0_i, key_j_depot, key_i_j]):
                s_val = time_matrix[key_0_i] + time_matrix[key_j_depot] - time_matrix[key_i_j]
                # Filter by temporal feasibility: i must finish before j starts
                # Earliest finish i + travel i_j <= Latest start j
                if (problem_state['task_time_window_lower'][i-1] + problem_state['task_service_time'][i-1] + 
                    time_matrix[key_i_j] <= problem_state['task_time_window_upper'][j-1]):
                    savings.append(((i, j), s_val))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[1], reverse=True)

    # 3. Selection Strategy: Pick the best task from the top saving pair or highest individual saving
    target_task = None
    if savings:
        target_task = savings[0][0][0] # Pick the first task of the best pair
    else:
        # Fallback: Pick task with largest distance from depot (hardest to reach)
        target_task = max(unassigned, key=lambda t: time_matrix.get(f"0_{t}", 0))

    # 4. Resource Matching (Horsepower and Tugboat Availability)
    # Find a set of tugboats that can reach the task in time and satisfy HP
    sorted_tugs = sorted(range(num_tugs), key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
    
    selected_tugs = []
    current_hp = 0.0
    required_hp = problem_state['task_min_horsepower'][target_task-1]
    max_tugs = problem_state['task_max_tugs'][target_task-1]
    
    # Calculate earliest possible start time across available tugboats
    earliest_possible = problem_state['task_time_window_lower'][target_task-1]
    
    for tug_id in sorted_tugs:
        state = problem_state['get_tugboat_state'](tug_id)
        arrival_time = problem_state['compute_arrival_time'](tug_id, target_task)
        
        # Check if tugboat can reach task within its window
        if arrival_time <= problem_state['task_time_window_upper'][target_task-1]:
            # Check fuel (rough estimate)
            fuel_used = problem_state['get_tugboat_fuel_used'](tug_id)
            if fuel_used < problem_state['tugboat_fuel_capacity'][tug_id] * 0.9: # 10% safety buffer
                selected_tugs.append(tug_id)
                current_hp += problem_state['tugboat_horsepower'][tug_id]
                earliest_possible = max(earliest_possible, arrival_time)
                
                if current_hp >= required_hp or len(selected_tugs) >= max_tugs:
                    break

    # 5. Feasibility Check and Operator Generation
    if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
        # Determine insertion positions (always at the end for Clarke-Wright logic)
        positions = []
        for t_id in selected_tugs:
            positions.append(problem_state['get_tugboat_state'](t_id)['num_tasks_assigned'])
            
        operator = InsertTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=target_task,
            positions=positions,
            start_time=earliest_possible
        )
        return operator, algorithm_data

    # Final fallback if no savings-based move is feasible
    return None, algorithm_data