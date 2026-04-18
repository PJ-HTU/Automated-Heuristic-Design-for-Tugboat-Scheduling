from src.problems.mtrsp_mb.components import *
import math

def heuristic_name_9f1b(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Minimum Fuel-to-Service Ratio Heuristic.
    
    This heuristic selects an uncompleted task and a set of tugboats that minimize the fuel consumption 
    incurred per unit of service duration. It prioritizes tasks that are geographically efficient 
    relative to the tugboats' current positions and home bases.

    Workflow:
    1. Identify all tasks not yet present in the current solution.
    2. For each uncompleted task, evaluate all possible tugboat combinations (limited by task_max_tugs 
       and base assignment constraints).
    3. For each combination, calculate the earliest possible start time considering time windows 
       and travel time from the tugboats' last locations.
    4. Calculate the 'Fuel-to-Service Ratio': (Estimated Transit Fuel + Service Fuel) / Task Duration.
    5. Check feasibility: Horsepower requirements, time windows, fuel capacity, and base departure limits.
    6. Return an AppendTaskOperator for the task-tugboat set with the lowest ratio.

    Hyper-parameters in kwargs:
    - max_combination_search (int): Maximum number of tugboats to consider for collaborative tasks 
      to prevent exponential complexity. Default: 3.
    - fuel_efficiency_weight (float): Weighting factor for transit fuel vs service fuel. Default: 1.0.

    Args:
        problem_state (dict): Contains Input Data and Current Solution.
        algorithm_data (dict): Dictionary for persistent algorithm state.

    Returns:
        tuple[AppendTaskOperator, dict]: The chosen operator and updated algorithm data.
    """
    # 1. Extract necessary data from problem_state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    sol = problem_state['current_solution']
    
    # Input Data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    T_s = problem_state['task_service_time']
    hp_k = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    base_assign = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # Hyper-parameters
    max_comb = kwargs.get('max_combination_search', 3)
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    best_op = None
    min_ratio = float('inf')

    # 3. Iterate through tasks to find the best assignment
    for t_id in uncompleted_tasks:
        t_idx = t_id - 1
        max_req = task_max_tugs[t_idx]
        min_hp_req = task_min_hp[t_idx]
        duration = T_s[t_idx]
        
        if duration <= 0: continue

        # Filter tugboats that could potentially serve this task
        # For simplicity in this heuristic, we look for tugboats from the same base 
        # to simplify collaborative logic and respect base constraints.
        for b_idx in range(len(base_cap)):
            base_id = -(b_idx + 1)
            
            # Check if base has capacity left
            base_departures = sum(1 for k_idx, route in enumerate(sol.routes) 
                                if route and base_assign[k_idx] == base_id)
            if base_departures >= base_cap[b_idx]:
                continue

            # Tugboats belonging to this base
            available_k = [k for k in range(num_tugboats) if base_assign[k] == base_id]
            
            # Try to find a valid subset of tugboats from this base
            # We use a simple greedy selection of tugboats for this task to avoid 2^N
            current_hp = 0.0
            selected_ks = []
            earliest_start = a_s[t_idx]
            total_transit_fuel = 0.0
            total_service_fuel = 0.0
            
            # Sort tugboats by proximity to the task
            k_proximity = []
            for k in available_k:
                last_node = base_id if not sol.routes[k] else sol.routes[k][-1]
                key = f"{last_node}_{t_id}"
                travel_time = time_matrix.get(key, 999.0)
                k_proximity.append((k, travel_time))
            
            k_proximity.sort(key=lambda x: x[1])

            for k, travel_time in k_proximity:
                if len(selected_ks) >= max_req or current_hp >= min_hp_req:
                    break
                
                # Check time feasibility for this specific tugboat
                if not sol.routes[k]:
                    ready_time = travel_time
                else:
                    prev_task = sol.routes[k][-1]
                    ready_time = sol.task_start_times[prev_task] + T_s[prev_task-1] + travel_time
                
                if ready_time > b_s[t_idx]:
                    continue # This tugboat is too late
                
                earliest_start = max(earliest_start, ready_time)
                
                # Calculate fuel for this tugboat
                transit_f = beta_k[k] * hp_k[k] * travel_time
                service_f = alpha_k[k] * hp_k[k] * duration
                
                # Rough check on fuel capacity (ignoring return to base for this heuristic step)
                if transit_f + service_f > fuel_cap[k]:
                    continue
                    
                selected_ks.append(k)
                current_hp += hp_k[k]
                total_transit_fuel += transit_f
                total_service_fuel += service_f

            # 4. If requirements met, calculate ratio
            if current_hp >= min_hp_req and earliest_start <= b_s[t_idx] and earliest_start + duration <= planning_horizon:
                ratio = (total_transit_fuel + total_service_fuel) / duration
                
                if ratio < min_ratio:
                    min_ratio = ratio
                    best_op = AppendTaskOperator(tugboat_ids=selected_ks, task_id=t_id, start_time=earliest_start)

    # 5. Return the best found operator
    if best_op:
        return best_op, {}
    
    return None, {}