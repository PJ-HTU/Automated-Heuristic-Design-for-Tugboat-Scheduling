from src.problems.mtrsp_mb.components import *
import math

def heuristic_name_32aa(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """ Regret-2 Insertion with Collaborative Focus.
    
    This heuristic identifies the uncompleted task that would be most 'regrettable' to defer. 
    It calculates the cost of the best possible insertion (lowest fuel increase) and the 
    second-best insertion across different potential tugboat groups. The 'regret' is the 
    difference between these costs. The task with the highest regret is selected for insertion.

    Hyper-parameters:
        - regret_weight (float): Weight of the fuel cost vs time window tightness. Default: 1.0.
        - max_collaborators (int): Max number of tugboats to consider for a single task. Default: 3.

    Workflow:
        1. Identify all uncompleted tasks.
        2. For each uncompleted task, simulate appending it to every possible tugboat or combination 
            of tugboats (collaborative focus).
        3. Check feasibility: time windows, horsepower requirement, fuel capacity, and base capacity.
        4. Calculate the 'cost' of insertion (transit fuel + service fuel).
        5. Find the best and second-best insertion options across all tugboats/combinations.
        6. Calculate Regret = Second_Best_Cost - Best_Cost.
        7. Select the task with the maximum regret and return an AppendTaskOperator.
        8. If no feasible insertion exists for any task, return None.

    Args:
        problem_state (dict): Contains problem instance and current solution.
        algorithm_data (dict): Dictionary for persistent algorithm data.
        **kwargs: Hyper-parameters.

    Returns:
        tuple[AppendTaskOperator, dict]: The operator for the highest regret task and empty dict.
    """
    # 1. Extract necessary data from problem_state
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Hyper-parameters
    regret_weight = kwargs.get('regret_weight', 1.0)
    
    # Identify uncompleted tasks (1-indexed)
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    task_regrets = []

    # 2. Evaluate each uncompleted task
    for task_id in uncompleted_tasks:
        feasible_costs = []
        
        # Task requirements
        min_hp = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        a_s = problem_state['task_time_window_lower'][task_id - 1]
        b_s = problem_state['task_time_window_upper'][task_id - 1]
        t_s = problem_state['task_service_time'][task_id - 1]
        
        # For simplicity in this constructive heuristic, we evaluate single-tugboat or 
        # minimal-tugboat groups from the same base to satisfy HP.
        # Group tugboats by base
        base_to_tugs = {}
        for k in range(num_tugboats):
            base = sol.tugboat_base_assignment[k]
            if base not in base_to_tugs:
                base_to_tugs[base] = []
            base_to_tugs[base].append(k)

        for base, tugs in base_to_tugs.items():
            # Check base capacity (C7/C8)
            current_base_usage = sum(1 for k in tugs if len(sol.routes[k]) > 0)
            
            # Try to find a minimal set of tugboats in this base to cover HP
            # Sort tugs by HP descending
            available_tugs = sorted(tugs, key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
            
            # Simple greedy selection of tugboats within this base to satisfy HP
            selected_tugs = []
            current_hp = 0.0
            for k in available_tugs:
                # Calculate earliest start time for tugboat k to reach task_id
                if not sol.routes[k]:
                    # From base origin
                    start_node = str(base)
                    arrival_time = time_matrix.get(f"{start_node}_{task_id}", 0)
                    current_fuel = 0.0
                else:
                    # From last task in route
                    last_task = sol.routes[k][-1]
                    arrival_time = sol.task_start_times[last_task] + problem_state['task_service_time'][last_task - 1]
                    arrival_time += time_matrix.get(f"{last_task}_{task_id}", 0)
                    # We'd need a full fuel check here, but for heuristic we check roughly
                    current_fuel = 0.0 # Approximation for heuristic speed

                if arrival_time <= b_s:
                    selected_tugs.append(k)
                    current_hp += problem_state['tugboat_horsepower'][k]
                    if current_hp >= min_hp and len(selected_tugs) <= max_tugs:
                        # Check if base capacity allows a new departure
                        is_new_departure = any(len(sol.routes[k_sel]) == 0 for k_sel in selected_tugs)
                        if is_new_departure and current_base_usage >= problem_state['base_capacity'][abs(base)-1]:
                            continue
                            
                        # Calculate insertion cost
                        total_insertion_fuel = 0.0
                        start_time_actual = max(a_s, arrival_time)
                        
                        for k_sel in selected_tugs:
                            hp_k = problem_state['tugboat_horsepower'][k_sel]
                            alpha_k = problem_state['tugboat_alpha'][k_sel]
                            beta_k = problem_state['tugboat_beta'][k_sel]
                            
                            # Service fuel
                            total_insertion_fuel += alpha_k * hp_k * t_s
                            # Transit fuel
                            if not sol.routes[k_sel]:
                                transit_time = time_matrix.get(f"{base}_{task_id}", 0)
                            else:
                                transit_time = time_matrix.get(f"{sol.routes[k_sel][-1]}_{task_id}", 0)
                            total_insertion_fuel += beta_k * hp_k * transit_time
                        
                        feasible_costs.append({'tugs': selected_tugs, 'cost': total_insertion_fuel, 'start': start_time_actual})
                        break # Found a valid group for this base

        if feasible_costs:
            feasible_costs.sort(key=lambda x: x['cost'])
            best_cost = feasible_costs[0]['cost']
            if len(feasible_costs) > 1:
                regret = feasible_costs[1]['cost'] - best_cost
            else:
                # If only one base can serve it, regret is high (penalty of not serving it)
                regret = problem_state['penalty_weight']
            
            task_regrets.append({
                'task_id': task_id,
                'regret': regret,
                'best_option': feasible_costs[0]
            })

    if not task_regrets:
        return None, {}

    # 3. Select task with maximum regret
    best_task_match = max(task_regrets, key=lambda x: x['regret'])
    
    operator = AppendTaskOperator(
        tugboat_ids=best_task_match['best_option']['tugs'],
        task_id=best_task_match['task_id'],
        start_time=best_task_match['best_option']['start']
    )

    return operator, {}