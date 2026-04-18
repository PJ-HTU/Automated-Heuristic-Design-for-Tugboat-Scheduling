from src.problems.mtrsp.components import Solution, AppendTaskOperator
import math

def regret_based_insertion_f2e9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Regret-based insertion (k-regret) heuristic.
    Calculates the regret value (difference between 2nd best and best insertion)
    for all unassigned tasks and inserts the one with the highest regret.
    """
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    unassigned = problem_state['get_unassigned_tasks']()
    
    if not unassigned:
        return None, algorithm_data

    # Storage for insertion options: {task_id: [ (cost, tugboat_ids, start_time), ... ]}
    task_options = {}

    for task_id in unassigned:
        options = []
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_low = problem_state['task_time_window_lower'][idx]
        tw_up = problem_state['task_time_window_upper'][idx]
        service_t = problem_state['task_service_time'][idx]

        # Get current states of all tugboats
        tug_states = [problem_state['get_tugboat_state'](k) for k in range(num_tugs)]
        
        # Sort tugboats by horsepower efficiency or availability to reduce search space
        # Here we check single and minimal collaborative pairs for simplicity and efficiency
        potential_combos = []
        # Single tugboat options
        for k in range(num_tugs):
            if problem_state['tugboat_horsepower'][k] >= min_hp:
                potential_combos.append([k])
        
        # Collaborative pairs (if allowed)
        if max_tugs >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if problem_state['tugboat_horsepower'][k1] + problem_state['tugboat_horsepower'][k2] >= min_hp:
                        potential_combos.append([k1, k2])

        for combo in potential_combos:
            # Check feasibility for the whole group
            latest_arrival = 0
            total_transit_fuel = 0
            service_fuel = 0
            feasible = True
            
            for k in combo:
                arr_time = problem_state['compute_arrival_time'](k, task_id)
                latest_arrival = max(latest_arrival, arr_time)
                
                # Check fuel capacity (estimated)
                current_fuel = problem_state['get_tugboat_fuel_used'](k)
                
                # Transit: last_loc -> task_start
                curr_loc = tug_states[k]['current_location']
                transit_key = f"{curr_loc}_{task_id}"
                t_time = problem_state['time_matrix'].get(transit_key, 999)
                
                # Return: task_end -> depot
                return_key = f"{task_id}_{num_tasks + 1}"
                r_time = problem_state['time_matrix'].get(return_key, 999)
                
                t_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * t_time
                s_fuel = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * service_t
                ret_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * r_time
                
                if current_fuel + t_fuel + s_fuel + ret_fuel > problem_state['tugboat_fuel_capacity'][k]:
                    feasible = False
                    break
                
                total_transit_fuel += t_fuel
                service_fuel += s_fuel

            if not feasible:
                continue

            # Check time window
            start_time = max(latest_arrival, tw_low)
            if start_time > tw_up or start_time + service_t > problem_state['planning_horizon']:
                continue
            
            # Cost = Incremental fuel - Weight * TaskCompletion (Weight is handled by selecting task)
            cost = total_transit_fuel + service_fuel
            options.append((cost, combo, start_time))

        if options:
            # Sort by cost ascending
            options.sort(key=lambda x: x[0])
            task_options[task_id] = options

    if not task_options:
        return None, algorithm_data

    # Calculate Regret (2rd best cost - best cost)
    best_regret = -1.0
    selected_task = None

    for task_id, options in task_options.items():
        if len(options) >= 2:
            regret = options[1][0] - options[0][0]
        elif len(options) == 1:
            # High regret for tasks with only one option to ensure they are picked
            regret = options[0][0] + problem_state['penalty_weight'] 
        else:
            continue
            
        if regret > best_regret:
            best_regret = regret
            selected_task = task_id

    if selected_task:
        best_opt = task_options[selected_task][0]
        return AppendTaskOperator(
            tugboat_ids=best_opt[1],
            task_id=selected_task,
            start_time=best_opt[2]
        ), algorithm_data

    return None, algorithm_data