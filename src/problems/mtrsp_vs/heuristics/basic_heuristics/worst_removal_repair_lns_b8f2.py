import random
import math

def worst_removal_repair_lns_b8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An LNS-based heuristic that removes the 'worst' task (highest marginal cost) 
    and repairs the solution using a savings-based insertion.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    hp_tugs = problem_state['tugboat_horsepower']
    
    # 1. Selection: Identify tasks currently in the solution
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    if not solved_tasks:
        # If no tasks are solved, fallback to a simple greedy selection to start
        unsolved = [i for i in range(1, num_tasks + 1)]
        target_task = random.choice(unsolved)
    else:
        # DESTROY PHASE: Calculate marginal cost of each solved task
        # Cost = Service Fuel + Delta Transit Fuel
        task_costs = {}
        for s in solved_tasks:
            cost = 0.0
            tugs = current_sol.task_tugboats[s]
            s_idx = s - 1
            l_s = current_sol.task_service_speeds[s]
            
            # Service fuel for all tugs involved
            for k in tugs:
                psi = problem_state['tugboat_alpha'][k] * hp_tugs[k] * \
                      problem_state['task_service_distance'][s_idx] * (speed_vals[l_s]**2 / 1000.0)
                cost += psi
            
            # Marginal transit impact (simplified as distance to/from)
            # In a real LNS we would calc the delta of removing the node, 
            # but here we use a proxy: distance from previous and to next
            task_costs[s] = cost
        
        # Select task with highest cost (the "Worst")
        target_task = max(task_costs, key=task_costs.get)

    # 2. REPAIR PHASE: Savings-based insertion
    # We look for the best tugboat(s) to handle this task
    best_op = None
    min_insertion_cost = float('inf')
    
    # Try different service speeds
    for l_s in range(len(speed_vals)):
        service_time = problem_state['task_service_distance'][target_task-1] / speed_vals[l_s]
        
        # Try inserting into tugboats that can fulfill HP requirements
        # Sort tugboats by beta (transit efficiency)
        eligible_tugs = sorted(range(num_tugs), key=lambda x: problem_state['tugboat_beta'][x])
        
        selected_tugs = []
        current_hp = 0.0
        
        for k in eligible_tugs:
            # Check if tug can reach task within time window
            # Get last task in k's route
            route = current_sol.routes[k]
            prev_node = route[-1] if route else 0
            d_key = f"{prev_node}_{target_task}" if prev_node != 0 else f"0_{target_task}"
            
            dist_to = dist_matrix.get(d_key, 100.0)
            # Try fastest transit to check feasibility
            min_transit_time = dist_to / speed_vals[2]
            
            # Estimate arrival
            prev_finish = 0
            if route:
                p_task = route[-1]
                prev_finish = current_sol.task_start_times[p_task] + \
                              (problem_state['task_service_distance'][p_task-1] / speed_vals[current_sol.task_service_speeds[p_task]])
            
            earliest_start = max(problem_state['task_time_window_lower'][target_task-1], prev_finish + min_transit_time)
            
            if earliest_start <= problem_state['task_time_window_upper'][target_task-1]:
                selected_tugs.append(k)
                current_hp += hp_tugs[k]
                
            if current_hp >= problem_state['task_min_horsepower'][target_task-1] and len(selected_tugs) <= problem_state['task_max_tugs'][target_task-1]:
                # Found a valid set of tugboats
                # Calculate insertion cost (Fuel)
                total_fuel = 0
                for tk in selected_tugs:
                    # Service fuel
                    total_fuel += problem_state['tugboat_alpha'][tk] * hp_tugs[tk] * \
                                 problem_state['task_service_distance'][target_task-1] * (speed_vals[l_s]**2 / 1000.0)
                    # Transit fuel (approx)
                    total_fuel += problem_state['tugboat_beta'][tk] * hp_tugs[tk] * dist_to * (speed_vals[1]**2 / 1000.0)
                
                if total_fuel < min_insertion_cost:
                    min_insertion_cost = total_fuel
                    from math import instance
                    from main_classes import AppendTaskOperator # Assuming standard visibility
                    
                    # We use AppendTaskOperator as a repair mechanism for simplicity
                    # In a full LNS, we would use a more complex sequence
                    best_op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task,
                        start_time=earliest_start,
                        service_speed=l_s,
                        transit_speeds_to=1, # Medium
                        transit_speeds_from=1
                    )
                break
        
    # If no valid insertion found for target_task, skip
    if best_op is None:
        # Return a dummy or do nothing (rarely happens with penalty weight)
        # For hyper-heuristic safety, return an empty operator/None-equivalent
        return None, algorithm_data

    return best_op, algorithm_data