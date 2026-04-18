import math
from typing import List, Dict, Union, Tuple

def savings_greedy_feasible_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Greedy Constructive Heuristic for MTRSP-MB with strict feasibility checks.
    Ensures Fuel, Time, HP, and Base Capacity constraints are satisfied.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    task_duration = problem_state['task_service_time']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Helper function for full feasibility check of a specific tugboat
    def check_tugboat_feasibility(tug_id: int, new_task_id: int, proposed_start: float) -> bool:
        """Checks if adding new_task_id to tug_id's route is feasible (Time, Fuel, Base)."""
        route = current_sol.routes[tug_id]
        b_idx = abs(tugboat_base[tug_id]) # Base index (1 to p)
        b_origin = -b_idx
        b_dest = num_tasks + b_idx
        
        # A. Base Capacity Check (C7)
        if not route:
            # Count how many tugboats from this base are already used
            count = 0
            for tid, r in enumerate(current_sol.routes):
                if r and tugboat_base[tid] == tugboat_base[tug_id]:
                    count += 1
            if count >= base_capacity[b_idx - 1]:
                return False

        # B. Fuel and Time Calculation
        total_fuel = 0.0
        curr_time = 0.0
        curr_node = b_origin
        
        # Simulate route including existing tasks
        temp_route = route + [new_task_id]
        for i, tid in enumerate(temp_route):
            # Travel to task
            key_move = f"{curr_node}_{tid}"
            if key_move not in time_matrix: return False
            travel_t = time_matrix[key_move]
            total_fuel += travel_t * tugboat_beta[tug_id] * tugboat_hp[tug_id]
            
            # Arrive and Start
            arrival = curr_time + travel_t
            if i == len(temp_route) - 1:
                start_t = proposed_start
            else:
                start_t = current_sol.task_start_times[tid]
            
            if start_t < arrival or start_t > tw_upper[tid-1]: return False
            
            # Service
            total_fuel += task_duration[tid-1] * tugboat_alpha[tug_id] * tugboat_hp[tug_id]
            curr_time = start_t + task_duration[tid-1]
            curr_node = tid
            
        # Return to base (C4/C14)
        key_return = f"{curr_node}_{b_dest}"
        if key_return not in time_matrix: return False
        return_t = time_matrix[key_return]
        total_fuel += return_t * tugboat_beta[tug_id] * tugboat_hp[tug_id]
        
        if total_fuel > tugboat_fuel_cap[tug_id]: return False
        if curr_time + return_t > planning_horizon: return False
        
        return True

    # 3. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    if not unserved_tasks: return None, algorithm_data

    # 4. Greedy Selection: Try to find a single tugboat for a task first
    for task_id in unserved_tasks:
        req_hp = task_min_hp[task_id - 1]
        for tug_id, route in enumerate(current_sol.routes):
            # Quick HP check
            if tugboat_hp[tug_id] < req_hp: continue
            
            # Calculate Earliest Start Time
            if not route:
                b_idx = abs(tugboat_base[tug_id])
                arrival = time_matrix.get(f"-{b_idx}_{task_id}", 999)
            else:
                last_t = route[-1]
                arrival = current_sol.task_start_times[last_t] + task_duration[last_t-1] + time_matrix.get(f"{last_t}_{task_id}", 999)
            
            start_time = max(arrival, tw_lower[task_id - 1])
            
            if start_time <= tw_upper[task_id - 1]:
                if check_tugboat_feasibility(tug_id, task_id, start_time):
                    return AppendTaskOperator(tug_id, task_id, start_time), algorithm_data

    # 5. Fallback: Collaborative Assignment
    for task_id in unserved_tasks:
        req_hp = task_min_hp[task_id - 1]
        max_t = task_max_tugs[task_id - 1]
        
        potential_tugs = []
        for tug_id, route in enumerate(current_sol.routes):
            if not route:
                b_idx = abs(tugboat_base[tug_id])
                arrival = time_matrix.get(f"-{b_idx}_{task_id}", 999)
            else:
                last_t = route[-1]
                arrival = current_sol.task_start_times[last_t] + task_duration[last_t-1] + time_matrix.get(f"{last_t}_{task_id}", 999)
            
            if arrival <= tw_upper[task_id - 1]:
                potential_tugs.append((tug_id, arrival))
        
        # Sort by arrival (greedy)
        potential_tugs.sort(key=lambda x: x[1])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for t_id, arr in potential_tugs:
            # Check feasibility for this specific tugboat
            start_candidate = max(arr, latest_arrival, tw_lower[task_id - 1])
            if check_tugboat_feasibility(t_id, task_id, start_candidate):
                selected_tugs.append(t_id)
                current_hp += tugboat_hp[t_id]
                latest_arrival = max(latest_arrival, arr)
                
                if current_hp >= req_hp:
                    if len(selected_tugs) <= max_t:
                        final_start = max(latest_arrival, tw_lower[task_id - 1])
                        return AppendTaskOperator(selected_tugs, task_id, final_start), algorithm_data
                    else:
                        break # Exceeded max tugs for this task
            if len(selected_tugs) >= max_t: break

    return None, algorithm_data