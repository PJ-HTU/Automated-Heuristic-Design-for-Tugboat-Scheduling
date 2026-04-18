from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_resource_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource & Temporal Adaptive Heuristic (BRTAH)
    
    Refined version focusing on reducing variance by:
    1. Dynamic Weighting: Adjusts urgency/cost trade-offs based on instance statistics.
    2. Base-Load Balancing: Prevents over-utilization of specific bases early on.
    3. Opportunity Cost: Penalizes task-tugboat assignments that leave tugs in remote locations.
    4. Robust Coalition Search: Uses a more comprehensive feasibility window.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # Extract Instance Statistics for Adaptive Weighting
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    fuel_severity = problem_state.get('Fuel Constraint Severity', 0.5)
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(base_id)
        
        if routes[k]:
            base_usage[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{t_id}", 0.0) 
                curr_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                s_dur = task_service_time[t_id - 1]
                curr_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = task_start_times[t_id] + s_dur
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k,
            'node': curr_node,
            'time': curr_time,
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id,
            'base_idx': base_idx,
            'hp': tugboat_horsepower[k],
            'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Adaptive Weights
    # If time windows are tight, prioritize urgency. If fuel is scarce, prioritize cost.
    w_urgency = 4.0 + (2.0 * tw_tightness)
    w_cost = 1.0 + (2.0 * fuel_severity)
    
    # Selection Logic
    best_proposal = None
    best_total_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (EDD)
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    # Search a reasonable subset of tasks to maintain stability/speed
    search_pool = uncompleted_tasks_ids[:min(len(uncompleted_tasks_ids), 25)]
    
    for task_id in search_pool:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        t_start_limit = task_time_window_lower[t_idx]
        t_end_limit = task_time_window_upper[t_idx]
        t_duration = task_service_time[t_idx]
        
        # Find feasible tugs for this specific task
        candidates = []
        for tug in tug_states:
            k = tug['k']
            # Base capacity check
            if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            # Travel constraints
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            t_travel = time_matrix[travel_key]
            
            arrival = tug['time'] + t_travel
            ready_time = max(arrival, t_start_limit)
            
            if ready_time > t_end_limit: continue
            
            # Return path check
            base_dest = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest}"
            if return_key not in time_matrix: continue
            t_return = time_matrix[return_key]
            
            if ready_time + t_duration + t_return > planning_horizon: continue
            
            # Fuel check
            f_travel = t_travel * tugboat_beta[k] * tug['hp']
            f_service = t_duration * tugboat_alpha[k] * tug['hp']
            f_return = t_return * tugboat_beta[k] * tug['hp']
            
            if (f_travel + f_service + f_return) > tug['rem_fuel']: continue
            
            candidates.append({
                'k': k,
                'hp': tug['hp'],
                'ready': ready_time,
                'm_cost': f_travel + f_service,
                'r_cost': f_return,
                'base_idx': tug['base_idx']
            })
            
        if not candidates: continue
        
        # Build a coalition (Greedy approach within task for speed)
        # Sort by marginal cost + return penalty + base balance penalty
        candidates.sort(key=lambda x: x['m_cost'] + 0.5 * x['r_cost'] + (base_usage[x['base_idx']] * 10))
        
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = 0.0
        coalition_cost = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['k'])
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['ready'])
            coalition_cost += cand['m_cost']
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
                
        if current_hp < req_hp: continue
        
        # Scoring the task-coalition pair
        # 1. Urgency: How close are we to the deadline?
        urgency_score = (planning_horizon - t_end_limit) / planning_horizon
        
        # 2. Efficiency: Fuel cost relative to horsepower provided
        # Use a constant denominator to keep scale consistent across instances
        efficiency_score = coalition_cost / (req_hp * t_duration * 0.5 + 1.0)
        
        # 3. Resource Regret: How many other tugs could have done this? (Stability factor)
        regret_factor = 1.0 / (len(candidates) + 1)
        
        total_score = (w_urgency * urgency_score) - (w_cost * efficiency_score) + (2.0 * regret_factor)
        
        if total_score > best_total_score:
            best_total_score = total_score
            best_proposal = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=earliest_possible_start
            )

    return best_proposal, {}