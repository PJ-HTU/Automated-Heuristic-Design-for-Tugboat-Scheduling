from src.problems.mtrsp_md.components import *
import math

def robust_balanced_f7x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Balanced Heuristic (RBH) - Version f7x2
    
    Fixes feasibility issues by implementing rigorous state accumulation 
    and multi-constraint validation for collaborative tasks.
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

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Accurate Tugboat States (Cumulative)
    tug_states = []
    base_usage = {} # Tracks departures from each base
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        c_fuel, c_time = 0.0, 0.0
        prev_node = str(base_id)
        
        if routes[k]:
            base_usage[base_idx] = base_usage.get(base_idx, 0) + 1
            for t_id in routes[k]:
                # Travel to task
                leg_time = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
                c_fuel += leg_time * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Service task
                s_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                c_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
                
                c_time = s_start + s_dur
                prev_node = str(t_id)
            
        tug_states.append({
            'k': k, 
            'last_node': prev_node, 
            'curr_time': c_time,
            'used_fuel': c_fuel,
            'base_id': base_id, 
            'base_idx': base_idx, 
            'hp': tugboat_horsepower[k],
            'is_idle_at_base': (len(routes[k]) == 0)
        })

    # 4. Task Prioritization
    # Sort by urgency (deadline) and then by resource intensity
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], -task_min_horsepower[t-1]))
    
    best_proposal = None
    best_score = -float('inf')
    
    # Heuristic scoring weights
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    urgency_weight = 5.0 + (1.0 - tw_tightness) * 5.0

    for task_id in uncompleted_tasks_ids:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_candidates = []
        
        for tug in tug_states:
            k = tug['k']
            # C7: Base departure capacity limit
            if tug['is_idle_at_base']:
                if base_usage.get(tug['base_idx'], 0) >= base_capacity[tug['base_idx']]:
                    continue
            
            # Time Window & Reachability Check
            leg_key = f"{tug['last_node']}_{task_id}"
            if leg_key not in time_matrix: continue
            
            travel_time = time_matrix[leg_key]
            earliest_arrival = tug['curr_time'] + travel_time
            start_time = max(earliest_arrival, task_time_window_lower[t_idx])
            
            # C10: Latest start time check
            if start_time > task_time_window_upper[t_idx]: continue
            
            # Return to Base Check (C4, C11, C14)
            base_dest = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest}"
            if return_key not in time_matrix: continue
            
            return_travel = time_matrix[return_key]
            finish_time = start_time + task_service_time[t_idx]
            back_at_base = finish_time + return_travel
            
            # C11: Planning horizon check
            if back_at_base > planning_horizon: continue
            
            # C14: Comprehensive Fuel Check
            fuel_to_task = travel_time * tugboat_beta[k] * tug['hp']
            fuel_service = task_service_time[t_idx] * tugboat_alpha[k] * tug['hp']
            fuel_to_base = return_travel * tugboat_beta[k] * tug['hp']
            total_projected_fuel = tug['used_fuel'] + fuel_to_task + fuel_service + fuel_to_base
            
            if total_projected_fuel > tugboat_fuel_capacity[k]: continue
            
            # Candidate is feasible, calculate efficiency
            # Score based on how much HP they contribute vs fuel cost
            efficiency = tug['hp'] / (fuel_to_task + fuel_service + 0.1)
            feasible_candidates.append({
                'k': k, 
                'hp': tug['hp'], 
                'arrival': earliest_arrival, 
                'efficiency': efficiency,
                'marginal_fuel': fuel_to_task + fuel_service
            })

        # 5. Coalition Building (Greedy for performance)
        if not feasible_candidates: continue
        
        # Sort candidates: prioritize high HP contribution and efficiency
        feasible_candidates.sort(key=lambda x: x['efficiency'], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        for cand in feasible_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            if current_hp >= req_hp:
                break
        
        # Verify C1 & C2
        if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
            actual_start = max(max(t['arrival'] for t in selected_tugs), task_time_window_lower[t_idx])
            
            # Double check start time for all selected tugs (redundant but safe)
            if actual_start <= task_time_window_upper[t_idx]:
                # Scoring for the operator selection
                urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
                total_fuel = sum(t['marginal_fuel'] for t in selected_tugs)
                
                score = (urgency * urgency_weight) - (total_fuel * 0.001)
                
                if score > best_score:
                    best_score = score
                    best_proposal = AppendTaskOperator(
                        tugboat_ids=[t['k'] for t in selected_tugs],
                        task_id=task_id,
                        start_time=actual_start
                    )

    return best_proposal, {}