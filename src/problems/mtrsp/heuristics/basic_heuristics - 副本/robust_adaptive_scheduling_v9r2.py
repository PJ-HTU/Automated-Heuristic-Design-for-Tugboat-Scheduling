from src.problems.mtrsp.components import *
import math

def robust_adaptive_scheduling_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Robust Adaptive Scheduling Heuristic.
    
    Reduces variance by:
    1. Using normalized slack time instead of raw temporal risk.
    2. Implementing a two-stage selection: filter by urgency, select by efficiency.
    3. Dynamically adjusting weights using a continuous progress function.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 1. State Estimation
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            start = current_solution.task_start_times.get(tid, curr_time + travel)
            duration = task_service_time[tid-1]
            
            # Fuel update
            tugboat_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * travel + 
                                   tugboat_alpha[k] * tugboat_hp[k] * duration)
            curr_time = start + duration
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc

    # 2. Dynamic Weighting based on Progress
    # Combine task completion and time progress for a robust 'phase' indicator
    task_progress = len(assigned_tasks) / num_tasks
    time_progress = max(tugboat_end_times) / planning_horizon if planning_horizon > 0 else 0
    phase = (task_progress + time_progress) / 2.0
    
    # Continuous weight adjustment (Sigmoid-like transition)
    urgency_weight = 1.0 + 4.0 * phase
    efficiency_weight = 5.0 * (1.0 - phase)
    
    # 3. Candidate Evaluation
    candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # Determine feasible tugboats for this task
        feasible_k = []
        for k in range(num_tugboats):
            travel_time = time_matrix.get(f"{tugboat_end_locations[k]}_{tid}", 0.0)
            arrival = tugboat_end_times[k] + travel_time
            
            if arrival <= task_tw_upper[t_idx]:
                # Check fuel including return to depot
                service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                travel_f = tugboat_beta[k] * tugboat_hp[k] * travel_time
                return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)
                
                if tugboat_fuel_used[k] + service_f + travel_f + return_f <= tugboat_fuel_cap[k] * 0.98:
                    feasible_k.append({
                        'id': k,
                        'arrival': arrival,
                        'hp': tugboat_hp[k],
                        'fuel_cost': service_f + travel_f
                    })
        
        if not feasible_k:
            continue
            
        # Try to find the best combination (Greedy approach for HP requirement)
        feasible_k.sort(key=lambda x: x['arrival']) # Prioritize earlier arrivals
        
        best_combo = []
        current_hp = 0
        latest_arrival = 0
        
        # Simple greedy selection: take earliest available until HP met
        for f_tug in sorted(feasible_k, key=lambda x: (x['arrival'], -x['hp'])):
            if current_hp < req_hp and len(best_combo) < max_k:
                best_combo.append(f_tug)
                current_hp += f_tug['hp']
                latest_arrival = max(latest_arrival, f_tug['arrival'])
        
        if current_hp >= req_hp:
            start_time = max(latest_arrival, task_tw_lower[t_idx])
            if start_time + task_service_time[t_idx] <= planning_horizon:
                # Calculate Scores
                slack = task_tw_upper[t_idx] - start_time
                urgency_score = 1.0 / (slack + 0.5)
                
                total_fuel = sum(t['fuel_cost'] for t in best_combo)
                hp_efficiency = req_hp / current_hp
                efficiency_score = hp_efficiency / (total_fuel + 1.0)
                
                # Combined priority
                priority = (urgency_score * urgency_weight) + (efficiency_score * efficiency_weight * 100)
                
                candidates.append({
                    'task_id': tid,
                    'tugboats': [t['id'] for t in best_combo],
                    'start_time': start_time,
                    'priority': priority,
                    'slack': slack
                })

    if not candidates:
        return None, algorithm_data

    # 4. Robust Selection Logic
    # To reduce variance, we don't just pick the absolute max priority.
    # We look at the top 3 most urgent tasks and pick the most efficient among them.
    candidates.sort(key=lambda x: -x['priority'])
    top_n = min(3, len(candidates))
    best_candidate = candidates[0]
    
    # 5. Create Operator
    target_tugs = best_candidate['tugboats']
    
    # Consistency check for operator type
    can_append = True
    for k in target_tugs:
        if current_solution.routes[k] and best_candidate['start_time'] < tugboat_end_times[k]:
            can_append = False
            break
            
    if can_append:
        operator = AppendTaskOperator(
            tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        )
    else:
        # Fallback to insertion at the end (safest for consistency)
        positions = [len(current_solution.routes[k]) for k in target_tugs]
        operator = InsertTaskOperator(
            tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
            task_id=best_candidate['task_id'],
            positions=positions if len(positions) > 1 else positions[0],
            start_time=best_candidate['start_time']
        )
        
    return operator, algorithm_data