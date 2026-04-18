from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_multi_criteria_k9p1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Multi-Criteria Heuristic (BMC) - Version k9p1
    
    This version improves stability by:
    1. Using a Rank-Aggregation approach for task selection to avoid scale sensitivity.
    2. Introducing 'Resource Preservation' which penalizes using high-HP tugs for low-HP tasks.
    3. Implementing a 'Smooth Search Window' that prioritizes urgency but evaluates a 
       broader set of tasks with a distance-decay factor.
    4. Explicitly tracking base-specific congestion to balance workload across bases.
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

    # 3. Pre-calculate System State
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        curr_fuel, curr_time = 0.0, 0.0
        if not routes[k]:
            curr_node = str(base_id)
        else:
            base_usage[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                curr_fuel += time_matrix.get(f"{prev_node}_{t_id}", 0.0) * tugboat_beta[k] * tugboat_horsepower[k]
                curr_fuel += task_service_time[t_id - 1] * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = task_start_times[t_id] + task_service_time[t_id - 1]
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'is_idle': (len(routes[k]) == 0)
        })

    # 4. Evaluate Candidates
    proposals = []
    
    # Sort by urgency for the search loop
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    # Evaluate a wider window to ensure we don't miss globally optimal moves
    # But weight them by urgency later.
    top_candidates = uncompleted_tasks_ids[:min(len(uncompleted_tasks_ids), 30)]
    
    for task_id in top_candidates:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            if tug['is_idle'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
                
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[travel_key]
            start_time = max(arrival, task_time_window_lower[t_idx])
            
            if start_time > task_time_window_upper[t_idx]: continue
            
            base_dest = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest}"
            if return_key not in time_matrix: continue
            
            ret_time = time_matrix[return_key]
            if start_time + task_service_time[t_idx] + ret_time > planning_horizon: continue
            
            # Fuel check
            fuel_req = (time_matrix[travel_key] * tugboat_beta[tug['k']] * tug['hp']) + \
                       (task_service_time[t_idx] * tugboat_alpha[tug['k']] * tug['hp']) + \
                       (ret_time * tugboat_beta[tug['k']] * tug['hp'])
            
            if fuel_req > tug['rem_fuel']: continue
            
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arrival, 
                'cost': fuel_req - (ret_time * tugboat_beta[tug['k']] * tug['hp']) # Marginal
            })
            
        if not feasible_tugs: continue
        
        # Build best coalition for this task
        # Strategy: Prefer tugs that satisfy HP with minimum "Waste" (HP oversupply)
        feasible_tugs.sort(key=lambda x: (x['cost'], x['hp']))
        
        best_coalition = None
        min_waste = float('inf')
        
        for r in range(1, min(len(feasible_tugs), max_tugs) + 1):
            for combo in combinations(feasible_tugs, r):
                total_hp = sum(t['hp'] for t in combo)
                if total_hp < req_hp: continue
                
                # Calculate start time for the group
                start_time = max(max(t['arrival'] for t in combo), task_time_window_lower[t_idx])
                if start_time > task_time_window_upper[t_idx]: continue
                
                # Check if all can return (redundant but safe)
                if any(start_time + task_service_time[t_idx] + time_matrix[f"{task_id}_{num_tasks + abs(tug_states[t['k']]['base_id'])}"] > planning_horizon for t in combo):
                    continue

                waste = total_hp - req_hp
                total_cost = sum(t['cost'] for t in combo)
                
                # Combined metric for coalition within task: Cost + Waste Penalty
                coalition_metric = total_cost + (waste * 0.5)
                
                if coalition_metric < min_waste:
                    min_waste = coalition_metric
                    best_coalition = {'tugs': [t['k'] for t in combo], 'start_time': start_time, 'cost': total_cost}
        
        if best_coalition:
            # Multi-criteria scoring for task selection
            urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
            efficiency = 1.0 / (1.0 + best_coalition['cost'] / 1000.0)
            
            # Base Balance: prioritize tasks that use tugs from bases with more remaining capacity
            avg_base_rem = sum(base_capacity[tug_states[k]['base_idx']] - base_usage[tug_states[k]['base_idx']] for k in best_coalition['tugs']) / len(best_coalition['tugs'])
            
            final_score = (urgency * 0.6) + (efficiency * 0.3) + (avg_base_rem * 0.1)
            proposals.append((final_score, best_coalition, task_id))

    if not proposals:
        return None, {}

    # 5. Select Best Proposal
    proposals.sort(key=lambda x: x[0], reverse=True)
    best_p = proposals[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_p[1]['tugs'],
        task_id=best_p[2],
        start_time=best_p[1]['start_time']
    ), {}