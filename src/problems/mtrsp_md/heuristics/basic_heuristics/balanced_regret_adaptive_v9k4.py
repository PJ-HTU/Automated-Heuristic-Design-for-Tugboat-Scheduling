from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_regret_adaptive_v9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Regret Adaptive Heuristic (BRAH) - Version v9k4
    
    Improves stability by dynamically adjusting the urgency-cost trade-off based on 
    instance-specific resource slack and using a look-ahead fit metric.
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
    
    # Instance Statistics for Adaptive Tuning
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    window_tightness = problem_state.get('Time Window Tightness', 0.5)
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States & Normalization
    tug_states = []
    base_departure_counts = {i: 0 for i in range(len(base_capacity))}
    avg_tug_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    
    # Dynamic reference fuel based on instance statistics
    avg_fuel_rate = (sum(tugboat_beta) / num_tugboats) * avg_tug_hp if num_tugboats > 0 else 1.0
    reference_fuel_cost = avg_fuel_rate * (sum(time_matrix.values()) / len(time_matrix) if time_matrix else 1.0)
    if reference_fuel_cost <= 1e-6: reference_fuel_cost = 100.0

    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        curr_fuel, curr_time = 0.0, 0.0
        
        if not routes[k]:
            curr_node = str(base_id)
        else:
            base_departure_counts[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
                curr_fuel += (t_travel * tugboat_beta[k] * tugboat_horsepower[k])
                s_dur = task_service_time[t_id - 1]
                curr_fuel += (s_dur * tugboat_alpha[k] * tugboat_horsepower[k])
                curr_time = task_start_times[t_id] + s_dur
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Adaptive Scoring Logic
    # If windows are tight or resources are low, prioritize urgency more heavily
    urgency_weight = 6.0 / (resource_slack + 0.1) if resource_slack < 1.0 else 4.0
    cost_weight = 1.0
    
    best_proposal = None
    best_score = -float('inf')
    
    # Examine tasks with a bias towards urgency but allow high-quality fits to win
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    # Consider a broader window but penalize score for non-urgent tasks
    for rank, task_id in enumerate(uncompleted_tasks_ids):
        # Efficiency: If we already have a very good score, skip the tail of the urgency list
        if rank > 25 and best_score > 0:
            break
            
        t_idx = task_id - 1
        win_start, win_end = task_time_window_lower[t_idx], task_time_window_upper[t_idx]
        req_hp, max_tugs = task_min_horsepower[t_idx], task_max_tugs[t_idx]
        duration = task_service_time[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            if tug['is_at_base'] and base_departure_counts[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arr = max(tug['time'] + time_matrix[travel_key], win_start)
            if arr > win_end or arr + duration > planning_horizon: continue
            
            base_dest = num_tasks + abs(tug['base_id'])
            ret_key = f"{task_id}_{base_dest}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if arr + duration + ret_time > planning_horizon: continue
            
            f_travel = time_matrix[travel_key] * tugboat_beta[tug['k']] * tug['hp']
            f_service = duration * tugboat_alpha[tug['k']] * tug['hp']
            f_return = ret_time * tugboat_beta[tug['k']] * tug['hp']
            
            if (f_travel + f_service + f_return) > tug['rem_fuel']: continue
            
            # Opportunity cost: using a huge tug for a tiny task is bad
            hp_fit = tug['hp'] / req_hp if req_hp > 0 else 1.0
            
            feasible_tugs.append({
                'k': tug['k'], 'hp': tug['hp'], 'arrival': arr,
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'hp_fit': hp_fit
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by a blend of cost and HP fit
        feasible_tugs.sort(key=lambda x: x['cost'] + (x['hp_fit'] * reference_fuel_cost * 0.2))
        
        # Form coalition (Greedy but HP-aware)
        subset = feasible_tugs[:min(len(feasible_tugs), 10)]
        found_coalition = None
        
        for r in range(1, min(len(subset), max_tugs) + 1):
            for combo in combinations(subset, r):
                if sum(c['hp'] for c in combo) < req_hp: continue
                
                start_t = max(c['arrival'] for c in combo)
                if start_t > win_end: continue
                
                total_cost = sum(c['cost'] for c in combo)
                hp_waste = sum(c['hp'] for c in combo) - req_hp
                
                # Adjusted cost includes penalty for wasting HP capacity
                adj_cost = total_cost + (hp_waste * (sum(tugboat_beta)/num_tugboats) * duration)
                
                if found_coalition is None or adj_cost < found_coalition['adj_cost']:
                    found_coalition = {
                        'tugs': [c['k'] for c in combo],
                        'start_time': start_t,
                        'adj_cost': adj_cost,
                        'pure_cost': total_cost
                    }
            if found_coalition: break # Take smallest valid r to save tugs

        if found_coalition:
            # Normalized metrics for global scoring
            urgency_val = (planning_horizon - win_end) / planning_horizon
            cost_val = found_coalition['adj_cost'] / reference_fuel_cost
            
            # Rank penalty to ensure we still favor the urgency list order
            rank_penalty = rank * 0.05
            
            score = (urgency_weight * urgency_val) - (cost_weight * cost_val) - rank_penalty
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=found_coalition['tugs'],
                    task_id=task_id,
                    start_time=found_coalition['start_time']
                )

    return best_proposal, {}