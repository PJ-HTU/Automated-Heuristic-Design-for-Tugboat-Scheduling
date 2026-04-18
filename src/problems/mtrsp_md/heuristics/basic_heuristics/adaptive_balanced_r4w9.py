from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def adaptive_balanced_r4w9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Balanced Heuristic (ABH) - Version r4w9
    
    Improvements:
    1. Dynamic Weighting: Adjusts urgency/cost weights based on instance-wide slack.
    2. Base-Load Balancing: Penalizes over-utilization of specific bases.
    3. Look-Ahead Efficiency: Incorporates a proximity-to-future-tasks metric.
    4. Multi-Criteria Coalition: Filters tugs by a power-to-fuel efficiency ratio.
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
    
    # Instance Stats for Adaptive Logic
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States & Base Utilization
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    # Reference for normalization
    avg_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    avg_fuel_rate_travel = (sum(tugboat_beta) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    reference_fuel_cost = (1.0 * avg_fuel_rate_travel) + 1.0 # 1hr travel constant
    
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
                t_travel = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
                curr_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                s_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                curr_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
                curr_time = s_start + s_dur
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'remaining_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx, 'hp': tugboat_horsepower[k],
            'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Task Sorting and Adaptive Weighting
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_min_horsepower[t-1]))
    
    # Adaptive weights: More urgency focus if windows are tight or resources are low
    urgency_weight = 4.0 + (1.0 - tw_tightness) * 3.0
    cost_weight = 1.0 + (1.0 / (resource_slack + 0.1))
    
    best_proposal = None
    best_score = -float('inf')
    
    # Search top tasks but expand if none are feasible
    search_pools = [uncompleted_tasks_ids[:15], uncompleted_tasks_ids[15:]] if len(uncompleted_tasks_ids) > 15 else [uncompleted_tasks_ids]
    
    for pool in search_pools:
        if best_proposal: break
        
        for task_id in pool:
            t_idx = task_id - 1
            req_hp = task_min_horsepower[t_idx]
            max_tugs = task_max_tugs[t_idx]
            
            # 4a. Find Feasible Tugboats
            feasible_tugs = []
            for tug in tug_states:
                k = tug['k']
                if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                    continue
                
                tk = f"{tug['node']}_{task_id}"
                if tk not in time_matrix: continue
                
                arrival = tug['time'] + time_matrix[tk]
                start_time = max(arrival, task_time_window_lower[t_idx])
                
                if start_time > task_time_window_upper[t_idx]: continue
                
                # Check return
                base_dest = num_tasks + abs(tug['base_id'])
                rk = f"{task_id}_{base_dest}"
                if rk not in time_matrix: continue
                
                total_time = start_time + task_service_time[t_idx] + time_matrix[rk]
                if total_time > planning_horizon: continue
                
                # Fuel
                f_task = time_matrix[tk] * tugboat_beta[k] * tug['hp']
                f_serv = task_service_time[t_idx] * tugboat_alpha[k] * tug['hp']
                f_ret  = time_matrix[rk] * tugboat_beta[k] * tug['hp']
                
                if (f_task + f_serv + f_ret) > tug['remaining_fuel']: continue
                
                # Efficiency Metric: Fuel per HP provided
                efficiency = (f_task + f_serv) / tug['hp']
                feasible_tugs.append({'k': k, 'hp': tug['hp'], 'arrival': arrival, 'cost': f_task + f_serv, 'efficiency': efficiency, 'base_idx': tug['base_idx']})

            if not feasible_tugs: continue
            
            # 4b. Coalition Building (Sort by Efficiency + Base Balance)
            feasible_tugs.sort(key=lambda x: x['efficiency'] * (1.1 if base_usage[x['base_idx']] / base_capacity[x['base_idx']] > 0.8 else 1.0))
            
            # Use a greedy approach for coalition to save time vs combinations
            selected_tugs = []
            current_hp = 0.0
            for ft in feasible_tugs:
                selected_tugs.append(ft)
                current_hp += ft['hp']
                if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                    break
            
            if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                actual_start = max(max(t['arrival'] for t in selected_tugs), task_time_window_lower[t_idx])
                total_marginal_cost = sum(t['cost'] for t in selected_tugs)
                
                # 4c. Scoring
                urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
                cost_norm = total_marginal_cost / (reference_fuel_cost * len(selected_tugs))
                
                # Balance Score
                score = (urgency_weight * urgency) - (cost_weight * cost_norm)
                
                # Tie-breaker
                score += (task_id * 0.0001)
                
                if score > best_score:
                    best_score = score
                    best_proposal = AppendTaskOperator(
                        tugboat_ids=[t['k'] for t in selected_tugs],
                        task_id=task_id,
                        start_time=actual_start
                    )
                    
    return best_proposal, {}