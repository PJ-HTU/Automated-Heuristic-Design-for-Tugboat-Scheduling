from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_resource_aware_v9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource-Aware Heuristic (BRAH) - Version v9k4
    
    Improvements for Stability:
    1. Dynamic Weighting: Adjusts the trade-off between urgency and fuel based on the 
       Resource Slack Index of the instance.
    2. Power-Efficiency Logic: Prefers coalitions that meet horsepower requirements 
       with the fewest number of tugs to preserve flexibility.
    3. Base Scarcity Factor: penalizes using tugs from bases that have few departures remaining.
    4. Look-ahead Return Penalty: Refines fuel normalization to prevent distance-scale bias.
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
    
    # Instance Statistics for Dynamic Adaptation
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

    # 3. Calculate Tugboat States & Base Scarcity
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    # Pre-calculate base usage
    for k in range(num_tugboats):
        if routes[k]:
            base_idx = abs(tugboat_base_assignment[k]) - 1
            base_usage[base_idx] += 1
            
    # Normalization factors
    avg_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1000.0
    avg_fuel_rate = (sum(tugboat_alpha) + sum(tugboat_beta)) / (2 * num_tugboats) * avg_hp if num_tugboats > 0 else 100.0
    reference_fuel = avg_fuel_rate * (planning_horizon / 4.0) # Approx fuel for 1/4 horizon

    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        curr_fuel = 0.0
        curr_time = 0.0
        prev_node = str(base_id)
        
        for t_id in routes[k]:
            t_travel = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
            curr_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
            s_dur = task_service_time[t_id - 1]
            curr_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
            curr_time = task_start_times[t_id] + s_dur
            prev_node = str(t_id)
            
        tug_states.append({
            'k': k, 'node': prev_node, 'time': curr_time,
            'rem_fuel': tugboat_fuel_capacity[k] - curr_fuel,
            'base_id': base_id, 'base_idx': base_idx,
            'hp': tugboat_horsepower[k], 'is_at_base': (not routes[k])
        })

    # 4. Task Search with Dynamic Urgency
    # Sort by Earliest Start Time then Latest (Slack-based sorting)
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_time_window_lower[t-1]))
    
    best_proposal = None
    best_score = -float('inf')
    
    # Dynamic weighting: If slack is low, prioritize urgency (deadline)
    # If slack is high, prioritize cost efficiency
    urgency_weight = 6.0 if resource_slack < 1.2 else 3.0
    cost_weight = 1.0 if resource_slack < 1.2 else 2.5

    # Look at a reasonable window of tasks to maintain stability
    search_window = uncompleted_tasks_ids[:min(len(uncompleted_tasks_ids), 25)]
    
    for task_id in search_window:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            k = tug['k']
            if tug['is_at_base'] and base_usage[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[travel_key]
            start_time = max(arrival, task_time_window_lower[t_idx])
            if start_time > task_time_window_upper[t_idx]: continue
            
            # Return check
            base_dest = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest}"
            if return_key not in time_matrix: continue
            
            finish_time = start_time + task_service_time[t_idx]
            if finish_time + time_matrix[return_key] > planning_horizon: continue
            
            fuel_req = (time_matrix[travel_key] * tugboat_beta[k] * tug['hp']) + \
                       (task_service_time[t_idx] * tugboat_alpha[k] * tug['hp']) + \
                       (time_matrix[return_key] * tugboat_beta[k] * tug['hp'])
            
            if fuel_req > tug['rem_fuel']: continue
            
            # Scarcity penalty: if base is nearly full, "cost" is higher
            scarcity = 1.0 + (base_usage[tug['base_idx']] / base_capacity[tug['base_idx']])
            
            feasible_tugs.append({
                'k': k, 'hp': tug['hp'], 'arrival': arrival, 
                'cost': fuel_req, 'scarcity': scarcity
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by a blend of cost and horsepower efficiency
        feasible_tugs.sort(key=lambda x: (x['cost'] * x['scarcity']) / x['hp'])
        
        # Coalition formation (limited search for stability)
        best_coalition = None
        min_coalition_cost = float('inf')
        
        # Try different coalition sizes, preferring fewer tugs (hp efficiency)
        for r in range(1, min(len(feasible_tugs), max_tugs) + 1):
            # Optimization: only check a few best combinations to avoid jitter
            for combo in combinations(feasible_tugs[:8], r):
                if sum(c['hp'] for c in combo) < req_hp: continue
                
                c_start = max(max(c['arrival'] for c in combo), task_time_window_lower[t_idx])
                if c_start > task_time_window_upper[t_idx]: continue
                
                c_cost = sum(c['cost'] for c in combo)
                # Small penalty for more tugs to favor single-tug solutions
                adjusted_cost = c_cost * (1.0 + 0.05 * (r - 1))
                
                if adjusted_cost < min_coalition_cost:
                    min_coalition_cost = adjusted_cost
                    best_coalition = {'tugs': [c['k'] for c in combo], 'start': c_start, 'cost': c_cost}
            
            if best_coalition and r >= 1: # Found a valid one for this size
                break 

        if best_coalition:
            # Global Scoring
            urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
            normalized_cost = best_coalition['cost'] / (reference_fuel if reference_fuel > 0 else 1)
            
            score = (urgency_weight * urgency) - (cost_weight * normalized_cost)
            
            if score > best_score:
                best_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=task_id,
                    start_time=best_coalition['start']
                )

    return best_proposal, {}