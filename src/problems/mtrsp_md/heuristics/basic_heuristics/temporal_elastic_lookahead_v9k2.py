from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_elastic_lookahead_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Elastic-Lookahead (TELA) Heuristic.
    
    Strategy:
    1.  Temporal Density Map: Identifies time intervals with high task overlap to protect resource slack.
    2.  Elasticity Scoring: Measures how much of a tugboat's remaining 'life' is consumed by a task.
    3.  Collaborative Synergy: Optimizes for the minimum horsepower waste in coalitions.
    4.  Base Flow Balancing: Prevents premature depletion of tugboats from a single base.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Build Temporal Density Map
    # Count how many tasks overlap at 1-hour intervals to identify bottlenecks
    density_map = [0] * int(horizon + 1)
    for t_id in uncompleted:
        idx = t_id - 1
        start_bin = int(task_tw_lower[idx])
        end_bin = min(int(task_tw_upper[idx] + task_durations[idx]), int(horizon))
        for b in range(start_bin, end_bin + 1):
            density_map[b] += 1

    # 4. Pre-calculate Tugboat Status and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id})

    # 5. Evaluate Task Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort uncompleted by urgency and power requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))

    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        # Find all feasible tugboats for this specific task
        potential_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Basic feasibility
            if start_time > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                     (time_matrix[ret_key] * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            # Scoring the individual tugboat's fit
            # Slack consumption: how much of the remaining horizon does this task take?
            remaining_horizon = horizon - tug['time']
            task_impact = (task_durations[t_idx] + time_matrix[travel_key]) / (remaining_horizon + 0.1)
            
            potential_tugs.append({
                'id': k, 'arr': arr_time, 'start': start_time, 
                'impact': task_impact, 'hp': tug_hp[k], 'cost': f_trip
            })
            
        if not potential_tugs: continue
        
        # Collaborative Coalition Search
        # Sort by impact (ascending) and start time
        potential_tugs.sort(key=lambda x: (x['impact'], x['start']))
        
        best_task_coalition = None
        best_coalition_score = -float('inf')
        
        # Check subsets (limited for performance)
        max_v = min(len(potential_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            for combo in combinations(potential_tugs[:7], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                actual_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if actual_start > task_tw_upper[t_idx]: continue
                
                # Metric: HP Efficiency (Avoid over-committing massive tugs to small tasks)
                hp_efficiency = hp_needed / total_hp if total_hp > 0 else 1.0
                
                # Metric: Temporal Density Impact
                # If we assign tugs during a high-density time, the penalty is higher
                time_bin = int(actual_start)
                density_penalty = density_map[time_bin] if time_bin < len(density_map) else 0
                
                total_impact = sum(c['impact'] for c in combo)
                
                # Combine into coalition value
                c_score = (hp_efficiency * 5.0) - (total_impact * 2.0) - (density_penalty * 0.5)
                
                if c_score > best_coalition_score:
                    best_coalition_score = c_score
                    best_task_coalition = {'tugs': [c['id'] for c in combo], 'start': actual_start}

        if best_task_coalition:
            # Global Task Priority
            # Urgency: Tasks closer to their deadline
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            
            # Regret: Fewer potential tugboats = higher priority
            regret = 1.0 / (len(potential_tugs) + 0.5)
            
            final_score = (10.0 * urgency) + (8.0 * regret) + best_coalition_score
            
            if final_score > max_global_score:
                max_global_score = final_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_task_coalition['tugs'],
                    task_id=tid,
                    start_time=best_task_coalition['start']
                )

    return best_op, {}