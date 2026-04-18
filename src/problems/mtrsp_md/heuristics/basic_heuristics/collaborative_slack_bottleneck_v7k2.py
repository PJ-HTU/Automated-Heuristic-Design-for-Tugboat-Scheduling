from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def collaborative_slack_bottleneck_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Collaborative Slack-Driven Bottleneck Heuristic (CSDB).
    
    Focuses on identifying tasks that are about to become infeasible (Temporal Slack)
    and matching them with the most 'resource-appropriate' tugboat coalitions.
    """
    
    # 1. Extract Problem Data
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

    # 3. Determine Current State of Tugboats and Bases
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_load[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_limit': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks and Find Best Operator
    best_op = None
    max_priority_score = -float('inf')
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_candidates = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Departure Constraint
            if not routes[k] and base_load[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Travel Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # Return Feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if earliest_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel Constraint
            fuel_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel_used'] + fuel_req > tug['fuel_limit']: continue
            
            # Candidate Metric: Efficiency (HP-hours per Fuel) and Slack
            slack = task_tw_upper[t_idx] - earliest_start
            fuel_efficiency = (tug['hp'] * task_durations[t_idx]) / (fuel_req + 1.0)
            
            feasible_candidates.append({
                'id': k, 'start': earliest_start, 'slack': slack, 
                'efficiency': fuel_efficiency, 'hp': tug['hp'], 'fuel_req': fuel_req
            })
            
        if not feasible_candidates: continue
        
        # Build Coalition for Task
        # Sort candidates by a mix of slack (urgency) and efficiency
        feasible_candidates.sort(key=lambda x: (x['slack'], -x['efficiency']))
        
        selected_coalition = None
        # Try to find a coalition that meets HP with minimal tugboats to save resources
        for r in range(1, min(len(feasible_candidates), task_max_vessels[t_idx]) + 1):
            # Use a greedy approach for coalition search within the best candidates
            for combo in combinations(feasible_candidates[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return horizon for all in combo at sync_start
                valid_combo = True
                total_fuel = 0
                for c in combo:
                    ret_key = f"{tid}_{num_tasks + abs(tug_bases[c['id']])}"
                    if sync_start + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                        valid_combo = False
                        break
                    total_fuel += c['fuel_req']
                
                if not valid_combo: continue
                
                avg_slack = sum(c['slack'] for c in combo) / r
                total_hp = sum(c['hp'] for c in combo)
                
                # Score this specific coalition for this task
                # We prefer: low slack, high HP efficiency, and meeting HP req closely
                hp_waste_penalty = total_hp / task_hp_req[t_idx] # Lower is better (closer to 1.0)
                coalition_score = (100.0 / (avg_slack + 0.5)) + (5.0 * (total_hp / (total_fuel + 1.0))) - (2.0 * hp_waste_penalty)
                
                if selected_coalition is None or coalition_score > selected_coalition['score']:
                    selected_coalition = {
                        'tugs': [c['id'] for c in combo],
                        'start': sync_start,
                        'score': coalition_score
                    }
            if selected_coalition: break # Found a working coalition size

        if selected_coalition:
            # Global Task Priority: Slack is the king of bottlenecks
            # Also give bonus to tasks with high HP requirements as they are harder to schedule
            global_task_priority = (50.0 / (selected_coalition['start'] - task_tw_lower[t_idx] + 1.0)) \
                                   + (200.0 / (task_tw_upper[t_idx] - selected_coalition['start'] + 0.1)) \
                                   + (task_hp_req[t_idx] / 1000.0)
            
            if global_task_priority > max_priority_score:
                max_priority_score = global_task_priority
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_coalition['tugs'],
                    task_id=tid,
                    start_time=selected_coalition['start']
                )

    return best_op, {}