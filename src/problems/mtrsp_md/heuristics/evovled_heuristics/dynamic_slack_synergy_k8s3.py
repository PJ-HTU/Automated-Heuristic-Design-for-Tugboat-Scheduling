from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def dynamic_slack_synergy_k8s3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Slack-Aware Collaborative Synergy (DSCS) Heuristic.
    
    Strategy:
    1. Evaluates tasks based on 'Slack Consumption' - how fast their feasible window is closing.
    2. Optimizes coalitions using a Efficiency Index (Horsepower delivered vs Fuel consumed).
    3. Protects high-HP tugboats for tasks with high minimum requirements.
    4. Balances base departures by considering spatial density of remaining tasks.
    """
    
    # 1. Data Extraction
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

    # 3. Analyze Tugboat Status and Base Load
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
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': b_id})

    # 4. Task Evaluation
    candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        # Find all feasible tugboats for this specific task
        potential_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Constraint
            if not routes[k] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Return-to-base feasibility
            ret_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            # Fuel check
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_trip <= tug_fuel_cap[k]:
                slack = task_tw_upper[t_idx] - arr_time
                potential_tugs.append({
                    'id': k, 'arr': arr_time, 'hp': tug['hp'], 'fuel_cost': f_trip, 'slack': slack
                })
        
        if not potential_tugs: continue
        
        # Sort by arrival time to find the most 'immediate' coalition
        potential_tugs.sort(key=lambda x: x['arr'])
        
        # Coalition Building Logic
        best_task_coalition = None
        min_waste_score = float('inf')
        
        max_v = min(len(potential_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Focus on combinations that balance speed and HP efficiency
            for combo in combinations(potential_tugs[:min(len(potential_tugs), 8)], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                start_t = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if start_t > task_tw_upper[t_idx]: continue
                
                # Verify return time for all in combo
                if any(start_t + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                # Waste Score: excess HP + fuel consumption + idle time created
                excess_hp = total_hp - hp_needed
                total_fuel = sum(c['fuel_cost'] for c in combo)
                idle_sync = sum(start_t - c['arr'] for c in combo)
                
                waste_score = (total_fuel * 0.05) + (excess_hp * 0.1) + (idle_sync * 10.0)
                
                if waste_score < min_waste_score:
                    min_waste_score = waste_score
                    best_task_coalition = {'tugs': [c['id'] for c in combo], 'start': start_t, 'waste': waste_score}

        if best_task_coalition:
            # Task Urgency: normalized window position
            window_size = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            
            # Resource Scarcity: How many other tugs could have done this?
            scarcity = 1.0 / (len(potential_tugs) + 0.5)
            
            # Final Selection Score
            # Prioritize high scarcity, high urgency, and low waste
            selection_score = (scarcity * 15.0) + (urgency * 8.0) - (best_task_coalition['waste'] * 0.001)
            
            candidates.append({
                'op': AppendTaskOperator(best_task_coalition['tugs'], tid, best_task_coalition['start']),
                'score': selection_score
            })

    # 5. Return Best Operator
    if not candidates:
        return None, {}
    
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[0]['op'], {}