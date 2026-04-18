from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def bottleneck_aware_coalition_f2g9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Bottleneck-Aware Coalition (DBAC) - Version f2g9
    
    Strategy:
    1. Identifies tasks with the tightest resource constraints (bottlenecks).
    2. Evaluates tugboats based on 'Opportunity Cost' - how many other tasks 
       they could have served.
    3. Prioritizes 'Regret' logic: choosing tasks that will soon become infeasible.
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

    # 3. Pre-calculate Tugboat States and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id, 'hp': tug_hp[k]})

    # 4. Bottleneck Analysis: Count how many tugs can reach each task
    task_feasibility_count = {}
    task_to_tug_map = {}
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        for tug in tug_states:
            # Base capacity check
            if not routes[tug['id']] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
                
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[t_key]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            d_node = num_tasks + abs(tug['b_id'])
            r_key = f"{tid}_{d_node}"
            if r_key not in time_matrix: continue
            if start + task_durations[t_idx] + time_matrix[r_key] > horizon: continue
            
            f_trip = (time_matrix[t_key] + time_matrix[r_key]) * tug_betas[tug['id']] * tug['hp']
            f_serv = task_durations[t_idx] * tug_alphas[tug['id']] * tug['hp']
            if tug['fuel'] + f_trip + f_serv > tug_fuel_cap[tug['id']]: continue
            
            feasible_tugs.append({
                'id': tug['id'], 
                'arr': arr, 
                'cost': time_matrix[t_key] * tug_betas[tug['id']] * tug['hp'] + f_serv,
                'slack': task_tw_upper[t_idx] - start
            })
        
        task_feasibility_count[tid] = len(feasible_tugs)
        task_to_tug_map[tid] = feasible_tugs

    # 5. Candidate Selection using Regret/Bottleneck Score
    # Sort tasks: fewer feasible tugs first, then earlier deadlines
    uncompleted.sort(key=lambda tid: (task_feasibility_count[tid], task_tw_upper[tid-1]))
    
    best_op = None
    max_priority_score = -float('inf')
    
    # Evaluate top candidates
    for tid in uncompleted[:10]:
        t_idx = tid - 1
        pool = task_to_tug_map[tid]
        if not pool: continue
        
        # Sort tugboats by a mix of cost and 'Opportunity Cost'
        # Opportunity Cost: how many other uncompleted tasks this tugboat could serve
        for p_item in pool:
            k_id = p_item['id']
            opp_count = 0
            for other_tid in uncompleted:
                if other_tid == tid: continue
                if f"{tug_states[k_id]['node']}_{other_tid}" in time_matrix:
                    opp_count += 1
            p_item['opp_cost'] = opp_count

        # Balance cost vs preserving flexible tugboats
        pool.sort(key=lambda x: x['cost'] * 0.7 + x['opp_cost'] * 50.0)
        
        # Coalition Search
        for r in range(1, min(len(pool), task_max_vessels[t_idx]) + 1):
            # Use a smaller subset for combinatorial search to maintain speed
            for combo in combinations(pool[:min(len(pool), 7)], r):
                total_hp = sum(tug_hp[c['id']] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                actual_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if actual_start > task_tw_upper[t_idx]: continue
                
                # Check return paths
                if any(actual_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_states[c['id']]['b_id'])}"] > horizon for c in combo):
                    continue
                
                # SCORING ENGINE
                # 1. Regret/Bottleneck: High if few tugs can do this task
                bottleneck_score = 10.0 / (task_feasibility_count[tid] + 0.5)
                
                # 2. Temporal Pressure: How close are we to the deadline?
                avg_slack = sum(task_tw_upper[t_idx] - actual_start for c in combo) / r
                temporal_score = (horizon - avg_slack) / horizon
                
                # 3. Fuel Efficiency
                total_fuel = sum(c['cost'] for c in combo)
                fuel_score = 1.0 / (total_fuel + 1.0)
                
                # 4. HP Waste Penalty
                hp_waste = (total_hp - task_hp_req[t_idx]) / (task_hp_req[t_idx] + 1.0)
                
                # Combine
                score = (7.0 * bottleneck_score) + (5.0 * temporal_score) - (2.0 * hp_waste) + (0.0001 * fuel_score)
                
                if score > max_priority_score:
                    max_priority_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[c['id'] for c in combo],
                        task_id=tid,
                        start_time=actual_start
                    )

    return best_op, {}