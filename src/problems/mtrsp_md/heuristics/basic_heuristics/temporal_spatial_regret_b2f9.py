from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_spatial_regret_b2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Clustering and Regret-based Assignment (TSCRA).
    
    This heuristic focuses on:
    1. Spatial-Temporal Density: Identifying tasks that cluster together.
    2. Regret Logic: Prioritizing tasks where the gap between the best and second-best 
       assignment option is large.
    3. Base-Proximity Awareness: Balancing task completion with the cost of returning 
       to a specific home base.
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

    # 3. Tugboat Availability and Base Load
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
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Task Clustering Analysis (Density)
    # Tasks are "dense" if they have overlapping time windows and small travel times
    density_scores = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check temporal overlap
            overlap = min(task_tw_upper[t1-1], task_tw_upper[t2-1]) - max(task_tw_lower[t1-1], task_tw_lower[t2-1])
            if overlap >= -1.0: # Within 1 hour of each other
                dist = time_matrix.get(f"{t1}_{t2}", 10.0)
                if dist < 2.0: count += 1
        density_scores[t1] = count

    # 5. Evaluate Candidate Assignments
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check for first departure
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            if tug['fuel'] + f_travel + f_service + f_return > tug['fuel_cap']: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'total_f': f_travel + f_service + f_return
            })

        if not feasible_tugs: continue
        
        # Find best coalition using a greedy efficiency approach
        feasible_tugs.sort(key=lambda x: (x['cost'] / x['hp']))
        
        coalitions = []
        # Look for multiple possible coalitions to calculate regret
        max_v = min(len(feasible_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 6)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                s_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if s_start > task_tw_upper[t_idx]: continue
                
                total_c = sum(c['cost'] for c in combo)
                coalitions.append({'tugs': [c['id'] for c in combo], 'start': s_start, 'cost': total_c})
        
        if coalitions:
            coalitions.sort(key=lambda x: x['cost'])
            best_c = coalitions[0]
            # Regret is the cost difference to the next best coalition size or combo
            regret = (coalitions[1]['cost'] - best_c['cost']) if len(coalitions) > 1 else 500.0
            
            task_candidates.append({
                'tid': tid, 'best_c': best_c, 'regret': regret, 'density': density_scores[tid]
            })

    if not task_candidates:
        return None, {}

    # 6. Final Selection Score
    # Prioritize: High Regret, High Density (clearing clusters), Low Cost
    # We also penalize tasks that are far from the tugboat's home base to favor local efficiency
    
    best_overall_op = None
    max_score = -float('inf')
    
    for cand in task_candidates:
        tid = cand['tid']
        t_idx = tid - 1
        
        # Normalized Urgency
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        
        # Base return penalty (Spatial awareness)
        avg_ret_cost = 0
        for kid in cand['best_c']['tugs']:
            dest_node = num_tasks + abs(tug_bases[kid])
            avg_ret_cost += time_matrix.get(f"{tid}_{dest_node}", 0) * tug_betas[kid] * tug_hp[kid]
        
        # Multi-objective score
        # 10.0 * regret: Don't lose the best option for a constrained task
        # 5.0 * density: Clear tasks that are in crowded areas/times first
        # 8.0 * urgency: Classic deadline priority
        score = (0.05 * cand['regret']) + (2.0 * cand['density']) + (12.0 * urgency) \
                - (0.0005 * cand['best_c']['cost']) - (0.0002 * avg_ret_cost)
        
        if score > max_score:
            max_score = score
            best_overall_op = AppendTaskOperator(
                tugboat_ids=cand['best_c']['tugs'],
                task_id=tid,
                start_time=cand['best_c']['start']
            )

    return best_overall_op, {}