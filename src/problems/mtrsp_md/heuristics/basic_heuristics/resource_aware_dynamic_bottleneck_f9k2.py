from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def resource_aware_dynamic_bottleneck_f9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Resource-Aware Dynamic Bottleneck (RADB) Heuristic.
    
    Strategy:
    1. Identifies temporal bottlenecks by calculating task overlap density.
    2. Uses a 'Power-to-Fuel Efficiency' metric for coalition selection.
    3. Balances base departure loads to prevent early resource exhaustion at specific bases.
    4. Incorporates 'Return-Home' fuel preservation logic.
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

    # 2. Identify Uncompleted Tasks and Calculate Overlap Density (Bottlenecks)
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    task_overlap = {t: 0 for t in uncompleted}
    for t1 in uncompleted:
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check if time windows overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                task_overlap[t1] += 1

    # 3. Assess Tugboat States and Base Loads
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_load[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Transit + Service fuel
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort uncompleted tasks by a mix of overlap density and urgency
    uncompleted.sort(key=lambda t: (task_overlap[t], -task_tw_upper[t-1]), reverse=True)

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity constraint
            if not routes[k] and base_load[tug['b_id']] >= base_caps[abs(tug['b_id']) - 1]:
                continue
            
            # Reachability
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return to home base feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            
            ret_time = time_matrix[rk]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            transit_f = time_matrix[tk] * tug_betas[k] * tug['hp']
            service_f = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            return_f = ret_time * tug_betas[k] * tug['hp']
            total_trip_f = transit_f + service_f + return_f
            
            if tug['fuel'] + total_trip_f <= tug['cap']:
                # Efficiency: HP provided per unit of fuel for the current leg
                efficiency = tug['hp'] / (transit_f + service_f + 0.1)
                feasible_tugs.append({
                    'id': k, 'start': start_time, 'eff': efficiency, 
                    'hp': tug['hp'], 'arr': arr_time, 'return_f': return_f
                })
        
        if not feasible_tugs: continue
        
        # Sort tugs by efficiency primarily
        feasible_tugs.sort(key=lambda x: x['eff'], reverse=True)
        
        # Build best coalition for this task
        best_coalition = None
        # Limit search space for performance
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return constraint for all
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                avg_eff = sum(c['eff'] for c in combo) / len(combo)
                total_return_liability = sum(c['return_f'] for c in combo)
                
                if best_coalition is None or avg_eff > best_coalition['eff']:
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'eff': avg_eff,
                        'return_liability': total_return_liability
                    }
        
        if best_coalition:
            # 5. Global Scoring Logic
            # Bottleneck weight
            bottleneck_score = task_overlap[tid] / max(task_overlap.values() if task_overlap.values() else [1])
            # Urgency weight
            urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
            # Resource Efficiency
            efficiency_score = best_coalition['eff']
            # Base Load Balance Penalty (prefer tugs from under-utilized bases)
            balance_score = 0
            for tk_id in best_coalition['tugs']:
                if not routes[tk_id]:
                    b_id = tug_bases[tk_id]
                    balance_score -= (base_load[b_id] / base_caps[abs(b_id)-1])
            
            # Synthesis of scores
            score = (8.0 * bottleneck_score) + (6.0 * urgency_score) + (2.0 * efficiency_score) + (1.5 * balance_score)
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )
                
        # Early exit if we found a very strong bottleneck candidate
        if max_global_score > 15.0:
            break

    return best_op, {}