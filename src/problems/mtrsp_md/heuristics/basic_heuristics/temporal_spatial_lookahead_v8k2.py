from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_spatial_lookahead_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Lookahead (TSL) Heuristic.
    Synthesizes bottleneck awareness with a collaborative efficiency index (CEI)
    to preserve high-capacity resources for future high-demand tasks.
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

    # 2. Identify Uncompleted Tasks and Calculate Temporal Pressure
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # Calculate local density: how many tasks overlap with this task's window
    task_density = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if not (task_tw_upper[t1-1] < task_tw_lower[t2-1] or task_tw_lower[t1-1] > task_tw_upper[t2-1]):
                count += 1
        task_density[t1] = count

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Task Candidates with Collaborative Efficiency Index (CEI)
    best_op = None
    max_composite_score = -float('inf')
    
    # Sort uncompleted by slack and density
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1] - task_tw_lower[x-1]) / (task_density[x] + 1))
    
    for tid in uncompleted[:15]: # Look at the top 15 most "pressured" tasks
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # Check base departure capacity
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Connectivity and Timing
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return Feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_trip <= tug['cap']:
                feasible_pool.append({
                    'id': k, 'arr': arr_time, 'hp': tug['hp'], 'f_cost': f_trip
                })

        if not feasible_pool: continue

        # Find the most efficient coalition
        # Efficiency = meets HP req with minimal "over-kill" and minimal time delay
        best_coalition = None
        best_c_score = -float('inf')
        
        max_r = min(len(feasible_pool), task_max_vessels[t_idx])
        feasible_pool.sort(key=lambda x: x['arr'])
        
        for r in range(1, max_r + 1):
            # Focus search on tugs arriving earliest
            for combo in combinations(feasible_pool[:7], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return horizon for all members
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue

                # CEI: Ratio of required HP to provided HP (higher is better, max 1.0)
                cei = task_hp_req[t_idx] / total_hp if total_hp > 0 else 1.0
                
                # Time waste: difference between sync_start and earliest possible arrival
                time_waste = sum(sync_start - c['arr'] for c in combo)
                
                # Fuel consumption
                total_f = sum(c['f_cost'] for c in combo)
                
                # Coalition Score (Balance efficiency, fuel, and time)
                c_score = (cei * 5.0) - (time_waste * 0.5) - (total_f * 0.0001)
                
                if c_score > best_c_score:
                    best_c_score = c_score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}

        if best_coalition:
            # 5. Global Selection Scoring
            # Urgency: Close to deadline
            urgency = 1.0 - ((task_tw_upper[t_idx] - best_coalition['start']) / horizon)
            
            # Density: High overlap with other uncompleted tasks
            density_factor = task_density[tid] / len(uncompleted)
            
            # Base Balance: Penalize using tugs from bases with high usage
            balance_penalty = 0.0
            for k in best_coalition['tugs']:
                if not routes[k]:
                    b_idx = abs(tug_bases[k]) - 1
                    balance_penalty += (base_usage[b_idx] + 1) / base_caps[b_idx]

            # Final composite score
            # Priority: Density (Lookahead) > Urgency > Coalition Efficiency - Base Balance
            composite_score = (8.0 * density_factor) + (6.0 * urgency) + (2.0 * best_c_score) - (1.5 * balance_penalty)
            
            if composite_score > max_composite_score:
                max_composite_score = composite_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}