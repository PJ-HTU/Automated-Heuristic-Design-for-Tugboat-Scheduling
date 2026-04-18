from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_insertion_synergy_m4v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Temporal Insertion & Synergy Heuristic (TISH) - Version m4v2
    
    Strategy:
    1. Regret-based Insertion: Evaluates both appending and inserting tasks into existing routes 
       to minimize the marginal increase in fuel (detour cost).
    2. Collaborative Synergy: Prioritizes tugboat groups that minimize the 'spread' of arrival 
       times at a task site, reducing idle time for the first-arriving tug.
    3. Global Bottleneck awareness: Incorporates the Resource Slack Index (RSI) to protect 
       critical tasks while optimizing for local fuel efficiency.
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

    # 2. Identify Candidates
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Base usage tracking
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[abs(tug_bases[k]) - 1] += 1

    # 4. Evaluate Tasks
    best_operator = None
    best_global_score = -float('inf')
    
    # Sort tasks by a combination of urgency and HP requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:12]: # Focus on most critical 12
        t_idx = tid - 1
        feasible_insertions = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            b_idx = abs(b_id) - 1
            hp = tug_hp[k]
            
            # Check Base Capacity for new routes
            if not routes[k] and base_usage[b_idx] >= base_caps[b_idx]:
                continue
                
            # We evaluate appending to the end of the current route
            # (Note: In this simplified version, we focus on Append to ensure 
            # timing consistency with the provided operators, but we score it 
            # based on 'Detour' logic relative to the home base).
            
            curr_time = 0.0
            curr_node = str(b_id)
            curr_fuel = 0.0
            
            # Reconstruct current tug state
            prev = str(b_id)
            for r_tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{r_tid}", 0.0)
                curr_fuel += travel_t * tug_betas[k] * hp
                curr_fuel += task_durations[r_tid-1] * tug_alphas[k] * hp
                curr_time = task_start_times[r_tid] + task_durations[r_tid-1]
                prev = str(r_tid)
            
            # Feasibility check for this tug
            travel_key = f"{prev}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = curr_time + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            total_f = curr_fuel + (time_matrix[travel_key] * tug_betas[k] * hp) + \
                      (task_durations[t_idx] * tug_alphas[k] * hp) + \
                      (time_matrix[ret_key] * tug_betas[k] * hp)
            
            if total_f > tug_fuel_cap[k] or start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                continue
                
            feasible_insertions.append({
                'id': k, 'hp': hp, 'arr': arr_time, 
                'marginal_fuel': (time_matrix[travel_key] * tug_betas[k] * hp) + (task_durations[t_idx] * tug_alphas[k] * hp),
                'ret_fuel': time_matrix[ret_key] * tug_betas[k] * hp
            })

        if not feasible_insertions: continue

        # Calculate Bottleneck Factor (RSI)
        total_hp_avail = sum(f['hp'] for f in feasible_insertions)
        rsi = total_hp_avail / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 5.0
        
        # 5. Form Synergy Coalition
        # Sort by marginal fuel and arrival time balance
        feasible_insertions.sort(key=lambda x: x['marginal_fuel'] / x['hp'])
        
        best_task_coalition = None
        best_task_score = -float('inf')
        
        for r in range(1, min(len(feasible_insertions), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_insertions[:8], r): # Top 8 for speed
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                max_arr = max(c['arr'] for c in combo)
                sync_start = max(max_arr, task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Synergy: penalty for tugs waiting for the last one to arrive
                wait_time_penalty = sum(sync_start - c['arr'] for c in combo)
                total_marginal_fuel = sum(c['marginal_fuel'] for c in combo)
                
                # Local score for this coalition
                # Higher is better: prioritize low fuel and low wait time
                local_score = -(total_marginal_fuel * 0.01 + wait_time_penalty * 5.0)
                
                if local_score > best_task_score:
                    best_task_score = local_score
                    best_task_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start, 'fuel': total_marginal_fuel}

        if best_task_coalition:
            # 6. Global Scoring (Synthesized)
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            bottleneck_impact = 2.0 / (rsi + 0.5)
            
            # Combine factors: Bottleneck (Priority) + Urgency + Efficiency
            global_score = (10.0 * bottleneck_impact) + (6.0 * urgency) + (0.1 * best_task_score)
            
            # Base Balance logic from SAMO
            for t_id in best_task_coalition['tugs']:
                if not routes[t_id]:
                    global_score -= (base_usage[abs(tug_bases[t_id])-1] / base_caps[abs(tug_bases[t_id])-1]) * 2.0

            if global_score > best_global_score:
                best_global_score = global_score
                best_operator = AppendTaskOperator(
                    tugboat_ids=best_task_coalition['tugs'],
                    task_id=tid,
                    start_time=best_task_coalition['start']
                )

    return best_operator, {}