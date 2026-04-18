from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def bottleneck_aware_spatio_temporal_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Bottleneck-Aware Spatio-Temporal (BAST) Heuristic.
    
    This heuristic focuses on identifying tasks that are hardest to satisfy (bottlenecks)
    based on tugboat availability and spatial constraints.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Pre-process Current State
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    tug_states = []
    base_usage = {b: 0 for b in range(-1, -len(base_capacity) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        fuel_used, current_time, last_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel
                t_travel = time_matrix.get(f"{prev}_{tid}", 0.0)
                fuel_used += t_travel * tug_beta[k] * tug_hp[k]
                # Service
                s_start = task_start_times[tid]
                s_dur = task_service_time[tid - 1]
                fuel_used += s_dur * tug_alpha[k] * tug_hp[k]
                current_time = s_start + s_dur
                prev = str(tid)
            last_node = prev
            
        tug_states.append({
            'id': k, 'node': last_node, 'time': current_time, 
            'fuel_left': tug_fuel_cap[k] - fuel_used, 
            'hp': tug_hp[k], 'base': b_id, 'is_at_base': not routes[k]
        })

    # 3. Evaluate Task Difficulty and Build Candidate Proposals
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        hp_req = task_min_hp[t_idx]
        
        feasible_tugs_for_task = []
        for tug in tug_states:
            k = tug['id']
            # Base capacity constraint check
            if tug['is_at_base'] and base_usage[tug['base']] >= base_capacity[abs(tug['base']) - 1]:
                continue
            
            # Reachability check
            reach_key = f"{tug['node']}_{tid}"
            if reach_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[reach_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Return to home base check
            ret_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            # Fuel check (Travel to task + Service + Return to base)
            fuel_needed = (time_matrix[reach_key] * tug_beta[k] * tug['hp']) + \
                          (task_service_time[t_idx] * tug_alpha[k] * tug['hp']) + \
                          (time_matrix[ret_key] * tug_beta[k] * tug['hp'])
            
            if fuel_needed <= tug['fuel_left']:
                feasible_tugs_for_task.append({
                    'id': k, 'arrival': arr_time, 'hp': tug['hp'], 
                    'travel_cost': time_matrix[reach_key], 'return_dist': time_matrix[ret_key]
                })
        
        if not feasible_tugs_for_task:
            continue

        # Sort by arrival time primarily, then by return distance to favor "natural" routes
        feasible_tugs_for_task.sort(key=lambda x: (x['arrival'], x['return_dist']))
        
        # Collaborative Coalition Search
        best_coalition = None
        min_score = float('inf')
        
        # Consider a limited window of the most promising tugs to keep it efficient
        potential_pool = feasible_tugs_for_task[:min(len(feasible_tugs_for_task), 10)]
        max_v = min(len(potential_pool), task_max_tugs[t_idx])
        
        for r in range(1, max_v + 1):
            for combo in combinations(potential_pool, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_req: continue
                
                start_time = max(max(c['arrival'] for c in combo), task_tw_lower[t_idx])
                if start_time > task_tw_upper[t_idx]: continue
                
                # Check return horizon for all
                if any(start_time + task_service_time[t_idx] + c['return_dist'] > planning_horizon for c in combo):
                    continue
                
                # Scoring the coalition:
                # 1. Total travel time (efficiency)
                # 2. Waiting time (synchronization)
                # 3. HP Efficiency (don't waste a 5000HP tug on a 1000HP task if not needed)
                travel_sum = sum(c['travel_cost'] for c in combo)
                sync_delay = sum(start_time - c['arrival'] for c in combo)
                hp_waste = total_hp - hp_req
                
                coalition_score = (travel_sum * 1.5) + (sync_delay * 2.0) + (hp_waste * 0.05)
                
                if coalition_score < min_score:
                    min_score = coalition_score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': start_time, 'raw_score': coalition_score}
        
        if best_coalition:
            # Calculate Task Global Priority
            # 1. Scarcity: tasks with fewer feasible tugs are more important
            scarcity_factor = 1.0 / (len(feasible_tugs_for_task) + 0.1)
            # 2. Time Window Tightness
            window_tightness = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.5)
            # 3. HP Difficulty
            hp_difficulty = hp_req / (sum(tug_hp) / num_tugboats)
            
            global_priority = (scarcity_factor * 50.0) + (window_tightness * 10.0) + (hp_difficulty * 5.0) - (best_coalition['raw_score'] * 0.1)
            
            task_candidates.append({
                'priority': global_priority,
                'op': AppendTaskOperator(best_coalition['tugs'], tid, best_coalition['start'])
            })

    # 4. Select the best proposal based on global priority
    if not task_candidates:
        return None, {}
    
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], {}