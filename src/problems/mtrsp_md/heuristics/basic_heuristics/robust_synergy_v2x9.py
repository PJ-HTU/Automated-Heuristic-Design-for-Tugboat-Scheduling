from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_synergy_v2x9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Temporal-Spatial Synergy (RTSS) - Version v2x9
    Fixes feasibility by implementing strict state reconstruction and 
    mandatory 'return-to-base' validation for all fleet members.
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

    # 3. Precise Tugboat State Reconstruction
    tug_states = []
    base_usage = {} # Track how many tugs from each base are already active
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) # Base identifier (1-indexed)
        base_usage[b_idx] = base_usage.get(b_idx, 0)
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                leg_key = f"{prev}_{tid}"
                c_fuel += time_matrix.get(leg_key, 0.0) * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Time update (use actual start time from solution)
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 4. Scoring Logic
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (Time Window end)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:12]: # Search depth limit for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            
            # Constraint: Base Capacity (only if tug is starting its first task)
            if not tug['is_active']:
                if base_usage[tug['b_idx']] >= base_caps[tug['b_idx'] - 1]:
                    continue
            
            # Constraint: Time Window & Reachability
            move_key = f"{tug['node']}_{tid}"
            if move_key not in time_matrix: continue
            
            arrival_time = tug['time'] + time_matrix[move_key]
            if arrival_time > task_tw_upper[t_idx]: continue
            
            # Constraint: Return Home (Mandatory for feasibility)
            dest_node = num_tasks + abs(tug['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            finish_time = earliest_start + task_durations[t_idx]
            return_time = finish_time + time_matrix[return_key]
            
            if return_time > horizon: continue
            
            # Constraint: Fuel Capacity
            fuel_to_task = time_matrix[move_key] * tug_betas[k] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            fuel_back = time_matrix[return_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_back > tug_fuel_cap[k]:
                continue
            
            # Heuristic: Calculate reachability to other uncompleted tasks
            reach = 0
            for other_id in uncompleted:
                if other_id == tid: continue
                next_key = f"{tid}_{other_id}"
                if next_key in time_matrix:
                    if finish_time + time_matrix[next_key] <= task_tw_upper[other_id-1]:
                        reach += 1
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arrival': arrival_time, 
                'reach': reach, 'cost': fuel_to_task + fuel_service,
                'is_new': not tug['is_active'], 'b_idx': tug['b_idx']
            })

        if not feasible_tugs: continue

        # 5. Coalition Formation (Multi-tug tasks)
        feasible_tugs.sort(key=lambda x: (-x['reach'], x['cost']))
        
        # Try different coalition sizes
        max_c_size = min(len(feasible_tugs), task_max_vessels[t_idx], 6)
        for r in range(1, max_c_size + 1):
            for combo in combinations(feasible_tugs[:8], r):
                # Check Horsepower
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                # Check Base Capacity for the WHOLE coalition
                new_tugs_by_base = {}
                valid_bases = True
                for c in combo:
                    if c['is_new']:
                        new_tugs_by_base[c['b_idx']] = new_tugs_by_base.get(c['b_idx'], 0) + 1
                
                for b_idx, count in new_tugs_by_base.items():
                    if base_usage[b_idx] + count > base_caps[b_idx - 1]:
                        valid_bases = False
                        break
                if not valid_bases: continue

                # Calculate synchronized start
                sync_start = max(max(c['arrival'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Score: Focus on reachability, urgency, and minimizing start delay
                total_reach = sum(c['reach'] for c in combo)
                urgency = (horizon - task_tw_upper[t_idx]) / horizon
                score = (total_reach * 150.0) + (urgency * 1000.0) - (sync_start * 5.0)
                
                if score > max_score:
                    max_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[c['id'] for c in combo],
                        task_id=tid,
                        start_time=sync_start
                    )

    return best_op, {}