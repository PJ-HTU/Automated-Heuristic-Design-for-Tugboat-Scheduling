from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatial_temporal_regret_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatial-Temporal Regret Heuristic (STRH) - Version v2k9
    
    This heuristic utilizes a regret-based insertion logic combined with 
    spatial affinity scores to optimize base utilization and fuel efficiency.
    """
    
    # 1. Data Extraction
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
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. State Reconstruction
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted_tasks:
        return None, {}

    tug_current_states = []
    base_usage = {b: 0 for b in range(-1, -len(base_cap) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_base[k]
        b_idx = abs(b_id) - 1
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel
                t_key = f"{prev}_{tid}"
                dist = time_matrix.get(t_key, 0.0)
                c_fuel += dist * tug_beta[k] * tug_hp[k]
                # Service
                s_start = task_start_times[tid]
                dur = task_service_time[tid-1]
                c_fuel += dur * tug_alpha[k] * tug_hp[k]
                c_time = s_start + dur
                prev = str(tid)
            c_node = prev
            
        tug_current_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'base_id': b_id, 'base_idx': b_idx, 'hp': tug_hp[k]
        })

    # 3. Evaluate Task-Coalition Options with Regret Calculation
    task_proposals = []
    
    for tid in uncompleted_tasks:
        t_idx = tid - 1
        # Identify all feasible tugs for this task
        feasible_tugs = []
        for state in tug_current_states:
            k = state['k']
            # Base Capacity check
            if not routes[k] and base_usage[state['base_id']] >= base_cap[state['base_idx']]:
                continue
            
            # Reachability
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            arr_time = state['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path
            base_dest = num_tasks + abs(state['base_id'])
            ret_key = f"{tid}_{base_dest}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + task_service_time[t_idx]
            if finish_time + time_matrix[ret_key] > planning_horizon: continue
            
            # Fuel
            f_trip = (time_matrix[travel_key] * tug_beta[k] * state['hp']) + \
                     (task_service_time[t_idx] * tug_alpha[k] * state['hp']) + \
                     (time_matrix[ret_key] * tug_beta[k] * state['hp'])
            
            if state['fuel'] + f_trip > tug_fuel_cap[k]: continue
            
            # Score this tug for this task: Fuel cost + spatial penalty
            # Spatial penalty: how far is the task from the tug's home base?
            spatial_score = time_matrix[ret_key] * tug_beta[k] * state['hp']
            feasible_tugs.append({'k': k, 'cost': f_trip + 0.5 * spatial_score, 'start': start_time, 'hp': state['hp']})
            
        if not feasible_tugs: continue
        
        # Sort tugs by their specific cost for this task
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        # Find best coalition for this task
        best_coalition = []
        c_hp = 0.0
        c_start = 0.0
        c_cost = 0.0
        
        for ft in feasible_tugs:
            best_coalition.append(ft['k'])
            c_hp += ft['hp']
            c_start = max(c_start, ft['start'])
            c_cost += ft['cost']
            if c_hp >= task_min_hp[t_idx] or len(best_coalition) >= task_max_tugs[t_idx]:
                break
        
        if c_hp >= task_min_hp[t_idx] and len(best_coalition) <= task_max_tugs[t_idx]:
            # Simple Regret: Difference between this task's best cost and its deadline urgency
            urgency = (task_tw_upper[t_idx] - c_start) / (planning_horizon + 1e-6)
            # We want high regret/low slack tasks first
            proposal_score = (1.0 / (c_cost + 1e-6)) + (1.0 / (urgency + 0.1))
            task_proposals.append({
                'task_id': tid,
                'tugs': best_coalition,
                'start': c_start,
                'score': proposal_score
            })

    # 4. Return the proposal with the highest combined score
    if not task_proposals:
        return None, {}

    task_proposals.sort(key=lambda x: x['score'], reverse=True)
    best = task_proposals[0]
    
    return AppendTaskOperator(
        tugboat_ids=best['tugs'],
        task_id=best['task_id'],
        start_time=best['start']
    ), {}