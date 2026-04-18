from src.problems.mtrsp_md.components import *
import math

def spatial_temporal_regret_v4m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved Spatial-Temporal Regret Heuristic (STRH) - Version v4m2.
    Focuses on strict feasibility for collaborative tasks and accurate fuel tracking.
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
    # Base capacity is defined by the number of tugboats that depart from it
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
                # Transit to task
                t_key = f"{prev}_{tid}"
                transit_time = time_matrix.get(t_key, 0.0)
                c_fuel += transit_time * tug_beta[k] * tug_hp[k]
                
                # Service at task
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

    # 3. Evaluate Task-Coalition Options
    task_proposals = []
    
    for tid in uncompleted_tasks:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for state in tug_current_states:
            k = state['k']
            # C7: Base Departure Capacity
            if not routes[k] and base_usage[state['base_id']] >= base_cap[state['base_idx']]:
                continue
            
            # Time Propagation
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[travel_key]
            # Earliest this specific tugboat can start
            earliest_k_start = max(arr_time, task_tw_lower[t_idx])
            
            if earliest_k_start > task_tw_upper[t_idx]: continue
            
            # Return path check (C4/C11/C14)
            base_dest = num_tasks + abs(state['base_id'])
            ret_key = f"{tid}_{base_dest}"
            if ret_key not in time_matrix: continue
            
            # Calculate potential fuel for this tug (Transit + Service + Return)
            # Note: We must check if the tug can return to base AFTER this task
            f_service = task_service_time[t_idx] * tug_alpha[k] * state['hp']
            f_transit = time_matrix[travel_key] * tug_beta[k] * state['hp']
            f_return = time_matrix[ret_key] * tug_beta[k] * state['hp']
            
            if state['fuel'] + f_transit + f_service + f_return > tug_fuel_cap[k]:
                continue
                
            feasible_tugs_for_task.append({
                'k': k, 
                'earliest_start': earliest_k_start,
                'cost': f_transit + f_service, # Incremental cost
                'hp': state['hp'],
                'f_return': f_return,
                't_return': time_matrix[ret_key]
            })
            
        if not feasible_tugs_for_task: continue
        
        # Sort by cost (efficiency)
        feasible_tugs_for_task.sort(key=lambda x: x['cost'])
        
        # Build coalition
        coalition = []
        needed_hp = task_min_hp[t_idx]
        current_hp = 0.0
        
        for ft in feasible_tugs_for_task:
            coalition.append(ft)
            current_hp += ft['hp']
            if current_hp >= needed_hp or len(coalition) >= task_max_tugs[t_idx]:
                break
        
        # Validate Coalition Feasibility
        if current_hp >= needed_hp and len(coalition) <= task_max_tugs[t_idx]:
            # All tugs in coalition must start at the same time (tau_s)
            # tau_s = max of all earliest starts
            actual_start_time = max(c['earliest_start'] for c in coalition)
            
            # Re-verify tau_s against time window and planning horizon for ALL
            is_coalition_valid = True
            if actual_start_time > task_tw_upper[t_idx]:
                is_coalition_valid = False
            else:
                for c in coalition:
                    finish_time = actual_start_time + task_service_time[t_idx]
                    if finish_time + c['t_return'] > planning_horizon:
                        is_coalition_valid = False
                        break
            
            if is_coalition_valid:
                # Calculate Regret/Priority Score
                # Priority to tasks with narrow windows and high resource demand
                slack = task_tw_upper[t_idx] - actual_start_time
                total_coalition_cost = sum(c['cost'] for c in coalition)
                
                # Score: lower slack and lower cost increase priority
                score = (100.0 / (slack + 0.1)) + (1000.0 / (total_coalition_cost + 1.0))
                
                task_proposals.append({
                    'task_id': tid,
                    'tugs': [c['k'] for c in coalition],
                    'start': actual_start_time,
                    'score': score
                })

    if not task_proposals:
        return None, {}

    # Sort proposals by score descending
    task_proposals.sort(key=lambda x: x['score'], reverse=True)
    best = task_proposals[0]
    
    return AppendTaskOperator(
        tugboat_ids=best['tugs'],
        task_id=best['task_id'],
        start_time=best['start']
    ), {}