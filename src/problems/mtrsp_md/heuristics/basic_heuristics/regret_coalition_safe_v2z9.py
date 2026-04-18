from src.problems.mtrsp_md.components import *
import math

def regret_coalition_safe_v2z9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Base Regret-based Coalition Heuristic with strict feasibility enforcement.
    """
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_k = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    EPS = 1e-6

    # 1. Calculate Current State of Tugboats
    # We must know: current location, current time, and fuel spent including return-to-base
    tug_info = []
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        route = sol.routes[k]
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(home_base)
        
        if route:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in route:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * tug_beta[k] * tug_hp[k]
                # Service
                start_t = sol.task_start_times[tid]
                duration = task_durations[tid-1]
                curr_fuel += duration * tug_alpha[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_info.append({
            'node': curr_node,
            'time': curr_time,
            'fuel_spent_so_far': curr_fuel, # Fuel used for travel + service (excluding return)
            'active': len(route) > 0
        })

    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    task_candidates = []

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for k in range(num_tugboats):
            info = tug_info[k]
            home_base = tug_base_map[k]
            
            # Constraint: Base capacity (only if starting a new tugboat)
            if not info['active'] and base_usage[home_base] >= base_caps[abs(home_base)-1]:
                continue
            
            # Travel check
            travel_key = f"{info['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arrival_time = info['time'] + time_matrix[travel_key]
            if arrival_time > task_tw_upper[t_idx] + EPS: continue
            
            # Return path check (Crucial for feasibility)
            dest_node = num_tasks + abs(home_base)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            # Earliest possible start for this specific tug
            ready_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Fuel check: (Current spent) + (Travel to task) + (Service) + (Return to base)
            fuel_needed = (time_matrix[travel_key] * tug_beta[k] * tug_hp[k] + 
                           task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                           time_matrix[return_key] * tug_beta[k] * tug_hp[k])
            
            if info['fuel_spent_so_far'] + fuel_needed > tug_fuel_cap[k] + EPS:
                continue
                
            # Time check: Must return to base within horizon
            if ready_time + task_durations[t_idx] + time_matrix[return_key] > horizon + EPS:
                continue

            # Efficiency Score (Travel time + fuel cost)
            score = time_matrix[travel_key] * 20.0 + (fuel_needed / 100.0)
            feasible_tugs_for_task.append({
                'id': k, 'ready': ready_time, 'hp': tug_hp[k], 'score': score, 
                'fuel_inc': fuel_needed, 'return_t': time_matrix[return_key]
            })

        if not feasible_tugs_for_task:
            continue

        # Sort tugs by best score
        feasible_tugs_for_task.sort(key=lambda x: x['score'])
        
        # Build Coalitions
        possible_coalitions = []
        # Greedy search for up to 2 coalitions to calculate regret
        for start_idx in range(min(3, len(feasible_tugs_for_task))):
            coalition_ids = []
            total_hp = 0.0
            max_ready = 0.0
            total_score = 0.0
            
            for i in range(start_idx, len(feasible_tugs_for_task)):
                t_data = feasible_tugs_for_task[i]
                coalition_ids.append(t_data['id'])
                total_hp += t_data['hp']
                max_ready = max(max_ready, t_data['ready'])
                total_score += t_data['score']
                
                if total_hp >= task_min_hp[t_idx] - EPS:
                    if len(coalition_ids) <= task_max_k[t_idx]:
                        # Re-verify shared start time for all members
                        valid_co = True
                        for cid in coalition_ids:
                            # Re-check fuel and horizon with the synchronized max_ready
                            c_idx = next(x for x in feasible_tugs_for_task if x['id'] == cid)
                            if max_ready + task_durations[t_idx] + c_idx['return_t'] > horizon + EPS:
                                valid_co = False; break
                        
                        if valid_co:
                            possible_coalitions.append({'ids': coalition_ids, 'start': max_ready, 'score': total_score})
                    break
            if len(possible_coalitions) >= 2: break

        if possible_coalitions:
            best = possible_coalitions[0]
            regret = (possible_coalitions[1]['score'] - best['score']) if len(possible_coalitions) > 1 else 100.0
            
            # Priority: High regret, then low cost
            priority_val = regret * 1.5 - (best['score'] * 0.5)
            
            task_candidates.append({
                'op': AppendTaskOperator(best['ids'], tid, best['start']),
                'priority': priority_val
            })

    if not task_candidates:
        return None, {}

    # Select the best task based on priority
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], {}