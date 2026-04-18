from src.problems.mtrsp_md.components import *
import math

def regret_insertion_feasible_v9l2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-Based Insertion Heuristic with strict feasibility validation.
    Ensures time, fuel, and base capacity constraints are met for all coalition members.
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

    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, algorithm_data

    # 2. Track Base Usage
    base_usage = {}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if routes[k]:
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    def validate_route_feasibility(k, route, new_task_id, pos, proposed_start_time):
        """
        Validates if inserting new_task_id into tugboat k's route at pos is feasible.
        Returns (is_feasible, total_fuel_cost, actual_arrival_time).
        """
        temp_route = list(route)
        temp_route.insert(pos, new_task_id)
        
        b_id = tug_bases[k]
        hp = tug_hp[k]
        curr_time = 0.0
        total_fuel = 0.0
        prev_node = str(b_id)
        
        # We must respect existing start times for other tasks, 
        # but the new task's start time is synchronized across the coalition.
        for i, tid in enumerate(temp_route):
            t_idx = tid - 1
            # Transit to task
            move_key = f"{prev_node}_{tid}"
            if move_key not in time_matrix: return False, 0, 0
            
            arr_time = curr_time + time_matrix[move_key]
            
            if tid == new_task_id:
                # Synchronized start time check
                if arr_time > proposed_start_time: return False, 0, 0
                actual_start = proposed_start_time
            else:
                # Existing task start time must be maintained
                actual_start = task_start_times[tid]
                if arr_time > actual_start: return False, 0, 0
            
            # Time Window check
            if actual_start < task_tw_lower[t_idx] or actual_start > task_tw_upper[t_idx]:
                return False, 0, 0
            
            # Fuel: Transit + Service
            total_fuel += time_matrix[move_key] * tug_betas[k] * hp
            total_fuel += task_durations[t_idx] * tug_alphas[k] * hp
            
            curr_time = actual_start + task_durations[t_idx]
            prev_node = str(tid)
            
        # Return to base
        base_dest = num_tasks + abs(b_id)
        ret_key = f"{prev_node}_{base_dest}"
        if ret_key not in time_matrix: return False, 0, 0
        
        total_fuel += time_matrix[ret_key] * tug_betas[k] * hp
        curr_time += time_matrix[ret_key]
        
        if curr_time > horizon or total_fuel > tug_fuel_cap[k]:
            return False, 0, 0
            
        return True, total_fuel, (0.0 if pos == 0 else 0.0) # arrival time logic simplified

    # 3. Evaluate Tasks
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        possible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            # Base capacity check for new routes
            if not routes[k] and base_usage.get(b_id, 0) >= base_caps[abs(b_id)-1]:
                continue
            
            best_k_cost = float('inf')
            best_k_pos = -1
            best_k_start = -1
            
            for p in range(len(routes[k]) + 1):
                # Calculate earliest possible arrival for this tug at this position
                prev_node = str(b_id) if p == 0 else str(routes[k][p-1])
                prev_finish = 0.0 if p == 0 else (task_start_times[routes[k][p-1]] + task_durations[routes[k][p-1]-1])
                
                arr_key = f"{prev_node}_{tid}"
                if arr_key not in time_matrix: continue
                earliest_arr = prev_finish + time_matrix[arr_key]
                earliest_start = max(earliest_arr, task_tw_lower[t_idx])
                
                if earliest_start > task_tw_upper[t_idx]: continue
                
                # Preliminary check: Can this tug even reach the task in time?
                is_f, cost, _ = validate_route_feasibility(k, routes[k], tid, p, earliest_start)
                if is_f:
                    if cost < best_k_cost:
                        best_k_cost = cost
                        best_k_pos = p
                        best_k_start = earliest_start
            
            if best_k_pos != -1:
                possible_tugs.append({'k': k, 'pos': best_k_pos, 'start': best_k_start, 'hp': tug_hp[k], 'cost': best_k_cost})
        
        if not possible_tugs: continue
        
        # Try to form the best coalition
        # Sort by cost per HP to be efficient
        possible_tugs.sort(key=lambda x: x['cost'] / x['hp'])
        
        coalitions = []
        for i in range(len(possible_tugs)):
            selected = []
            cur_hp = 0.0
            for j in range(i, len(possible_tugs)):
                cand = possible_tugs[j]
                selected.append(cand)
                cur_hp += cand['hp']
                
                if cur_hp >= task_hp_req[t_idx]:
                    if len(selected) <= task_max_vessels[t_idx]:
                        # Synchronize start time to the latest arrival among selected tugs
                        sync_start = max(s['start'] for s in selected)
                        # Re-verify all selected tugs with the synchronized start time
                        valid_coalition = True
                        total_c_cost = 0
                        for s in selected:
                            ok, c, _ = validate_route_feasibility(s['k'], routes[s['k']], tid, s['pos'], sync_start)
                            if not ok:
                                valid_coalition = False
                                break
                            total_c_cost += c
                        
                        if valid_coalition:
                            coalitions.append({
                                'tugs': [s['k'] for s in selected],
                                'positions': [s['pos'] for s in selected],
                                'start': sync_start,
                                'cost': total_c_cost
                            })
                    break
            if len(coalitions) > 3: break
            
        if coalitions:
            coalitions.sort(key=lambda x: x['cost'])
            regret = (coalitions[1]['cost'] - coalitions[0]['cost']) if len(coalitions) > 1 else (1000.0 / len(coalitions[0]['tugs']))
            task_candidates.append({'tid': tid, 'regret': regret, 'data': coalitions[0]})

    if not task_candidates:
        return None, algorithm_data

    # 4. Execute highest regret insertion
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best = task_candidates[0]
    
    return InsertTaskOperator(
        tugboat_ids=best['data']['tugs'],
        task_id=best['tid'],
        positions=best['data']['positions'],
        start_time=best['data']['start']
    ), algorithm_data