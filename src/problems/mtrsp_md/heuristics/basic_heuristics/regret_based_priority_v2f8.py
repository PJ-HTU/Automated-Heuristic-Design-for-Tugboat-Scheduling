from src.problems.mtrsp_md.components import *
import math

def regret_based_priority_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Collaborative Regret Heuristic.
    Focuses on ensuring feasibility across fuel, base capacity, and time windows.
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

    # 2. Identify Uncompleted Tasks
    uncompleted_ids = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted_ids:
        return None, {}

    # 3. Pre-calculate Base Usage (Strict Constraint C7/C8)
    # base_id is negative (-1, -2...), index is 0-based
    base_counts = {} 
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if routes[k]:
            base_counts[b_id] = base_counts.get(b_id, 0) + 1

    # 4. Helper to validate a specific tugboat for a specific task
    def check_tug_feasibility(k, tid):
        t_idx = tid - 1
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        # Base Capacity Check: If tugboat is not yet used, check if base can dispatch more
        if not routes[k]:
            if base_counts.get(b_id, 0) >= base_caps[b_idx]:
                return False, None, 0

        # Simulate current route to find current time, fuel, and position
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(b_id)
        
        for r_tid in routes[k]:
            move_key = f"{curr_node}_{r_tid}"
            if move_key not in time_matrix: return False, None, 0
            
            # Travel to task
            t_travel = time_matrix[move_key]
            curr_fuel += t_travel * tug_betas[k] * tug_hp[k]
            
            # Start task (use existing start time for consistency)
            start_t = task_start_times[r_tid]
            curr_time = start_t + task_durations[r_tid-1]
            
            # Service fuel
            curr_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k]
            curr_node = str(r_tid)

        # Evaluate move to NEW task (tid)
        reach_key = f"{curr_node}_{tid}"
        if reach_key not in time_matrix: return False, None, 0
        
        arr_time = curr_time + time_matrix[reach_key]
        start_time = max(arr_time, task_tw_lower[t_idx])
        
        # Time Window and Horizon Check
        if start_time > task_tw_upper[t_idx]: return False, None, 0
        
        # Return to base check (Crucial for feasibility)
        dest_node = str(num_tasks + abs(b_id))
        return_key = f"{tid}_{dest_node}"
        if return_key not in time_matrix: return False, None, 0
        
        end_time = start_time + task_durations[t_idx]
        return_time = end_time + time_matrix[return_key]
        if return_time > horizon: return False, None, 0
        
        # Fuel Check (C14)
        trip_fuel = (time_matrix[reach_key] * tug_betas[k] * tug_hp[k]) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                    (time_matrix[return_key] * tug_betas[k] * tug_hp[k])
        
        if curr_fuel + trip_fuel > tug_fuel_cap[k]: return False, None, 0
        
        return True, start_time, trip_fuel

    # 5. Evaluate Regret for Candidates
    task_candidates = []
    # Search uncompleted tasks, prioritizing by deadline to keep it efficient
    search_list = sorted(uncompleted_ids, key=lambda x: task_tw_upper[x-1])[:30]

    for tid in search_list:
        t_idx = tid - 1
        feasible_tugs = []
        for k in range(num_tugboats):
            is_ok, s_time, f_cost = check_tug_feasibility(k, tid)
            if is_ok:
                feasible_tugs.append({'k': k, 'start': s_time, 'cost': f_cost, 'hp': tug_hp[k]})
        
        if not feasible_tugs: continue
        
        # Find best coalition (Greedy: earliest start, then lowest fuel)
        feasible_tugs.sort(key=lambda x: (x['start'], x['cost']))
        
        coalition = []
        current_hp = 0.0
        for ft in feasible_tugs:
            coalition.append(ft)
            current_hp += ft['hp']
            if current_hp >= task_hp_req[t_idx] and len(coalition) <= task_max_vessels[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx] or len(coalition) > task_max_vessels[t_idx]:
            continue
            
        # Calculate scores
        best_start = max(c['start'] for c in coalition)
        total_cost = sum(c['cost'] for c in coalition)
        
        # Heuristic score: High regret (bottleneck) and High urgency (tight window)
        # We use a simplified regret: if we don't take the best tugs, how much worse is the next available?
        regret_val = 0
        if len(feasible_tugs) > len(coalition):
            regret_val = feasible_tugs[len(coalition)]['start'] - coalition[0]['start']
            
        urgency = 1.0 / (task_tw_upper[t_idx] - best_start + 0.01)
        score = (regret_val * 10.0) + (urgency * 100.0) - (total_cost * 0.001)

        task_candidates.append({
            'op': AppendTaskOperator([c['k'] for c in coalition], tid, best_start),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # 6. Return the best feasible operator
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}