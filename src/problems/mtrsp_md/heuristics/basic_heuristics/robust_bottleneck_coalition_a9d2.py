from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_coalition_a9d2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Multi-Base Bottleneck-Aware Coalition Heuristic.
    Focuses on rigorous feasibility checking for fuel, time, and base capacity.
    """
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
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
    sol = problem_state['current_solution']

    EPS = 1e-6

    # 2. Track System State Correctly
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    # Calculate current base usage and tugboat states
    base_usage = {} # base_id -> count
    tug_states = []
    
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        base_idx = abs(home_base) - 1
        
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] = base_usage.get(home_base, 0) + 1
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_beta[k] * tug_hp[k]
                # Service
                curr_fuel += task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
                curr_time = sol.task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
        
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'base': home_base, 'hp': tug_hp[k],
            'base_idx': base_idx
        })

    # 3. Analyze Task Competition (Bottlenecks)
    task_scores = {}
    for tid in uncompleted:
        t_idx = tid - 1
        overlap_count = 0
        for other_tid in uncompleted:
            if tid == other_tid: continue
            o_idx = other_tid - 1
            if max(task_tw_lower[t_idx], task_tw_lower[o_idx]) <= min(task_tw_upper[t_idx], task_tw_upper[o_idx]):
                overlap_count += 1
        # Score: HP requirement * Overlap (prioritize hard, high-demand tasks)
        task_scores[tid] = (task_min_hp[t_idx] / 1000.0) * (1 + overlap_count)

    # 4. Find Best Feasible Task Assignment
    best_op = None
    best_global_score = -float('inf')

    # Sort tasks by bottleneck score
    sorted_uncompleted = sorted(uncompleted, key=lambda x: task_scores[x], reverse=True)

    for tid in sorted_uncompleted:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_k[t_idx]
        
        candidates = []
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if not yet dispatched, check if base has room
            if len(sol.routes[k]) == 0:
                if base_usage.get(tug['base'], 0) >= base_caps[tug['base_idx']]:
                    continue

            # Reachability: Current Node -> Task Start
            to_task_key = f"{tug['node']}_{tid}"
            if to_task_key not in time_matrix: continue
            
            travel_to_time = time_matrix[to_task_key]
            earliest_start = max(tug['time'] + travel_to_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx] + EPS:
                continue
            
            # Reachability: Task End -> Home Base Destination
            dest_node = num_tasks + abs(tug['base'])
            from_task_key = f"{tid}_{dest_node}"
            if from_task_key not in time_matrix: continue
            
            travel_back_time = time_matrix[from_task_key]
            finish_time = earliest_start + task_durations[t_idx]
            
            if finish_time + travel_back_time > horizon + EPS:
                continue
                
            # Fuel check: Current Fuel + Travel To + Service + Travel Back
            fuel_to = travel_to_time * tug_beta[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_back = travel_back_time * tug_beta[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_to + fuel_service + fuel_back > tug_fuel_cap[k] + EPS:
                continue

            # Scoring candidate tugboat: prefer low idle time and high HP efficiency
            idle_time = earliest_start - tug['time']
            score = (idle_time * 1.5) + (travel_to_time * 1.0)
            candidates.append({'id': k, 'earliest_start': earliest_start, 'score': score, 'hp': tug['hp']})

        if not candidates:
            continue

        # Try to form a coalition
        candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        max_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_start_time = max(max_start_time, cand['earliest_start'])
            
            if current_hp >= req_hp - EPS:
                if len(selected_tugs) <= max_k:
                    # Final feasibility check: All tugs must be able to start at max_start_time
                    valid_coalition = True
                    for s_id in selected_tugs:
                        s_tug = tug_states[s_id]
                        dest_n = num_tasks + abs(s_tug['base'])
                        if max_start_time + task_durations[t_idx] + time_matrix[f"{tid}_{dest_n}"] > horizon + EPS:
                            valid_coalition = False
                            break
                    
                    if valid_coalition:
                        # Calculate a heuristic score for this task assignment
                        # Priority: High bottleneck score, low start time
                        g_score = task_scores[tid] * 10.0 - (max_start_time / horizon)
                        if g_score > best_global_score:
                            best_global_score = g_score
                            best_op = AppendTaskOperator(selected_tugs, tid, max_start_time)
                break
            
            if len(selected_tugs) >= max_k:
                break

    return best_op, {}