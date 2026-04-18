from src.problems.mtrsp_md.components import *
import math

def bottleneck_aware_coalition_f2k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Base Bottleneck-Aware Coalition Heuristic (MBA-CH).
    
    This heuristic focuses on:
    1. Identifying bottleneck tasks based on HP requirements and temporal overlap.
    2. Minimizing 'Base Displacement' to maintain geographic coverage.
    3. Strategic coalition building to preserve high-capacity tugboats.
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

    EPS = 1e-5

    # 2. Track System State
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    base_usage = {b_id: 0 for b_id in set(tug_base_map)}
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in sol.routes[k]:
                t_idx = tid - 1
                curr_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_beta[k] * tug_hp[k]
                curr_fuel += task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
                curr_time = sol.task_start_times[tid] + task_durations[t_idx]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'base': home_base, 'hp': tug_hp[k]
        })

    # 3. Analyze Task Bottlenecks (Temporal Competition)
    task_competition = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check overlap of time windows
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                count += 1
        task_competition[t1] = count

    # 4. Evaluation Loop
    proposals = []
    for tid in uncompleted:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        
        # Filter and Score Tugboats for this specific task
        candidates = []
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Check
            if tug['time'] < EPS and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability
            tk_travel = f"{tug['node']}_{tid}"
            if tk_travel not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_travel]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + EPS: continue
            
            # Return Feasibility
            dest_node = num_tasks + abs(tug['base'])
            tk_return = f"{tid}_{dest_node}"
            if tk_return not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            if finish_time + time_matrix[tk_return] > horizon + EPS: continue
            
            # Fuel Check
            fuel_req = (time_matrix[tk_travel] * tug_beta[k] * tug_hp[k] +
                        task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                        time_matrix[tk_return] * tug_beta[k] * tug_hp[k])
            if tug['fuel'] + fuel_req > tug_fuel_cap[k] + EPS: continue
            
            # Scoring Tugboat-Task Fit
            # 1. Idle time minimization
            wait_time = start_time - tug['time']
            # 2. Base Displacement (Distance from home base return)
            dist_home = time_matrix[tk_return]
            
            # Tug Score: Low is better
            t_score = wait_time * 1.0 + dist_home * 2.0
            candidates.append({'id': k, 'hp': tug['hp'], 'start': start_time, 'score': t_score})

        if not candidates: continue
        
        # Build Coalition: Prioritize tugs with best individual fit
        candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        max_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_start = max(max_start, cand['start'])
            
            if current_hp >= req_hp - EPS:
                if len(selected_tugs) <= task_max_k[t_idx]:
                    # Task Global Score: High is better
                    # Urgency + Competition + HP Difficulty - (Avg Tug Score)
                    urgency = (horizon - task_tw_upper[t_idx]) / horizon
                    comp_factor = task_competition[tid] / max(len(uncompleted), 1)
                    hp_difficulty = req_hp / (sum(tug_hp)/num_tugboats)
                    
                    avg_tug_score = sum(c['score'] for c in candidates if c['id'] in selected_tugs) / len(selected_tugs)
                    
                    global_score = (urgency * 5.0) + (comp_factor * 2.0) + (hp_difficulty * 1.5) - (avg_tug_score / horizon)
                    
                    proposals.append({
                        'op': AppendTaskOperator(selected_tugs, tid, max_start),
                        'score': global_score
                    })
                break
            if len(selected_tugs) >= task_max_k[t_idx]:
                break

    if not proposals:
        return None, {}

    # 5. Return best proposal
    proposals.sort(key=lambda x: x['score'], reverse=True)
    return proposals[0]['op'], {}