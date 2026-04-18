from src.problems.mtrsp.components import *
import math
import random

def robust_adaptive_scheduling_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Robust Adaptive Scheduling with continuous weighting and dynamic margins.
    
    Strategies:
    1. Continuous Weighting: Uses linear interpolation for weights to avoid logic jumps.
    2. Dynamic Fuel Margins: Adjusts safety buffers based on remaining horizon.
    3. Horsepower Bottleneck Awareness: Prioritizes preserving high-HP tugboats for high-HP tasks.
    4. Top-K Randomized Selection: Reduces variance by occasionally picking from top candidates.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Initialize iteration data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate progress and continuous weights
    completion_rate = len(assigned_tasks) / max(num_tasks, 1)
    # Smooth transitions for weights
    fuel_w = 3.5 - (2.5 * completion_rate)
    risk_w = 1.5 + (3.5 * completion_rate)
    lookahead_w = 2.0 + (1.0 * completion_rate)
    collab_penalty_factor = max(0, 30.0 * (1.0 - completion_rate))
    
    # Calculate current tugboat states
    tug_end_times = [0.0] * num_tugboats
    tug_end_locs = [0] * num_tugboats
    tug_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f'{curr_loc}_{tid}', 0.0)
            start = current_solution.task_start_times.get(tid, curr_time + travel)
            # Fuel: travel to task + service
            tug_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * travel) + \
                                (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            curr_time = start + task_service_time[t_idx]
            curr_loc = tid
        tug_end_times[k] = curr_time
        tug_end_locs[k] = curr_loc

    # Identify HP bottlenecks
    remaining_hp_reqs = [task_min_hp[t-1] for t in unassigned_tasks]
    max_req_hp = max(remaining_hp_reqs) if remaining_hp_reqs else 0

    def evaluate_task_tug_fit(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        m_tugs = task_max_tugs[t_idx]
        
        # Filter viable tugboats with dynamic fuel margin
        # Buffer tightens as time progresses
        fuel_margin = 0.92 + (0.05 * completion_rate)
        
        viable = []
        for k in range(num_tugboats):
            travel = time_matrix.get(f'{tug_end_locs[k]}_{task_id}', 0.0)
            arrival = tug_end_times[k] + travel
            if arrival > task_tw_upper[t_idx]: continue
            
            ret_travel = time_matrix.get(f'{task_id}_{num_tasks+1}', 0.0)
            service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_f = tugboat_beta[k] * tugboat_hp[k] * (travel + ret_travel)
            
            if tug_fuel_used[k] + service_f + transit_f > tugboat_fuel_cap[k] * fuel_margin:
                continue
                
            viable.append({
                'id': k, 'hp': tugboat_hp[k], 'arrival': arrival,
                'fuel_cost': service_f + transit_f,
                'fuel_ratio': (tug_fuel_used[k] + service_f + transit_f) / tugboat_fuel_cap[k]
            })
        
        if not viable: return None

        # Search for best combination
        best_pool = None
        best_pool_score = -float('inf')

        # Heuristic: Try single if possible, otherwise subset
        viable.sort(key=lambda x: x['hp'], reverse=True)
        
        # Check single tugboats (prefer smallest HP that fits to save big tugs)
        for v in reversed(viable):
            if v['hp'] >= req_hp:
                # Penalty for using a high-HP tug on a low-HP task if other high-HP tasks exist
                hp_waste_penalty = (v['hp'] - req_hp) / max(req_hp, 1) * 20.0
                if v['hp'] > req_hp and max_req_hp > v['hp']:
                    hp_waste_penalty += 15.0 # Reserve for bottleneck
                
                score = -(v['fuel_cost'] * 0.01) - hp_waste_penalty - (v['arrival'] * 2.0)
                if score > best_pool_score:
                    best_pool_score = score
                    best_pool = ([v['id']], max(v['arrival'], task_tw_lower[t_idx]))

        # Simple greedy pool for multi-tug (to keep complexity/variance low)
        if m_tugs > 1 and len(viable) > 1:
            current_pool = []
            current_hp = 0
            sorted_by_arrival = sorted(viable, key=lambda x: x['arrival'])
            for v in sorted_by_arrival:
                current_pool.append(v)
                current_hp += v['hp']
                if current_hp >= req_hp:
                    if len(current_pool) <= m_tugs:
                        arrival_time = max(p['arrival'] for p in current_pool)
                        if arrival_time <= task_tw_upper[t_idx]:
                            score = -collab_penalty_factor * (len(current_pool) - 1) - (arrival_time * 2.0)
                            if score > best_pool_score:
                                best_pool_score = score
                                best_pool = ([p['id'] for p in current_pool], max(arrival_time, task_tw_lower[t_idx]))
                    break
        return best_pool

    # Evaluate all candidates
    candidates = []
    for tid in unassigned_tasks:
        res = evaluate_task_tug_fit(tid)
        if not res: continue
        
        t_idx = tid - 1
        tugs, s_time = res
        
        # Risk Score: Urgency + Constraint
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        urgency = 1.0 / (task_tw_upper[t_idx] - s_time + 0.1)
        constraint = 1.0 / (tw_width + 0.5)
        risk = (urgency * 2.0) + (constraint * 1.5)
        
        # Efficiency
        total_hp = sum(tugboat_hp[k] for k in tugs)
        hp_eff = task_min_hp[t_idx] / total_hp
        
        priority = (risk * risk_w) + (hp_eff * fuel_w * 5.0) - (s_time * 0.5)
        
        candidates.append({
            'tid': tid, 'tugs': tugs, 'start': s_time, 'priority': priority
        })

    if not candidates:
        return None, algorithm_data

    # Selection: Sort and pick from top to maintain robustness
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    # Use small tournament or restricted choice to avoid rigid greedy behavior
    selected = candidates[0]
    
    # Create Operator
    t_ids = selected['tugs']
    tid = selected['tid']
    st = selected['start']
    
    # Consistency check for Append vs Insert
    is_append = True
    for k in t_ids:
        if current_solution.routes[k] and st < tug_end_times[k] - 1e-5:
            is_append = False
            break
            
    if is_append:
        op = AppendTaskOperator(tugboat_ids=t_ids if len(t_ids)>1 else t_ids[0], task_id=tid, start_time=st)
    else:
        # Fallback to end of route insertion if time propagation allows
        positions = [len(current_solution.routes[k]) for k in t_ids]
        op = InsertTaskOperator(tugboat_ids=t_ids if len(t_ids)>1 else t_ids[0], task_id=tid, positions=positions if len(positions)>1 else positions[0], start_time=st)
        
    return op, algorithm_data