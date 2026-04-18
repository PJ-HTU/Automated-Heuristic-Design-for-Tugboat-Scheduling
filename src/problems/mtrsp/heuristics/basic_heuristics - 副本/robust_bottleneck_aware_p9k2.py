from src.problems.mtrsp.components import *
import random
import math

def robust_bottleneck_aware_p9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Bottleneck-Aware Heuristic.
    
    Improvements:
    - Dynamic Weighting: Replaces fixed phase weights with resource pressure metrics.
    - Fuel Safety Buffers: Implements non-linear penalties for low fuel.
    - Slack Optimization: Prioritizes preserving temporal flexibility.
    - Multi-Criteria Tie-breaking: Uses a more robust scoring system to reduce variance.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem parameters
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
    
    # Calculate Tugboat States
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            # Travel to task
            travel_key = f"{curr_loc}_{tid}"
            t_travel = time_matrix.get(travel_key, 0.0)
            # Service
            s_time = current_solution.task_start_times[tid]
            dur = task_service_time[tid-1]
            
            # Fuel
            tugboat_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * t_travel)
            tugboat_fuel_used[k] += (tugboat_alpha[k] * tugboat_hp[k] * dur)
            
            curr_time = s_time + dur
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc

    # Dynamic Resource Pressure Calculation
    total_unassigned_hp_hours = sum(task_min_hp[t-1] * task_service_time[t-1] for t in unassigned_tasks)
    remaining_time = max(0.1, planning_horizon - (sum(tugboat_end_times)/num_tugboats))
    total_supply_hp_hours = sum(tugboat_hp) * remaining_time
    hp_pressure = total_unassigned_hp_hours / (total_supply_hp_hours + 1.0)
    
    # Weights adapt to resource pressure
    # Higher pressure -> focus more on HP efficiency and deadline risk
    w_fuel = 3.0 * (1.0 - hp_pressure)
    w_risk = 2.0 + (3.0 * hp_pressure)
    w_slack = 1.5

    def get_task_scores(task_id):
        idx = task_id - 1
        # 1. Temporal Urgency
        tw_width = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        urgency = 1.0 / (task_tw_upper[idx] - min(tugboat_end_times) + 0.1)
        
        # 2. Feasibility (How many tugs can reach it in time?)
        can_reach = 0
        for k in range(num_tugboats):
            arr = tugboat_end_times[k] + time_matrix.get(f"{tugboat_end_locations[k]}_{task_id}", 0.0)
            if arr <= task_tw_upper[idx]:
                can_reach += 1
        reachability_score = 1.0 / (can_reach + 0.5)
        
        return (urgency * 2.0 + reachability_score * 1.5)

    candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Filter viable tugboats for this task
        viable_tugs = []
        for k in range(num_tugboats):
            travel_time = time_matrix.get(f"{tugboat_end_locations[k]}_{tid}", 0.0)
            arrival = tugboat_end_times[k] + travel_time
            
            if arrival <= task_tw_upper[t_idx]:
                # Preliminary fuel check (including return to depot)
                return_time = time_matrix.get(f"{tid}_{num_tasks + 1}", 0.0)
                work_fuel = (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
                move_fuel = (tugboat_beta[k] * tugboat_hp[k] * (travel_time + return_time))
                
                if tugboat_fuel_used[k] + work_fuel + move_fuel <= tugboat_fuel_cap[k] * 0.98:
                    viable_tugs.append({
                        'id': k,
                        'arrival': arrival,
                        'hp': tugboat_hp[k],
                        'fuel_cost': work_fuel + move_fuel,
                        'fuel_ratio': (tugboat_fuel_used[k] + work_fuel + move_fuel) / tugboat_fuel_cap[k]
                    })
        
        if not viable_tugs:
            continue

        # Find best combination for this task
        # Strategy: Minimize (Total HP / Req HP) while favoring early arrivals
        viable_tugs.sort(key=lambda x: x['arrival'])
        
        best_combo = None
        best_combo_score = -float('inf')

        # Try single tugboats
        for vt in viable_tugs:
            if vt['hp'] >= req_hp:
                start_t = max(vt['arrival'], task_tw_lower[t_idx])
                slack = (task_tw_upper[t_idx] - start_t) / tw_width if (task_tw_upper[t_idx] - task_tw_lower[t_idx]) > 0 else 1.0
                
                # Efficiency: Prefer tugboats that don't waste HP
                hp_eff = req_hp / vt['hp']
                # Fuel Safety: Penalty for using tugboats low on fuel
                fuel_safety = (1.0 - vt['fuel_ratio']) ** 2
                
                score = (hp_eff * w_fuel) + (slack * w_slack) + (fuel_safety * 2.0)
                if score > best_combo_score:
                    best_combo_score = score
                    best_combo = ([vt['id']], start_t)
        
        # Try pairs if single not found or multi-tug is beneficial
        if max_t >= 2 and len(viable_tugs) >= 2:
            # Simple heuristic for pairs: take two earliest that satisfy HP
            for i in range(len(viable_tugs)):
                for j in range(i + 1, min(i + 5, len(viable_tugs))): # Limited search for stability
                    t1, t2 = viable_tugs[i], viable_tugs[j]
                    if t1['hp'] + t2['hp'] >= req_hp:
                        start_t = max(t1['arrival'], t2['arrival'], task_tw_lower[t_idx])
                        if start_t <= task_tw_upper[t_idx]:
                            hp_eff = req_hp / (t1['hp'] + t2['hp'])
                            slack = (task_tw_upper[t_idx] - start_t) / tw_width if (task_tw_upper[t_idx] - task_tw_lower[t_idx]) > 0 else 1.0
                            fuel_safety = ((1.0 - t1['fuel_ratio']) + (1.0 - t2['fuel_ratio'])) / 2.0
                            
                            score = (hp_eff * w_fuel) + (slack * w_slack) + (fuel_safety * 1.5) - 0.5 # Small penalty for collab
                            if score > best_combo_score:
                                best_combo_score = score
                                best_combo = ([t1['id'], t2['id']], start_t)

        if best_combo:
            task_priority = best_combo_score + (get_task_scores(tid) * w_risk)
            candidates.append({
                'task_id': tid,
                'tugboats': best_combo[0],
                'start_time': best_combo[1],
                'priority': task_priority
            })

    if not candidates:
        return None, algorithm_data

    # Selection: Sort by priority and take the best
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    selected = candidates[0]
    
    # Create Operator
    t_ids = selected['tugboats']
    tid = selected['task_id']
    st = selected['start_time']
    
    # Check if we can use Append (all involved tugboats are free at st)
    is_append = True
    for k in t_ids:
        if len(current_solution.routes[k]) > 0:
            if st < tugboat_end_times[k] - 1e-6:
                is_append = False
                break
                
    if is_append:
        operator = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            start_time=st
        )
    else:
        # Fallback to insertion at the end (safe behavior)
        pos = [len(current_solution.routes[k]) for k in t_ids]
        operator = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            positions=pos if len(pos) > 1 else pos[0],
            start_time=st
        )
        
    return operator, algorithm_data