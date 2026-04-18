from src.problems.mtrsp.components import *
import math

def spatial_temporal_regret_h4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatial-Temporal Regret-based heuristic for MTRSP.
    
    Strategy:
    1. Regret Analysis: Identifies tasks that are 'running out of options' by comparing 
       the best assignment cost with the second-best.
    2. Spatial-Temporal Slack: Prioritizes tasks that minimize the 'dead time' 
       (idle waiting + travel) for tugboats.
    3. Dynamic HP Matching: Uses a resource-aware matching logic to assign tugboats 
       to collaborative tasks only when necessary.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract Parameters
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
    
    # Calculate current tugboat states
    tug_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0 # Depot
        fuel_spent = 0.0
        
        if route:
            for tid in route:
                t_idx = tid - 1
                travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
                start = current_solution.task_start_times[tid]
                # Fuel: travel + service
                fuel_spent += (tugboat_beta[k] * tugboat_hp[k] * travel)
                fuel_spent += (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
                curr_time = start + task_service_time[t_idx]
                curr_loc = tid
        
        tug_states.append({
            'id': k,
            'time': curr_time,
            'loc': curr_loc,
            'fuel_rem': tugboat_fuel_cap[k] - fuel_spent
        })

    def evaluate_assignment(task_id, tug_indices):
        """Calculates a cost for assigning a specific set of tugboats to a task."""
        t_idx = task_id - 1
        arrivals = []
        total_fuel = 0.0
        
        for k in tug_indices:
            state = tug_states[k]
            travel = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            arrival = state['time'] + travel
            arrivals.append(arrival)
            
            # Estimated fuel for this leg + return to depot
            return_travel = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            task_fuel = (tugboat_beta[k] * tugboat_hp[k] * (travel + return_travel)) + \
                        (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            if task_fuel > state['fuel_rem']: return None # Infeasible fuel
            total_fuel += task_fuel
            
        start_time = max(max(arrivals), task_tw_lower[t_idx])
        if start_time > task_tw_upper[t_idx] or start_time + task_service_time[t_idx] > planning_horizon:
            return None # Infeasible time
            
        # Cost function: combination of delay, idle time, and fuel efficiency
        idle_time = sum(start_time - arr for arr in arrivals)
        delay = start_time - task_tw_lower[t_idx]
        hp_waste = sum(tugboat_hp[k] for k in tug_indices) - task_min_hp[t_idx]
        
        cost = (delay * 2.0) + (idle_time * 1.5) + (hp_waste * 0.01) + (total_fuel * 0.005)
        return {"cost": cost, "start_time": start_time, "tugs": tug_indices}

    task_options = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        feasible_combos = []
        
        # 1. Try single tugboat options
        for k in range(num_tugboats):
            if tugboat_hp[k] >= task_min_hp[t_idx]:
                res = evaluate_assignment(tid, [k])
                if res: feasible_combos.append(res)
        
        # 2. Try simple pairs if allowed and needed
        if task_max_tugs[t_idx] >= 2:
            # Sort tugs by proximity to task to limit search
            nearby_tugs = sorted(range(num_tugboats), 
                                 key=lambda k: time_matrix.get(f"{tug_states[k]['loc']}_{tid}", 99.0))[:5]
            from itertools import combinations
            for combo in combinations(nearby_tugs, 2):
                if sum(tugboat_hp[k] for k in combo) >= task_min_hp[t_idx]:
                    res = evaluate_assignment(tid, list(combo))
                    if res: feasible_combos.append(res)
        
        if feasible_combos:
            feasible_combos.sort(key=lambda x: x['cost'])
            best = feasible_combos[0]
            # Regret is the difference to second best (or a large penalty if no second best)
            regret = feasible_combos[1]['cost'] - best['cost'] if len(feasible_combos) > 1 else 50.0
            
            # Priority score: High regret tasks first, adjusted by urgency
            tw_slack = task_tw_upper[t_idx] - task_tw_lower[t_idx]
            urgency = 1.0 / (tw_slack + 0.5)
            
            task_options.append({
                'tid': tid,
                'best_op': best,
                'regret_score': regret * 1.2 + urgency * 10.0
            })

    if not task_options:
        return None, algorithm_data

    # Select task with highest regret/urgency
    task_options.sort(key=lambda x: -x['regret_score'])
    selected = task_options[0]
    best_op = selected['best_op']
    
    # Construct Operator
    tugs = best_op['tugs']
    tid = selected['tid']
    start_time = best_op['start_time']
    
    # Determine if Append or Insert (Append is preferred for end-of-route logic)
    is_append = True
    for k in tugs:
        if current_solution.routes[k] and start_time < tug_states[k]['time']:
            is_append = False
            break
            
    if is_append:
        operator = AppendTaskOperator(
            tugboat_ids=tugs if len(tugs) > 1 else tugs[0],
            task_id=tid,
            start_time=start_time
        )
    else:
        # If time permits an insertion at the end (even if start_time is slightly adjusted)
        positions = [len(current_solution.routes[k]) for k in tugs]
        operator = InsertTaskOperator(
            tugboat_ids=tugs if len(tugs) > 1 else tugs[0],
            task_id=tid,
            positions=positions if len(positions) > 1 else positions[0],
            start_time=start_time
        )
        
    return operator, algorithm_data