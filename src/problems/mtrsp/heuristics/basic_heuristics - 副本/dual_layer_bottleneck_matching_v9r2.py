from src.problems.mtrsp.components import *
import math

def dual_layer_bottleneck_matching_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Dual-Layer Bottleneck Matching Heuristic.
    
    This heuristic focuses on the interaction between 'bottleneck tasks' (limited windows)
    and 'bottleneck tugboats' (limited fuel/time). It uses an opportunity-cost 
    matrix to match tasks to tugboat groups.
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # 1. Extraction and State Initialization
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in current_solution.task_tugboats]
    if not unassigned_tasks:
        return None, algorithm_data

    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # Calculate current tugboat end states
    tug_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        f_used = 0.0
        c_time = 0.0
        c_loc = 0
        if route:
            for tid in route:
                t_idx = tid - 1
                travel = time_matrix.get(f"{c_loc}_{tid}", 0.0)
                f_used += tug_beta[k] * tug_hp[k] * travel
                start = current_solution.task_start_times[tid]
                f_used += tug_alpha[k] * tug_hp[k] * problem_state['task_service_time'][t_idx]
                c_time = start + problem_state['task_service_time'][t_idx]
                c_loc = tid
        tug_states.append({'time': c_time, 'loc': c_loc, 'fuel': f_used, 'id': k})

    # 2. Task-Tugboat Affinity Scoring
    task_candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = problem_state['task_min_horsepower'][t_idx]
        max_t = problem_state['task_max_tugs'][t_idx]
        tw_l = problem_state['task_time_window_lower'][t_idx]
        tw_u = problem_state['task_time_window_upper'][t_idx]
        dur = problem_state['task_service_time'][t_idx]

        # Identify all feasible tugboats for this task
        viable_tugs = []
        for k in range(num_tugboats):
            state = tug_states[k]
            travel_in = time_matrix.get(f"{state['loc']}_{tid}", 0.0)
            arrival = state['time'] + travel_in
            start = max(arrival, tw_l)
            
            if start > tw_u or (start + dur) > planning_horizon:
                continue
            
            # Fuel check including return trip
            travel_out = time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)
            fuel_req = (tug_beta[k] * tug_hp[k] * (travel_in + travel_out)) + (tug_alpha[k] * tug_hp[k] * dur)
            
            if state['fuel'] + fuel_req > tug_fuel_cap[k]:
                continue
                
            # Score individual tugboat 'fit'
            # Prefer tugboats whose HP is close to what's needed (reduce waste)
            hp_fit = 1.0 / (1.0 + abs(tug_hp[k] - req_hp))
            time_slack = tw_u - start
            fuel_ratio = (tug_fuel_cap[k] - state['fuel']) / tug_fuel_cap[k]
            
            viable_tugs.append({
                'id': k, 'start': start, 'fuel_inc': fuel_req, 
                'hp': tug_hp[k], 'slack': time_slack, 'fuel_ratio': fuel_ratio
            })

        if not viable_tugs:
            continue

        # 3. Collaborative Grouping Logic
        # Sort by start time then fuel efficiency
        viable_tugs.sort(key=lambda x: (x['start'], x['fuel_inc']))
        
        best_group = []
        curr_hp = 0
        group_start = 0
        group_fuel = 0
        
        # Greedy group formation: pick tugs that satisfy HP with earliest possible synchronized start
        for vt in viable_tugs:
            if len(best_group) < max_t:
                best_group.append(vt['id'])
                curr_hp += vt['hp']
                group_start = max(group_start, vt['start'])
                group_fuel += vt['fuel_inc']
                if curr_hp >= req_hp:
                    break
        
        if curr_hp < req_hp:
            continue

        # 4. Global Priority Ranking
        # Urgency: narrow time window
        urgency = 1.0 / (tw_u - tw_l + 0.1)
        # Resource Scarcity: how many tugboats can actually do this task?
        scarcity = 1.0 / (len(viable_tugs) + 0.5)
        # Efficiency: HP provided vs HP required
        efficiency = req_hp / (curr_hp + 0.1)
        
        # Opportunity Cost: How much of the planning horizon does this take?
        occ_cost = (dur + group_start - tw_l) / planning_horizon
        
        priority = (urgency * 500.0) + (scarcity * 1000.0) + (efficiency * 300.0) - (occ_cost * 100.0)
        
        task_candidates.append({
            'tid': tid,
            'tugs': best_group,
            'start': group_start,
            'priority': priority
        })

    if not task_candidates:
        return None, algorithm_data

    # Select task with highest priority
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    selected = task_candidates[0]
    
    # Construct Operator
    # Determine if Append is valid (all tugs are currently at the end of their routes)
    operator = AppendTaskOperator(
        tugboat_ids=selected['tugs'] if len(selected['tugs']) > 1 else selected['tugs'][0],
        task_id=selected['tid'],
        start_time=selected['start']
    )

    return operator, algorithm_data