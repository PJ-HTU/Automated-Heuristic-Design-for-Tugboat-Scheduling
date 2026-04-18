from src.problems.mtrsp.components import *
import math

def balanced_robust_regret_v4k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A balanced regret-based heuristic that stabilizes performance by using 
    normalized urgency metrics, fuel-aware tugboat selection, and a dual-strategy 
    combination search (fuel-minimization vs vessel-count-minimization).
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Extract parameters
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
    avg_tw_width = problem_state.get('avg_time_window_width', 2.0)
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tugboat_states.append({
            'time': state['current_time'],
            'loc': state['current_location'],
            'fuel': fuel_used,
            'rem_fuel_ratio': (tugboat_fuel_cap[k] - fuel_used) / tugboat_fuel_cap[k] if tugboat_fuel_cap[k] > 0 else 0
        })

    def find_best_combos(task_id):
        t_idx = task_id - 1
        options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            loc_key = f"{state['loc']}_{task_id}"
            travel_to = time_matrix.get(loc_key, 0.0)
            back_key = f"{task_id}_{num_tasks+1}"
            travel_back = time_matrix.get(back_key, 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            # Basic Feasibility
            if start_time > task_tw_upper[t_idx] or (end_time + travel_back) > planning_horizon:
                continue
                
            s_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            t_fuel = tugboat_beta[k] * tugboat_hp[k] * travel_to
            # Note: We don't strictly add travel_back here for the operator, 
            # but we check it for feasibility (C11)
            total_trip_fuel = s_fuel + t_fuel + (tugboat_beta[k] * tugboat_hp[k] * travel_back)
            
            if state['fuel'] + total_trip_fuel > tugboat_fuel_cap[k]:
                continue
            
            # Balanced Score: Fuel cost weighted by the scarcity of the tugboat's remaining fuel
            # This prevents over-using a single tugboat even if it's efficient
            fuel_scarcity_factor = 1.0 + (1.0 - state['rem_fuel_ratio'])
            eff_score = (s_fuel + t_fuel) * fuel_scarcity_factor
            
            options.append({
                'id': k,
                'start_time': start_time,
                'fuel_cost': s_fuel + t_fuel,
                'eff_score': eff_score,
                'hp': tugboat_hp[k]
            })
        
        if not options: return []

        # Strategy 1: Efficiency Priority (Minimize Score)
        options.sort(key=lambda x: x['eff_score'])
        
        combos = []
        for strategy in ['efficiency', 'min_vessels']:
            if strategy == 'min_vessels':
                options.sort(key=lambda x: x['hp'], reverse=True)
            
            selected, curr_hp, max_start, total_fuel = [], 0.0, 0.0, 0.0
            for opt in options:
                if len(selected) >= task_max_tugs[t_idx]: break
                selected.append(opt['id'])
                curr_hp += opt['hp']
                max_start = max(max_start, opt['start_time'])
                total_fuel += opt['fuel_cost']
                if curr_hp >= task_min_hp[t_idx]:
                    combos.append({'tugs': sorted(selected), 'cost': total_fuel, 'start': max_start})
                    break
        
        # Deduplicate and sort by cost
        unique_combos = []
        seen = set()
        for c in combos:
            t_tuple = tuple(c['tugs'])
            if t_tuple not in seen:
                unique_combos.append(c)
                seen.add(t_tuple)
        
        unique_combos.sort(key=lambda x: x['cost'])
        return unique_combos

    task_evals = []
    for task_id in unassigned_tasks:
        combos = find_best_combos(task_id)
        if not combos: continue
        
        t_idx = task_id - 1
        best = combos[0]
        
        # Regret Calculation
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # For single options, regret is proportional to task difficulty (HP req)
            # and a fixed "scarcity" bonus
            regret = 500.0 + (task_min_hp[t_idx] * 0.1)
            
        # Normalized Urgency: How close are we to the deadline relative to window width
        # Uses a sigmoid-like curve instead of purely exponential to prevent overflow/dominance
        slack = task_tw_upper[t_idx] - best['start']
        normalized_slack = slack / (avg_tw_width + 0.1)
        urgency = 1000.0 / (1.0 + normalized_slack)
        
        # Priority: Regret + Urgency
        priority = regret + urgency
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority,
            'best_op': best
        })

    if not task_evals:
        return None, algorithm_data

    # Selection: Highest priority task
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    winner = task_evals[0]
    
    op_info = winner['best_op']
    operator = AppendTaskOperator(
        tugboat_ids=op_info['tugs'] if len(op_info['tugs']) > 1 else op_info['tugs'][0],
        task_id=winner['task_id'],
        start_time=op_info['start']
    )

    return operator, algorithm_data