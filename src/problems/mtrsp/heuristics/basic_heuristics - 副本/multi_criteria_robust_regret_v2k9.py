from src.problems.mtrsp.components import *
import math

def multi_criteria_robust_regret_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An enhanced regret-based heuristic that improves stability by using 
    horsepower-matching logic, normalized opportunity costs, and a balanced 
    urgency-regret priority function.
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
    penalty_weight = problem_state.get('penalty_weight', 10000.0)
    
    # Identified unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        fuel_used = 0.0
        curr_time = 0.0
        curr_loc = 0 # Depot
        
        if route:
            for task_id in route:
                t_idx = task_id - 1
                # Travel from previous location to task entrance
                travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * travel_time
                
                # Service
                start_t = current_solution.task_start_times[task_id]
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                curr_time = start_t + task_service_time[t_idx]
                curr_loc = task_id 
        
        tugboat_states.append({'time': curr_time, 'loc': curr_loc, 'fuel': fuel_used})

    def get_feasible_combinations(task_id):
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs_req = task_max_tugs[t_idx]
        
        tug_options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            if start_time > task_tw_upper[t_idx] or (end_time + travel_back) > planning_horizon:
                continue
                
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            total_task_fuel = service_fuel + transit_fuel
            
            if state['fuel'] + total_task_fuel > tugboat_fuel_cap[k]:
                continue
            
            # HP Matching Score: Penalize using a massive boat for a tiny task
            hp_waste_penalty = max(0, tugboat_hp[k] - min_hp_req) / (min_hp_req + 1.0)
            # Opportunity cost: fuel and time taken
            cost_score = total_task_fuel + (hp_waste_penalty * 50.0)
            
            tug_options.append({
                'id': k,
                'start_time': start_time,
                'fuel_cost': total_task_fuel,
                'score': cost_score,
                'hp': tugboat_hp[k]
            })
        
        if not tug_options:
            return []

        # Sort by score to find the most "appropriate" tugboats first
        tug_options.sort(key=lambda x: x['score'])
        
        found_combos = []
        # Greedy search for combinations
        for i in range(min(len(tug_options), 5)):
            selected = []
            curr_hp = 0.0
            max_start = 0.0
            total_fuel = 0.0
            
            # Start a combination from index i
            for j in range(i, len(tug_options)):
                opt = tug_options[j]
                selected.append(opt['id'])
                curr_hp += opt['hp']
                max_start = max(max_start, opt['start_time'])
                total_fuel += opt['fuel_cost']
                
                if curr_hp >= min_hp_req:
                    if len(selected) <= max_tugs_req:
                        found_combos.append({'tugs': list(selected), 'cost': total_fuel, 'start': max_start})
                    break
                if len(selected) >= max_tugs_req:
                    break
            if len(found_combos) >= 3:
                break
                
        return sorted(found_combos, key=lambda x: x['cost'])

    task_evals = []
    for task_id in unassigned_tasks:
        combos = get_feasible_combinations(task_id)
        if not combos:
            continue
            
        best = combos[0]
        # Robust Regret Calculation
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # If only one combo is feasible, regret is based on how much of the fuel capacity is left
            regret = 500.0 
            
        t_idx = task_id - 1
        tw_width = max(0.5, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        slack = task_tw_upper[t_idx] - best['start']
        
        # Urgency: 0.0 (lots of slack) to 1.0 (no slack)
        urgency_factor = 1.0 - (slack / tw_width)
        
        # Priority: Regret (cost of not picking best now) + Urgency (risk of losing task)
        # We normalize regret against the penalty weight to keep it stable
        norm_regret = regret / 100.0
        norm_urgency = urgency_factor * 20.0
        
        # Small bonus for tasks requiring multiple tugboats (coordination complexity)
        coop_bonus = 5.0 if task_max_tugs[t_idx] > 1 else 0.0
        
        priority_score = norm_regret + norm_urgency + coop_bonus
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority_score,
            'operator_data': best
        })

    if not task_evals:
        return None, algorithm_data

    # Selection: Highest priority task
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    best_task = task_evals[0]
    
    op_data = best_task['operator_data']
    target_tugs = op_data['tugs']
    
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
        task_id=best_task['task_id'],
        start_time=op_data['start']
    )

    return operator, algorithm_data