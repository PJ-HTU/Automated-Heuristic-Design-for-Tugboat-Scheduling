from src.problems.mtrsp.components import *
import math

def robust_regret_insertion_v2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved regret-based insertion heuristic that uses normalized slack,
    horsepower-aware cost evaluation, and robust tie-breaking to reduce 
    performance variance across diverse port scenarios.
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
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states (end of current routes)
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        fuel_used = 0.0
        curr_time = 0.0
        curr_loc = 0 # Depot
        
        if route:
            for task_id in route:
                t_idx = task_id - 1
                # Travel to task entrance
                travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * travel_time
                # Service at task
                start_t = current_solution.task_start_times[task_id]
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                curr_time = start_t + task_service_time[t_idx]
                curr_loc = task_id # Position is now at task exit
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used
        })

    def eval_task_assignment(task_id):
        """Finds feasible combinations and returns the best and second best options."""
        t_idx = task_id - 1
        
        # 1. Evaluate every tugboat's feasibility for this task
        tug_options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            # Travel from current exit loc to new task entrance
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            # Travel from new task exit to depot (for fuel capacity check)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            # Constraint: Time Window and Planning Horizon
            if start_time > task_tw_upper[t_idx] or end_time > planning_horizon:
                continue
                
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            # Constraint: Fuel Capacity
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
                
            tug_options.append({
                'id': k,
                'start_time': start_time,
                'hp': tugboat_hp[k],
                # Use HP-weighted cost to discourage using big tugs for small tasks
                'efficiency_cost': service_fuel + transit_fuel + (0.1 * tugboat_hp[k])
            })
        
        if not tug_options:
            return []

        # 2. Heuristic search for tugboat combinations
        # Sort by efficiency cost primarily, then arrival time
        tug_options.sort(key=lambda x: (x['efficiency_cost'], x['start_time']))
        
        valid_combos = []
        # We look for the "Best" and "Second Best" distinct combinations
        # Strategy: Greedy selection to satisfy total HP requirement
        for start_idx in range(min(len(tug_options), 3)): # Check a few starting points for variety
            selected = []
            curr_hp = 0.0
            max_start = 0.0
            total_cost = 0.0
            
            for i in range(start_idx, len(tug_options)):
                opt = tug_options[i]
                if len(selected) >= task_max_tugs[t_idx]:
                    break
                
                selected.append(opt['id'])
                curr_hp += opt['hp']
                max_start = max(max_start, opt['start_time'])
                total_cost += opt['efficiency_cost']
                
                if curr_hp >= task_min_hp[t_idx]:
                    if max_start <= task_tw_upper[t_idx]:
                        combo = {'tugs': sorted(selected), 'cost': total_cost, 'start': max_start}
                        if combo not in valid_combos:
                            valid_combos.append(combo)
                    break
            if len(valid_combos) >= 2:
                break
                
        return sorted(valid_combos, key=lambda x: x['cost'])

    task_evals = []
    for task_id in unassigned_tasks:
        combos = eval_task_assignment(task_id)
        if not combos:
            continue
            
        best = combos[0]
        t_idx = task_id - 1
        
        # Calculate Regret: Difference to second best or a dynamic penalty
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # Dynamic penalty based on task difficulty (HP requirement and duration)
            regret = 1000.0 + (task_min_hp[t_idx] * 0.5) + (task_service_time[t_idx] * 100.0)
        
        # Calculate Normalized Urgency (Slack)
        # How much of the remaining window is consumed?
        total_window = task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1
        slack = task_tw_upper[t_idx] - best['start']
        # urgency increases as slack approaches 0
        urgency = 2000.0 * (1.0 - (slack / (planning_horizon + 1.0)))
        
        # Tie-breaker: prefer tasks with narrower windows or higher HP
        tie_breaker = (1.0 / total_window) + (task_min_hp[t_idx] / 10000.0)
        
        priority_score = regret + urgency + tie_breaker
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority_score,
            'operator_data': best
        })

    if not task_evals:
        return None, algorithm_data

    # Selection: Highest priority (regret + urgency)
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    best_eval = task_evals[0]
    
    op_data = best_eval['operator_data']
    target_tugs = op_data['tugs']
    
    # Consistency: AppendTaskOperator handles single or multi tugs
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
        task_id=best_eval['task_id'],
        start_time=op_data['start']
    )

    return operator, algorithm_data