from src.problems.mtrsp.components import *
import math

def robust_adaptive_regret_m9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved regret-based insertion heuristic that uses adaptive penalty weights,
    normalized tugboat efficiency scores, and look-ahead slack calculations to
    reduce performance variance across diverse MTRSP instances.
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

    # Pre-calculate current tugboat states using helper-like logic for accuracy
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
                curr_loc = task_id # Tugboat is now at task exit
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used
        })

    def eval_task_assignment(task_id):
        """Finds feasible tugboat combinations using an efficiency-aware greedy approach."""
        t_idx = task_id - 1
        
        # 1. Identify all individually feasible tugboats
        tug_options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            # Must be able to return to depot after this task
            travel_back = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            if start_time > task_tw_upper[t_idx] or (end_time + travel_back) > planning_horizon:
                continue
                
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
            
            # Efficiency score: prioritize using "just enough" horsepower and low fuel consumption
            # Weighting fuel vs HP matching (0.7/0.3)
            hp_efficiency = task_min_hp[t_idx] / tugboat_hp[k] if tugboat_hp[k] >= task_min_hp[t_idx] else 0.5
            eff_score = (service_fuel + transit_fuel) * (1.5 - 0.5 * hp_efficiency)
            
            tug_options.append({
                'id': k,
                'start_time': start_time,
                'fuel_cost': service_fuel + transit_fuel,
                'eff_score': eff_score,
                'hp': tugboat_hp[k]
            })
        
        if not tug_options:
            return None

        # Sort by efficiency score to preserve high-HP tugboats for tasks that actually need them
        tug_options.sort(key=lambda x: x['eff_score'])
        
        feasible_combos = []
        # Find best combination (lowest total efficiency score)
        selected = []
        curr_hp = 0.0
        max_start = 0.0
        total_fuel = 0.0
        
        for opt in tug_options:
            selected.append(opt['id'])
            curr_hp += opt['hp']
            max_start = max(max_start, opt['start_time'])
            total_fuel += opt['fuel_cost']
            
            if len(selected) <= task_max_tugs[t_idx] and curr_hp >= task_min_hp[t_idx]:
                if max_start <= task_tw_upper[t_idx]:
                    feasible_combos.append({'tugs': list(selected), 'cost': total_fuel, 'start': max_start})
                # We look for up to 3 combinations to have a better regret estimate
                if len(feasible_combos) >= 3: break
        
        return feasible_combos

    # Analyze tasks
    task_evals = []
    for task_id in unassigned_tasks:
        combos = eval_task_assignment(task_id)
        if not combos:
            continue
            
        best = combos[0]
        # Adaptive Regret: If only one option, the regret is relative to the penalty weight
        # This makes unassignable-soon tasks much higher priority
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # High penalty for tasks on the verge of becoming impossible
            regret = penalty_weight * 0.5 
        
        t_idx = task_id - 1
        # Normalized Slack: (Latest Start - Actual Start) / Time Window Width
        tw_width = max(0.1, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        slack = task_tw_upper[t_idx] - best['start']
        # Urgency increases exponentially as slack approaches zero
        urgency = math.exp(-slack / (tw_width + 0.1)) * 1000.0
        
        # Combine metrics with balanced weights
        priority_score = regret + urgency
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority_score,
            'operator_data': best
        })

    if not task_evals:
        return None, algorithm_data

    # Sort by priority (descending)
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    best_eval = task_evals[0]
    
    op_data = best_eval['operator_data']
    target_tugs = op_data['tugs']
    
    # Construct the operator
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
        task_id=best_eval['task_id'],
        start_time=op_data['start']
    )

    return operator, algorithm_data