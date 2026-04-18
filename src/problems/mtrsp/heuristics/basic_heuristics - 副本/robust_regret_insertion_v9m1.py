from src.problems.mtrsp.components import *
import math

def robust_regret_insertion_v9m1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved regret-based insertion heuristic that uses normalized scores and 
    horsepower-aware tugboat selection to reduce performance variance across instances.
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
    
    # Instance Statistics for normalization
    avg_service = problem_state.get('avg_service_duration', 1.0)
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        # Use helper to get state consistently
        state_info = problem_state['get_tugboat_state'](k)
        curr_loc = state_info['current_location']
        curr_time = state_info['current_time']
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used
        })

    def eval_task_assignment(task_id):
        """Finds feasible sequences and returns the best and second best combinations."""
        t_idx = task_id - 1
        
        # 1. Identify all feasible tugboats for this task
        tug_options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            # Travel from current location to task entrance
            loc_key = f"{state['loc']}_{task_id}"
            travel_to = time_matrix.get(loc_key, 0.0)
            
            # Potential arrival and start
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            # Basic time feasibility
            if start_time > task_tw_upper[t_idx] or end_time > planning_horizon:
                continue
            
            # Return to depot feasibility
            ret_key = f"{task_id}_{num_tasks + 1}"
            travel_back = time_matrix.get(ret_key, 0.0)
            
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
                
            tug_options.append({
                'id': k,
                'start_time': start_time,
                'hp': tugboat_hp[k],
                'fuel_cost': service_fuel + transit_fuel,
                'efficiency': (tugboat_alpha[k] + tugboat_beta[k]) * tugboat_hp[k]
            })
        
        if not tug_options:
            return None

        # 2. Sort tugboats by a combination of efficiency and availability
        # We prefer tugboats that are closer and have lower fuel rates
        tug_options.sort(key=lambda x: (x['fuel_cost'], x['start_time']))
        
        feasible_combos = []
        # Heuristic search for combinations:
        # Try a few different subsets of tugboats to find the "best" and "second best"
        # Subset 1: Purely greedy by cost
        # Subset 2: Preferring lower HP tugboats first to save big ones
        for sort_key in [lambda x: x['fuel_cost'], lambda x: (x['hp'], x['fuel_cost'])]:
            sorted_opts = sorted(tug_options, key=sort_key)
            selected = []
            curr_hp = 0.0
            max_start = 0.0
            total_cost = 0.0
            
            for opt in sorted_opts:
                if len(selected) >= task_max_tugs[t_idx]:
                    break
                selected.append(opt['id'])
                curr_hp += opt['hp']
                max_start = max(max_start, opt['start_time'])
                total_cost += opt['fuel_cost']
                
                if curr_hp >= task_min_hp[t_idx]:
                    if max_start <= task_tw_upper[t_idx]:
                        combo = {'tugs': sorted(selected), 'cost': total_cost, 'start': max_start}
                        if combo not in feasible_combos:
                            feasible_combos.append(combo)
                    break
            if len(feasible_combos) >= 2:
                break

        return sorted(feasible_combos, key=lambda x: x['cost'])

    task_evals = []
    for task_id in unassigned_tasks:
        combos = eval_task_assignment(task_id)
        if not combos:
            continue
            
        best = combos[0]
        # Robust Regret: If no second option, use a penalty relative to the task's own cost
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # Dynamic penalty: base it on the task's own cost + a factor of average service
            regret = best['cost'] * 0.5 + 1000.0
        
        # Normalized Slack: How much flexibility as a ratio of service time
        t_idx = task_id - 1
        slack = task_tw_upper[t_idx] - best['start']
        # Avoid division by zero, normalize by avg_service to keep scale consistent
        urgency = 1.0 / ((slack / max(0.1, avg_service)) + 0.5)
        
        # Combined score: Regret is primary, Urgency (Slack) is the tie-breaker/booster
        # Scale urgency to be comparable to fuel costs (usually in the hundreds/thousands)
        priority_score = regret + (urgency * 500.0)
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority_score,
            'operator_data': best
        })

    if not task_evals:
        return None, algorithm_data

    # Select task with highest robust priority
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    best_eval = task_evals[0]
    
    op_data = best_eval['operator_data']
    target_tugs = op_data['tugs']
    
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
        task_id=best_eval['task_id'],
        start_time=op_data['start']
    )

    return operator, algorithm_data