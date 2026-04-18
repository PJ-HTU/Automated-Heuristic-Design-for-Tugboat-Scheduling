from src.problems.mtrsp.components import *
import math

def robust_regret_insertion_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved regret-based insertion heuristic that uses normalized slack and 
    resource-aware tugboat selection to reduce performance variance across instances.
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
    
    # Identified unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        # Use helper if available, else manual calculation
        fuel_used = 0.0
        curr_time = 0.0
        curr_loc = 0 # Depot
        
        if route:
            prev_loc = 0
            for task_id in route:
                t_idx = task_id - 1
                # Travel to task
                d_time = time_matrix.get(f"{prev_loc}_{task_id}", 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * d_time
                # Service
                start_t = current_solution.task_start_times[task_id]
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                curr_time = start_t + task_service_time[t_idx]
                prev_loc = task_id # Tugboat is now at task exit
            curr_loc = prev_loc
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used
        })

    def eval_task_assignment(task_id):
        """Finds feasible combinations with improved efficiency logic."""
        t_idx = task_id - 1
        
        # Calculate individual tugboat feasibility
        tug_options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            # Travel from current location to task entrance
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            # Travel from task exit to depot (for fuel check)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            if start_time > task_tw_upper[t_idx] or end_time > planning_horizon:
                continue
                
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
                
            tug_options.append({
                'id': k,
                'start_time': start_time,
                'hp': tugboat_hp[k],
                'fuel_cost': service_fuel + transit_fuel,
                # Efficiency: prefer tugboats whose HP is closer to what is needed
                'efficiency_score': (tugboat_hp[k] / task_min_hp[t_idx]) if task_min_hp[t_idx] > 0 else 1.0
            })
        
        if not tug_options:
            return []

        # Sort tugboats: prioritize low fuel cost, then efficiency (don't waste big tugs)
        tug_options.sort(key=lambda x: (x['fuel_cost'], x['efficiency_score']))
        
        feasible_combos = []
        # Find best and second-best combinations using a slightly broader search than the original
        for i in range(min(3, len(tug_options))):
            selected = []
            current_hp = 0.0
            max_start = 0.0
            total_cost = 0.0
            
            # Start a combo beginning with tug_options[i]
            for j in range(i, len(tug_options)):
                opt = tug_options[j]
                if len(selected) >= task_max_tugs[t_idx]:
                    break
                
                selected.append(opt['id'])
                current_hp += opt['hp']
                max_start = max(max_start, opt['start_time'])
                total_cost += opt['fuel_cost']
                
                if current_hp >= task_min_hp[t_idx]:
                    if max_start <= task_tw_upper[t_idx]:
                        feasible_combos.append({
                            'tugs': sorted(selected), 
                            'cost': total_cost, 
                            'start': max_start
                        })
                    break
            
            if len(feasible_combos) >= 2:
                break

        # Remove duplicate combinations and sort by cost
        unique_combos = []
        seen_tugs = set()
        for c in feasible_combos:
            t_tuple = tuple(c['tugs'])
            if t_tuple not in seen_tugs:
                unique_combos.append(c)
                seen_tugs.add(t_tuple)
        
        return sorted(unique_combos, key=lambda x: x['cost'])

    task_evals = []
    for task_id in unassigned_tasks:
        combos = eval_task_assignment(task_id)
        if not combos:
            continue
            
        best = combos[0]
        # Normalized Regret: how much more fuel/resource is lost if we don't pick the best option
        # Scaled by 1/penalty_weight to make it comparable across instances
        regret = (combos[1]['cost'] - best['cost']) if len(combos) > 1 else (problem_state['penalty_weight'] * 0.1)
        
        # Normalized Slack: 0 (tight) to 1 (loose)
        t_idx = task_id - 1
        slack = (task_tw_upper[t_idx] - best['start']) / planning_horizon
        # Urgency increases as slack approaches 0
        urgency = 1.0 / (slack + 0.01)
        
        # Balanced priority score
        # Regret ensures fuel efficiency, Urgency ensures feasibility
        priority_score = regret + (urgency * (sum(tugboat_hp) / num_tugboats) * 0.05)
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority_score,
            'operator_data': best
        })

    if not task_evals:
        return None, algorithm_data

    # Pick task with highest priority (regret + urgency)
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