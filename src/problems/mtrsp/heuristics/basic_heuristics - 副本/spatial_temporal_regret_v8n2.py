from src.problems.mtrsp.components import *
import math

def spatial_temporal_regret_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Regret-based heuristic that prioritizes tasks with limited scheduling flexibility.
    - Calculates the 'regret' (cost difference between best and second-best options).
    - Optimizes tugboat selection based on minimal horsepower waste.
    - Uses a bottleneck-aware scoring to improve instance coverage.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Extract data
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
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Pre-calculate tugboat current states
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        last_loc = 0
        end_time = 0.0
        fuel_used = 0.0
        
        if route:
            curr = 0
            for tid in route:
                t_idx = tid - 1
                start_t = current_solution.task_start_times[tid]
                # Transit
                dist_time = time_matrix.get(f"{curr}_{tid}", 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * dist_time
                # Service
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                curr = tid
                end_time = start_t + task_service_time[t_idx]
            last_loc = route[-1]
            # Add fuel to return to depot (potential)
            fuel_used += tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{last_loc}_{num_tasks+1}", 0.0)
            
        tugboat_states.append({'loc': last_loc, 'time': end_time, 'fuel': fuel_used})

    # 2. Evaluate feasible assignments for each unassigned task
    task_options = {}
    for tid in unassigned_tasks:
        t_idx = tid - 1
        valid_options = []
        
        # Identify candidate tugboats based on individual feasibility
        candidates = []
        for k in range(num_tugboats):
            arr_time = tugboat_states[k]['time'] + time_matrix.get(f"{tugboat_states[k]['loc']}_{tid}", 0.0)
            start_t = max(arr_time, task_tw_lower[t_idx])
            
            if start_t <= task_tw_upper[t_idx] and (start_t + task_service_time[t_idx]) <= planning_horizon:
                # Basic fuel check
                added_fuel = (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx] +
                             tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{tid}_{num_tasks+1}", 0.0))
                if tugboat_states[k]['fuel'] + added_fuel <= tugboat_fuel_cap[k]:
                    candidates.append({'id': k, 'start': start_t, 'hp': tugboat_hp[k]})
        
        # Find combinations (greedy selection for the task)
        if candidates:
            candidates.sort(key=lambda x: (x['start'], x['hp']))
            
            # Simple greedy search for combinations
            for i in range(len(candidates)):
                combo = []
                curr_hp = 0
                max_start = 0
                
                # Attempt to build a combo starting with candidate i
                for j in range(i, len(candidates)):
                    if len(combo) >= task_max_tugs[t_idx]: break
                    combo.append(candidates[j]['id'])
                    curr_hp += candidates[j]['hp']
                    max_start = max(max_start, candidates[j]['start'])
                    
                    if curr_hp >= task_min_hp[t_idx]:
                        # Feasible combo found
                        cost = (max_start - task_tw_lower[t_idx]) * 5.0 + (curr_hp - task_min_hp[t_idx]) * 0.1
                        valid_options.append({'tugs': list(combo), 'start': max_start, 'cost': cost})
                        break
        
        if valid_options:
            valid_options.sort(key=lambda x: x['cost'])
            task_options[tid] = valid_options

    if not task_options:
        return None, algorithm_data

    # 3. Regret Calculation
    regret_list = []
    for tid, options in task_options.items():
        best_cost = options[0]['cost']
        second_best_cost = options[1]['cost'] if len(options) > 1 else best_cost + 500.0
        regret = second_best_cost - best_cost
        regret_list.append((tid, regret, options[0]))

    # Sort by regret descending (handle most constrained tasks first)
    regret_list.sort(key=lambda x: x[1], reverse=True)
    
    best_task_id, _, best_assignment = regret_list[0]
    
    # Create Operator
    operator = AppendTaskOperator(
        tugboat_ids=best_assignment['tugs'],
        task_id=best_task_id,
        start_time=best_assignment['start']
    )
    
    return operator, algorithm_data