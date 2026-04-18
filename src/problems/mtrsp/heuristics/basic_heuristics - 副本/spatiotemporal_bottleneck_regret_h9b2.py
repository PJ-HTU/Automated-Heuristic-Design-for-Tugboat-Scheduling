from src.problems.mtrsp.components import *
import math

def spatiotemporal_bottleneck_regret_h9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Heuristic: Spatiotemporal Bottleneck Regret (STBR)
    
    Strategy:
    1. Identifies 'bottleneck' tasks based on spatial centrality and temporal constraints.
    2. Uses a Regret-based matching logic: prioritizes tasks where the gap between the 
       best and second-best tugboat assignment (in terms of fuel/time) is largest.
    3. Implements 'Spatially-Aware Clustering': favors tasks that are geographically 
       close to the current cluster of activity to minimize transit fuel.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Input Data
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
    tug_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0 # Depot
        fuel_spent = 0.0
        
        if route:
            for tid in route:
                travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
                fuel_spent += tugboat_beta[k] * tugboat_hp[k] * travel
                start = current_solution.task_start_times[tid]
                fuel_spent += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[tid-1]
                curr_time = start + task_service_time[tid-1]
                curr_loc = tid
        
        tug_states.append({
            'id': k,
            'time': curr_time,
            'loc': curr_loc,
            'fuel_left': tugboat_fuel_cap[k] - fuel_spent
        })

    def evaluate_assignment(task_id, tugboat_ids):
        t_idx = task_id - 1
        arrivals = []
        total_hp = 0
        total_fuel_needed = 0
        
        for k in tugboat_ids:
            state = tug_states[k]
            travel = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            arrivals.append(state['time'] + travel)
            total_hp += tugboat_hp[k]
            
            # Estimate fuel: travel to task + service + return to depot
            back_to_depot = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            fuel = (tugboat_beta[k] * tugboat_hp[k] * (travel + back_to_depot) +
                    tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            total_fuel_needed += fuel
            
            if fuel > state['fuel_left']: return None # Infeasible
            
        start_time = max(max(arrivals), task_tw_lower[t_idx])
        if start_time > task_tw_upper[t_idx] or start_time + task_service_time[t_idx] > planning_horizon:
            return None
            
        # Cost metric: Fuel consumption + Time delay
        # We want to minimize the 'waste' of bringing tugboats to this location
        return {'start_time': start_time, 'fuel': total_fuel_needed, 'excess_hp': total_hp - task_min_hp[t_idx]}

    task_options = []
    for tid in unassigned_tasks:
        t_idx = tid - 1
        possible_combos = []
        
        # 1. Evaluate single tugboat options
        for k in range(num_tugboats):
            if tugboat_hp[k] >= task_min_hp[t_idx]:
                res = evaluate_assignment(tid, [k])
                if res:
                    possible_combos.append({'tugs': [k], **res})
        
        # 2. Evaluate minimal collaborative options (only if needed or allowed)
        if not possible_combos and task_max_tugs[t_idx] > 1:
            # Simple greedy pairing: sort by arrival time
            sorted_tugs = sorted(range(num_tugboats), 
                               key=lambda k: tug_states[k]['time'] + time_matrix.get(f"{tug_states[k]['loc']}_{tid}", 0.0))
            for n in range(2, task_max_tugs[t_idx] + 1):
                test_tugs = sorted_tugs[:n]
                if sum(tugboat_hp[k] for k in test_tugs) >= task_min_hp[t_idx]:
                    res = evaluate_assignment(tid, test_tugs)
                    if res:
                        possible_combos.append({'tugs': test_tugs, **res})
                        break
        
        if possible_combos:
            # Sort combos for this task by fuel efficiency
            possible_combos.sort(key=lambda x: x['fuel'])
            
            # Calculate Regret: Difference in fuel between best and second best combo
            regret = possible_combos[1]['fuel'] - possible_combos[0]['fuel'] if len(possible_combos) > 1 else possible_combos[0]['fuel'] * 0.5
            
            # Bottleneck factor: narrowness of window
            window_factor = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.5)
            
            task_options.append({
                'task_id': tid,
                'best_combo': possible_combos[0],
                'score': regret * 1.2 + window_factor * 500.0 - possible_combos[0]['start_time'] * 2.0
            })

    if not task_options:
        return None, algorithm_data

    # Pick the task with the highest regret/bottleneck score
    task_options.sort(key=lambda x: x['score'], reverse=True)
    best_choice = task_options[0]
    
    t_ids = best_choice['best_combo']['tugs']
    operator = AppendTaskOperator(
        tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
        task_id=best_choice['task_id'],
        start_time=best_choice['best_combo']['start_time']
    )

    return operator, algorithm_data