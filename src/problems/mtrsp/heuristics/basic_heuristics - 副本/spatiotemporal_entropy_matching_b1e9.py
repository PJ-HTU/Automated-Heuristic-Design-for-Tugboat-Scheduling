from src.problems.mtrsp.components import *
import math

def spatiotemporal_entropy_matching_b1e9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Entropy Matching (STEM) Heuristic.
    
    Strategy:
    1. Entropy-based Urgency: Prioritizes tasks based on the scarcity of feasible tugboat-time slots.
    2. Opportunity Cost Assignment: Evaluates the 'regret' of not assigning a specific tugboat to a task.
    3. Resource Bottlenecking: Protects high-HP tugboats for tasks requiring collaboration.
    4. Dynamic Fuel-HP Balancing: Adjusts the trade-off between fuel efficiency and temporal slack.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Statistics for normalization
    time_progress = problem_state.get('time_progress', 0.0)
    fuel_ratio = problem_state.get('fuel_remaining_ratio', 1.0)
    
    # 1. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_left': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 2. Evaluate Task Reachability and Entropy
    task_candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        feasible_tugs_for_task = []
        for tug in tug_states:
            # Travel and Time Window check
            travel_time = time_matrix.get(f"{tug['loc']}_{task_id}", 0.0)
            arrival = tug['time'] + travel_time
            start_time = max(arrival, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]:
                continue
            
            # Duration and Return to Depot check
            finish_time = start_time + task_durations[t_idx]
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
                
            # Fuel check
            travel_fuel = travel_time * tug_beta[tug['id']] * tug['hp']
            service_fuel = task_durations[t_idx] * tug_alpha[tug['id']] * tug['hp']
            return_fuel = time_to_depot * tug_beta[tug['id']] * tug['hp']
            
            # If not at depot, we subtract the virtual return fuel from current location
            if tug['loc'] != 0:
                old_ret_time = time_matrix.get(f"{tug['loc']}_{num_tasks + 1}", 0.0)
                old_ret_fuel = old_ret_time * tug_beta[tug['id']] * tug['hp']
                proj_fuel_needed = travel_fuel + service_fuel + return_fuel - old_ret_fuel
            else:
                proj_fuel_needed = travel_fuel + service_fuel + return_fuel
                
            if proj_fuel_needed > tug['fuel_left']:
                continue
            
            # Scoring individual tugboat for this task
            wait_time = max(0, task_tw_lower[t_idx] - arrival)
            # HP Matching score: prefer tugboats that don't vastly exceed the 'average' share needed
            hp_share = req_hp / max_t
            hp_fit = abs(tug['hp'] - hp_share) / max(1, hp_share)
            
            # Opportunity cost: how many other unassigned tasks can THIS tugboat reach?
            reachable_others = 0
            for other_id in unassigned_tasks:
                if other_id == task_id: continue
                o_idx = other_id - 1
                t_other = time_matrix.get(f"{task_id}_{other_id}", 0.0)
                if finish_time + t_other <= task_tw_upper[o_idx]:
                    reachable_others += 1
            
            feasible_tugs_for_task.append({
                'id': tug['id'],
                'arrival': arrival,
                'start': start_time,
                'score': (travel_time * 1.5) + (wait_time * 0.5) + (hp_fit * 2.0),
                'hp': tug['hp'],
                'flexibility': reachable_others
            })
            
        if not feasible_tugs_for_task:
            continue
            
        # Entropy/Scarcity: How many tugboats can serve this task?
        # Fewer tugboats = higher priority
        scarcity_weight = 1.0 / (len(feasible_tugs_for_task) + 0.1)
        
        # Collaborative Selection
        feasible_tugs_for_task.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0
        latest_start = 0
        
        for t_info in feasible_tugs_for_task:
            selected_tugs.append(t_info['id'])
            current_hp += t_info['hp']
            latest_start = max(latest_start, t_info['start'])
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
        
        if current_hp >= req_hp:
            # Calculate Regret: score difference if we didn't have the best tugboat
            regret = 0
            if len(feasible_tugs_for_task) > len(selected_tugs):
                best_avg = sum(t['score'] for t in feasible_tugs_for_task[:len(selected_tugs)]) / len(selected_tugs)
                next_avg = sum(t['score'] for t in feasible_tugs_for_task[1:len(selected_tugs)+1]) / len(selected_tugs)
                regret = next_avg - best_avg

            # Global Task Priority
            # Priority factors: Scarcity, Regret, and Time Window tightness
            tw_tightness = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.5)
            horizon_urgency = 1.0 / (task_tw_upper[t_idx] - time_progress + 0.5)
            
            task_priority = (scarcity_weight * 50.0) + (regret * 10.0) + (tw_tightness * 20.0) + (horizon_urgency * 30.0)
            
            task_candidates.append({
                'task_id': task_id,
                'tugboats': selected_tugs,
                'start_time': latest_start,
                'priority': task_priority
            })

    # 3. Decision Execution
    if not task_candidates:
        return None, algorithm_data
        
    # Pick the highest priority task
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = task_candidates[0]
    
    # Determine if we should Append or Insert (Safety check)
    is_append_possible = True
    for k_id in best['tugboats']:
        route = current_solution.routes[k_id]
        if route:
            last_task = route[-1]
            last_finish = current_solution.task_start_times[last_task] + task_durations[last_task-1]
            travel_to_new = time_matrix.get(f"{last_task}_{best['task_id']}", 0.0)
            if best['start_time'] < last_finish + travel_to_new - 1e-6:
                is_append_possible = False
                break
    
    if is_append_possible:
        operator = AppendTaskOperator(
            tugboat_ids=best['tugboats'],
            task_id=best['task_id'],
            start_time=best['start_time']
        )
    else:
        # Fallback to insertion at the end (safest if state was calculated for end-of-route)
        positions = [len(current_solution.routes[k]) for k in best['tugboats']]
        operator = InsertTaskOperator(
            tugboat_ids=best['tugboats'],
            task_id=best['task_id'],
            positions=positions,
            start_time=best['start_time']
        )
        
    return operator, algorithm_data