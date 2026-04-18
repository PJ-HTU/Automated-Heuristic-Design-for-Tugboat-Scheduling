from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_relief_q9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Relief (STBR) Heuristic.
    
    Strategy:
    1. Identifies tasks with the highest 'Resource Scarcity' (HP required vs. Available HP in window).
    2. Uses a 'Regret-based' tugboat selection to avoid wasting versatile tugboats on easy tasks.
    3. Incorporates 'Shadow Time' - the impact of an assignment on future task availability.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data

    # Extract problem parameters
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
    
    # Calculate current state of all tugboats
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tugboat_fuel_cap[k] - fuel_used,
            'hp': tugboat_hp[k]
        })

    # Step 1: Analyze Task Scarcity and Bottlenecks
    task_bottleneck_scores = {}
    task_feasible_tugboats = {t_id: [] for t_id in unassigned}
    
    for t_id in unassigned:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        
        for tug in tug_states:
            # Feasibility Check
            travel_key = f"{tug['loc']}_{t_id}"
            travel_time = time_matrix.get(travel_key, 0.0)
            arrival = tug['time'] + travel_time
            earliest_start = max(arrival, task_tw_lower[t_idx])
            
            # Time & Horizon Check
            return_key = f"{t_id}_{num_tasks + 1}"
            return_time = time_matrix.get(return_key, 0.0)
            if earliest_start > task_tw_upper[t_idx] or earliest_start + task_service_time[t_idx] + return_time > planning_horizon:
                continue
                
            # Fuel Check
            fuel_needed = (tugboat_beta[tug['id']] * tug['hp'] * travel_time +
                          tugboat_alpha[tug['id']] * tug['hp'] * task_service_time[t_idx] +
                          tugboat_beta[tug['id']] * tug['hp'] * return_time)
            
            if fuel_needed > tug['fuel_rem']:
                continue
                
            task_feasible_tugboats[t_id].append({
                'id': tug['id'],
                'arrival': arrival,
                'start': earliest_start,
                'fuel_cost': fuel_needed,
                'hp': tug['hp']
            })
            
        # Calculate Scarcity: Ratio of required HP to total reachable HP
        reachable_hp = sum(tug['hp'] for tug in task_feasible_tugboats[t_id])
        if reachable_hp < req_hp:
            task_bottleneck_scores[t_id] = 99999 # Likely infeasible
        else:
            # Scarcity is higher when reachable HP is barely enough
            task_bottleneck_scores[t_id] = req_hp / (reachable_hp + 1.0)

    # Step 2: Task Selection based on Scarcity and Shadow Time
    scored_tasks = []
    for t_id in unassigned:
        if not task_feasible_tugboats[t_id]:
            continue
            
        t_idx = t_id - 1
        # Shadow Time: How much of the planning horizon this task consumes
        shadow_time = task_service_time[t_idx] / planning_horizon
        
        # Urgency: Remaining window relative to horizon
        urgency = 1.0 - (task_tw_upper[t_idx] / planning_horizon)
        
        # Combine Bottleneck + Shadow + Urgency
        priority = (task_bottleneck_scores[t_id] * 0.5 + 
                    shadow_time * 0.2 + 
                    urgency * 0.3)
        scored_tasks.append((t_id, priority))
        
    scored_tasks.sort(key=lambda x: x[1], reverse=True)

    # Step 3: Regret-based Tugboat Assignment
    for target_task_id, _ in scored_tasks:
        t_idx = target_task_id - 1
        possible_tugs = task_feasible_tugboats[target_task_id]
        
        # Sort tugs by 'Contribution Efficiency' 
        # (How much HP they provide vs how much of their remaining fuel they use)
        for pt in possible_tugs:
            fuel_ratio = pt['fuel_cost'] / (tugboat_fuel_cap[pt['id']] + 0.1)
            # We want high HP and low fuel ratio
            pt['score'] = pt['hp'] / (fuel_ratio + 0.01)
            
        possible_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        selected_tugs = []
        current_hp = 0
        sync_start = 0
        
        for pt in possible_tugs:
            selected_tugs.append(pt['id'])
            current_hp += pt['hp']
            sync_start = max(sync_start, pt['start'])
            
            if current_hp >= task_min_hp[t_idx]:
                break
        
        # Final validation for collaborative sync
        if current_hp >= task_min_hp[t_idx] and len(selected_tugs) <= task_max_tugs[t_idx]:
            if sync_start <= task_tw_upper[t_idx]:
                # Check horizon for all after sync
                finish_time = sync_start + task_service_time[t_idx]
                return_time = time_matrix.get(f"{target_task_id}_{num_tasks + 1}", 0.0)
                if finish_time + return_time <= planning_horizon:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs if len(selected_tugs) > 1 else selected_tugs[0],
                        task_id=target_task_id,
                        start_time=sync_start
                    ), algorithm_data

    return None, algorithm_data