from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_relief_q9w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Relief (STBR) Heuristic.
    
    Strategy:
    1. Identifies bottleneck tasks using a composite score of temporal tightness 
       and spatial isolation.
    2. Calculates 'Opportunity Cost' for tugboat assignments based on fuel/time 
       exhaustion relative to task demand.
    3. Optimizes start times to minimize idle gaps between consecutive tasks.
    4. Balances single vs. collaborative assignments by prioritizing horsepower 
       fit to prevent wasting high-power tugboats on small tasks.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # 1. Get unassigned tasks
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data
    
    # 2. Extract problem parameters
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
    
    # 3. Identify Bottleneck Tasks
    task_bottleneck_scores = {}
    for t_id in unassigned:
        idx = t_id - 1
        # Temporal tightness
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        tightness = 1.0 / (window_width + 0.5)
        
        # Spatial isolation (avg travel time from other unassigned tasks)
        spatial_iso = 0
        comparisons = 0
        for other_id in unassigned:
            if t_id != other_id:
                key = f"{other_id}_{t_id}"
                if key in time_matrix:
                    spatial_iso += time_matrix[key]
                    comparisons += 1
        avg_spatial = spatial_iso / max(comparisons, 1)
        
        # Resource intensity
        hp_intensity = task_min_hp[idx] / sum(tugboat_hp)
        
        task_bottleneck_scores[t_id] = (tightness * 0.5) + (avg_spatial * 0.3) + (hp_intensity * 0.2)

    # Sort tasks by bottleneck score descending
    sorted_tasks = sorted(unassigned, key=lambda x: task_bottleneck_scores[x], reverse=True)

    # 4. Evaluate Assignments for Top Bottleneck Tasks
    best_assignment = None
    best_assignment_score = -float('inf')

    # Consider top 5 bottleneck tasks to maintain selection diversity
    for t_id in sorted_tasks[:5]:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_allowed = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, t_id)
            
            # Basic time feasibility
            if arrival_time > task_tw_upper[t_idx]:
                continue
            
            # Fuel check (including return to depot)
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            curr_loc = state['current_location']
            travel_in = time_matrix.get(f"{curr_loc}_{t_id}", 0)
            travel_out = time_matrix.get(f"{t_id}_{num_tasks + 1}", 0)
            
            trip_fuel = (tugboat_beta[k] * tugboat_hp[k] * (travel_in + travel_out) + 
                         tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            if fuel_used + trip_fuel > tugboat_fuel_cap[k]:
                continue
                
            # Planning horizon check
            start_feasible = max(arrival_time, task_tw_lower[t_idx])
            if start_feasible + task_service_time[t_idx] + travel_out > planning_horizon:
                continue
            
            # Scoring the tugboat for this task
            # 1. HP Fit (prefer not wasting large tugs on small tasks)
            hp_fit = 1.0 - (abs(tugboat_hp[k] - req_hp) / max(tugboat_hp[k], req_hp))
            # 2. Time efficiency (minimize idle time)
            idle_time = start_feasible - state['current_time'] if state['num_tasks_assigned'] > 0 else start_feasible
            time_eff = 1.0 / (idle_time + 1.0)
            
            feasible_tugs.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tugboat_hp[k],
                'score': (hp_fit * 0.6) + (time_eff * 0.4)
            })
            
        if not feasible_tugs:
            continue
            
        # Try to form the best group of tugboats
        feasible_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        selected_k = []
        accumulated_hp = 0
        sync_start = task_tw_lower[t_idx]
        
        for tug in feasible_tugs:
            selected_k.append(tug['id'])
            accumulated_hp += tug['hp']
            sync_start = max(sync_start, tug['arrival'])
            
            if accumulated_hp >= req_hp:
                break
        
        # Final feasibility check for the group
        if accumulated_hp >= req_hp and len(selected_k) <= max_allowed:
            if sync_start <= task_tw_upper[t_idx]:
                # Calculate total assignment quality
                total_hp = sum(tugboat_hp[k] for k in selected_k)
                hp_waste_penalty = req_hp / total_hp
                
                # Composite score: Bottleneck importance * Efficiency
                assignment_score = task_bottleneck_scores[t_id] * hp_waste_penalty
                
                if assignment_score > best_assignment_score:
                    best_assignment_score = assignment_score
                    best_assignment = {
                        't_id': t_id,
                        'k_ids': selected_k,
                        'start': sync_start
                    }

    # 5. Return Operator
    if best_assignment:
        return AppendTaskOperator(
            tugboat_ids=best_assignment['k_ids'] if len(best_assignment['k_ids']) > 1 else best_assignment['k_ids'][0],
            task_id=best_assignment['t_id'],
            start_time=best_assignment['start']
        ), algorithm_data

    return None, algorithm_data