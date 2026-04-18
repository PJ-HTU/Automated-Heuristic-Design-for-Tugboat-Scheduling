from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatio_temporal_regret_dispatcher_f8w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Spatio-Temporal Regret-Informed Dispatcher (STRID).
    
    Strategy:
    1. Multi-Factor Regret: Calculates the 'cost of delay' for tasks by comparing the best 
       and second-best feasible tugboat group assignments.
    2. HP-Efficiency Scoring: Prioritizes assignments that minimize excess horsepower 
       waste while respecting fuel and time constraints.
    3. Spatial Coupling: Evaluates the 'future potential' of a tugboat's position after 
       completing a task to minimize future transit.
    """
    
    # 1. Initialization and Data Extraction
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    if not unassigned:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    get_tug_state = problem_state['get_tugboat_state']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    # 2. Pre-calculate 'Spatial Heat' - which tasks are near other unassigned tasks
    spatial_heat = {}
    for tid in unassigned:
        heat = 0
        for other_id in unassigned:
            if tid == other_id: continue
            dist = time_matrix.get(f"{tid}_{other_id}", 5.0) # Default penalty if no path
            heat += 1.0 / (dist + 0.5)
        spatial_heat[tid] = heat

    # 3. Evaluate Task Candidates and find Top-2 Best Options for Regret
    task_rankings = []
    
    for tid in unassigned:
        t_idx = tid - 1
        req_hp = problem_state['task_min_horsepower'][t_idx]
        max_t = problem_state['task_max_tugs'][t_idx]
        tw_low = problem_state['task_time_window_lower'][t_idx]
        tw_upp = problem_state['task_time_window_upper'][t_idx]
        dur = problem_state['task_service_time'][t_idx]
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for kid in range(num_tugs):
            state = get_tug_state(kid, current_sol)
            loc_from = state['current_location']
            key = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
            
            if key not in time_matrix: continue
            
            travel_time = time_matrix[key]
            arrival = state['current_time'] + travel_time
            start_time = max(arrival, tw_low)
            
            # Basic Feasibility
            if start_time > tw_upp: continue
            
            # Fuel and Horizon check
            ret_key = f"{tid}_{num_tasks + 1}"
            return_time = time_matrix.get(ret_key, 0)
            if start_time + dur + return_time > planning_horizon: continue
            
            fuel_needed = (problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_time) +
                           problem_state['tugboat_alpha'][kid] * tug_hp[kid] * dur)
            
            if get_fuel_used(kid, current_sol) + fuel_needed > tug_fuel_cap[kid]: continue
            
            # Efficiency score: Travel time + HP waste + Spatial Heat
            # We prefer tugs that arrive early and don't exceed HP needs massively
            efficiency = travel_time + (tug_hp[kid] / 5000.0) 
            feasible_tugs.append({'id': kid, 'start': start_time, 'eff': efficiency, 'hp': tug_hp[kid]})

        if not feasible_tugs: continue
        
        # Try to form the best possible group for this task
        # Sort by efficiency and start time
        feasible_tugs.sort(key=lambda x: (x['eff'], x['start']))
        
        # Heuristic search for best group: Greedy HP fulfillment
        # We look for the "Best" and "Second Best" group to calculate regret
        groups = []
        # Simple sliding window/greedy approach to find a few valid groups
        for i in range(len(feasible_tugs)):
            current_group = []
            current_hp = 0
            latest_start = 0
            for j in range(i, len(feasible_tugs)):
                tug = feasible_tugs[j]
                current_group.append(tug['id'])
                current_hp += tug['hp']
                latest_start = max(latest_start, tug['start'])
                
                if current_hp >= req_hp:
                    if len(current_group) <= max_t and latest_start <= tw_upp:
                        groups.append({
                            'tugs': current_group,
                            'start': latest_start,
                            'score': latest_start + (current_hp - req_hp)/2000.0 - 0.1 * spatial_heat[tid]
                        })
                    break
        
        if groups:
            groups.sort(key=lambda x: x['score'])
            best_score = groups[0]['score']
            second_score = groups[1]['score'] if len(groups) > 1 else best_score + 10.0 # High regret if only 1 option
            regret = second_score - best_score
            
            # Prioritize based on regret and urgency (tw_upp)
            priority = regret - (tw_upp / planning_horizon)
            task_rankings.append({
                'tid': tid, 
                'priority': priority, 
                'op': groups[0]
            })

    # 4. Return Best Operator
    if not task_rankings:
        return None, algorithm_data
    
    # Select task with highest regret/priority
    task_rankings.sort(key=lambda x: x['priority'], reverse=True)
    best_choice = task_rankings[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_choice['op']['tugs'],
        task_id=best_choice['tid'],
        start_time=float(best_choice['op']['start'])
    ), algorithm_data