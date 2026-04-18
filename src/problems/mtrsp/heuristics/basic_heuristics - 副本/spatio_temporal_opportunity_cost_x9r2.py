from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatio_temporal_opportunity_cost_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Opportunity Cost (STOC) Heuristic.
    
    Strategy:
    1. Evaluates tasks based on 'Resource Displacement' - how much of the total 
       available fleet capacity (HP-hours) is consumed by a specific assignment.
    2. Uses a 'Bottleneck Priority' to favor tasks that have a dwindling pool of 
       feasible tugboats as time progresses.
    3. Implements 'HP-Waste minimization' specifically for collaborative tasks.
    """
    
    # 1. Extract environment and state
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Pre-calculate Tugboat States for Efficiency
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 3. Evaluate Task Difficulty (Bottleneck Analysis)
    task_feasibility_count = {}
    for tid in unassigned_tasks:
        count = 0
        t_idx = tid - 1
        for ts in tug_states:
            travel = time_matrix.get(f"{ts['loc']}_{tid}", 0.0)
            if ts['time'] + travel <= task_tw_upper[t_idx]:
                count += 1
        task_feasibility_count[tid] = max(1, count)

    best_op = None
    min_opportunity_cost = float('inf')

    # 4. Main Selection Loop
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Identify candidate tugboats for this specific task
        candidates = []
        for ts in tug_states:
            travel_time = time_matrix.get(f"{ts['loc']}_{tid}", 0.0)
            arrival_time = ts['time'] + travel_time
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if start_time > task_tw_upper[t_idx]: continue
            
            finish_time = start_time + duration
            return_time = time_matrix.get(f"{tid}_{num_tasks + 1}", 0.0)
            if finish_time + return_time > planning_horizon: continue
            
            # Fuel check
            travel_fuel = travel_time * tug_beta[ts['id']] * ts['hp']
            service_fuel = duration * tug_alpha[ts['id']] * ts['hp']
            return_fuel = return_time * tug_beta[ts['id']] * ts['hp']
            
            # Adjust fuel logic: if not at depot, we already accounted for a return fuel in previous state
            # but for simplicity in heuristic, we check the incremental addition
            if ts['loc'] != 0:
                old_return = time_matrix.get(f"{ts['loc']}_{num_tasks+1}", 0.0) * tug_beta[ts['id']] * ts['hp']
                net_fuel_change = travel_fuel + service_fuel + return_fuel - old_return
            else:
                net_fuel_change = travel_fuel + service_fuel + return_fuel
                
            if net_fuel_change > ts['fuel_rem']: continue
            
            # Efficiency Metrics
            # 1. Time displacement: fraction of remaining horizon used
            remaining_life = planning_horizon - ts['time']
            displacement = (finish_time - ts['time']) / max(0.1, remaining_life)
            
            candidates.append({
                'id': ts['id'],
                'arrival': arrival_time,
                'displacement': displacement,
                'hp': ts['hp'],
                'fuel_cost': net_fuel_change
            })
            
        if not candidates: continue
        
        # Greedy search for the best subset of tugboats for this task
        # Sort by displacement (time efficiency) and then HP matching
        candidates.sort(key=lambda x: (x['displacement'], x['hp']))
        
        selected_tugs = []
        total_hp = 0.0
        max_arrival = 0.0
        total_displacement = 0.0
        
        for c in candidates:
            selected_tugs.append(c['id'])
            total_hp += c['hp']
            max_arrival = max(max_arrival, c['arrival'])
            total_displacement += c['displacement']
            if total_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
                
        if total_hp >= req_hp:
            # Calculate Opportunity Cost
            # Weighted sum of displacement, HP waste, and bottleneck urgency
            hp_waste_ratio = (total_hp - req_hp) / max(1.0, req_hp)
            bottleneck_factor = 1.0 / task_feasibility_count[tid]
            
            # Opportunity Cost Formula
            # We want to minimize displacement and HP waste, while prioritizing bottlenecks (negative sign)
            cost = (total_displacement * 2.0) + (hp_waste_ratio * 1.5) - (bottleneck_factor * 3.0)
            
            # Time window pressure: favor tasks that must start soon
            tw_pressure = (task_tw_upper[t_idx] - max_arrival) / planning_horizon
            cost += tw_pressure * 0.5
            
            if cost < min_opportunity_cost:
                min_opportunity_cost = cost
                final_start = max(max_arrival, task_tw_lower[t_idx])
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs if len(selected_tugs) > 1 else selected_tugs[0],
                    task_id=tid,
                    start_time=final_start
                )

    return best_op, algorithm_data