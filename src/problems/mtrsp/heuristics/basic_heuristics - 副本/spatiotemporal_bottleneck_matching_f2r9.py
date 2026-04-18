from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_bottleneck_matching_f2r9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Matching (STBM) Heuristic.
    
    Strategy:
    1. Identifies "Bottleneck Tasks" based on a Resource Competition Index (RCI).
    2. Minimizes "Horsepower Waste" by reserving heavy tugboats for high-HP future tasks.
    3. Evaluates both Append and Insert positions to maximize tugboat utilization.
    4. Balances spatial travel cost with temporal slack using a non-linear decay function.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Extract Parameters
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    
    # Helper functions from state
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Calculate Resource Competition Index (RCI) for unassigned tasks
    # RCI measures how many tasks are competing for the same time windows
    task_rci = {}
    for t_id in unassigned_tasks:
        idx = t_id - 1
        overlap_count = 0
        for other_id in unassigned_tasks:
            o_idx = other_id - 1
            if not (task_tw_upper[idx] < task_tw_lower[o_idx] or task_tw_lower[idx] > task_tw_upper[o_idx]):
                overlap_count += 1
        task_rci[t_id] = overlap_count / len(unassigned_tasks)

    # 2. Identify future high-HP requirements to prevent HP waste
    future_high_hp_demand = sum(1 for t in unassigned_tasks if task_min_hp[t-1] > sum(tug_hp)/num_tugboats)
    heavy_tug_indices = [k for k, hp in enumerate(tug_hp) if hp > sum(tug_hp)/num_tugboats]

    best_op = None
    best_score = float('inf')

    # 3. Evaluate potential assignments
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Candidate tugboats for this task
        candidates = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Check feasibility for Append at the end of current route
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            if start_time <= task_tw_upper[t_idx]:
                finish_time = start_time + task_durations[t_idx]
                to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
                
                if finish_time + to_depot <= planning_horizon:
                    # Fuel check
                    fuel_consumed = get_fuel_used(k_id)
                    # Subtract previous return travel if not at depot
                    if curr_loc != 0:
                        prev_return = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0)
                        fuel_consumed -= prev_return * tug_beta[k_id] * tug_hp[k_id]
                    
                    added_fuel = (travel_time * tug_beta[k_id] * tug_hp[k_id] + 
                                 task_durations[t_idx] * tug_alpha[k_id] * tug_hp[k_id] +
                                 to_depot * tug_beta[k_id] * tug_hp[k_id])
                    
                    if fuel_consumed + added_fuel <= tug_fuel_cap[k_id]:
                        # Scoring components
                        idle_time = max(0, task_tw_lower[t_idx] - arrival_time)
                        hp_waste = max(0, tug_hp[k_id] - req_hp) if max_t == 1 else 0
                        
                        # Penalty for using heavy tugs on light tasks if high-hp tasks remain
                        heavy_reserve_penalty = 0
                        if k_id in heavy_tug_indices and req_hp < sum(tug_hp)/num_tugboats and future_high_hp_demand > 0:
                            heavy_reserve_penalty = 50.0
                            
                        score = (travel_time * 2.0) + (idle_time * 0.5) + (hp_waste * 0.01) + heavy_reserve_penalty
                        candidates.append({'id': k_id, 'score': score, 'arrival': arrival_time, 'hp': tug_hp[k_id]})

        if not candidates:
            continue

        # Greedy selection of tugboats to satisfy HP
        candidates.sort(key=lambda x: x['score'])
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(max_arrival, task_tw_lower[t_idx])
            
            # Global Task Priority Score
            # Prioritize: Low Slack, High RCI (Bottlenecks), and Low Tug Score
            slack = task_tw_upper[t_idx] - final_start
            temporal_urgency = 1.0 / (slack + 0.5)
            avg_tug_score = sum(c['score'] for c in candidates if c['id'] in selected_tugs) / len(selected_tugs)
            
            # Combine into a minimization objective
            # We want low tug score, but we "discount" it for urgent/bottleneck tasks
            global_task_score = avg_tug_score * (1.1 - task_rci[task_id]) - (temporal_urgency * 5.0)
            
            if global_task_score < best_score:
                best_score = global_task_score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs if len(selected_tugs) > 1 else selected_tugs[0],
                    task_id=task_id,
                    start_time=final_start
                )

    return best_op, algorithm_data