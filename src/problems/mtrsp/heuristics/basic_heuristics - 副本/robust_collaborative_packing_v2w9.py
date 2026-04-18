from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_collaborative_packing_v2w9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A robust heuristic that prioritizes task feasibility and collaborative requirements.
    
    Fixes:
    1. Planning Horizon: Checks if (start_time + duration + return_to_depot) <= planning_horizon.
    2. Fuel Safety: Includes return-to-depot fuel in the capacity check.
    3. Collaborative Synchronization: Ensures all tugs in a group can meet the shared start time.
    """
    
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Prioritize tasks by urgency and requirement density
    task_candidates = []
    for tid in unassigned_tasks:
        idx = tid - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        deadline = problem_state['task_time_window_upper'][idx]
        # Heuristic score: lower is higher priority
        score = deadline - (hp_req * 0.01)
        task_candidates.append((score, tid))
    
    task_candidates.sort()

    # 2. Iterate through prioritized tasks
    for _, task_id in task_candidates:
        idx = task_id - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        t_start = problem_state['task_time_window_lower'][idx]
        t_end = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Pre-calculate return travel time for the depot constraint (node num_tasks + 1)
        return_key = f"{task_id}_{problem_state['num_tasks'] + 1}"
        t_return = problem_state['time_matrix'].get(return_key, 0.0)

        tug_potentials = []
        for k in range(problem_state['num_tugboats']):
            # Basic state
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            earliest_possible = max(arrival_time, t_start)
            
            # FEASIBILITY CHECK: Time Window and Planning Horizon
            # Must start before t_end AND finish + return before planning_horizon
            if earliest_possible > t_end:
                continue
            if earliest_possible + duration + t_return > problem_state['planning_horizon']:
                continue
                
            # FEASIBILITY CHECK: Fuel Capacity (including return trip)
            hp_k = problem_state['tugboat_horsepower'][k]
            alpha_k = problem_state['tugboat_alpha'][k]
            beta_k = problem_state['tugboat_beta'][k]
            
            fuel_already_used = problem_state['get_tugboat_fuel_used'](k)
            # Estimate: Service fuel + Return travel fuel (current travel fuel is already in fuel_already_used)
            service_fuel = alpha_k * hp_k * duration
            return_fuel = beta_k * hp_k * t_return
            
            if fuel_already_used + service_fuel + return_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue
                
            tug_potentials.append({
                'id': k,
                'earliest_start': earliest_possible,
                'hp': hp_k,
                'return_fuel': return_fuel,
                'service_fuel': service_fuel
            })

        if not tug_potentials:
            continue

        # 3. Try to form a valid collaboration group
        # Sort by HP descending to meet requirements with fewer tugs (reducing complexity)
        tug_potentials.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_tugs = []
        accumulated_hp = 0.0
        shared_start_time = 0.0
        
        for tug in tug_potentials:
            selected_tugs.append(tug['id'])
            accumulated_hp += tug['hp']
            shared_start_time = max(shared_start_time, tug['earliest_start'])
            
            # Re-verify feasibility for all selected tugs with the NEW shared_start_time
            is_group_feasible = True
            if shared_start_time > t_end:
                is_group_feasible = False
            else:
                for t_id in selected_tugs:
                    # Check if this shared start time violates planning horizon for any tug in the group
                    if shared_start_time + duration + t_return > problem_state['planning_horizon']:
                        is_group_feasible = False
                        break
            
            if not is_group_feasible:
                # Backtrack: this tug makes the group infeasible due to its arrival time
                selected_tugs.pop()
                accumulated_hp -= tug['hp']
                # Recalculate shared_start_time
                shared_start_time = max([t['earliest_start'] for t in tug_potentials if t['id'] in selected_tugs]) if selected_tugs else 0.0
                continue

            # Check if requirement met
            if accumulated_hp >= hp_req:
                if len(selected_tugs) <= max_tugs:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=shared_start_time
                    ), algorithm_data
                else:
                    # Too many tugs, try smaller ones by clearing and re-sorting if necessary
                    # but for this greedy step, we break to next task
                    break
                    
            if len(selected_tugs) >= max_tugs:
                break

    return None, algorithm_data