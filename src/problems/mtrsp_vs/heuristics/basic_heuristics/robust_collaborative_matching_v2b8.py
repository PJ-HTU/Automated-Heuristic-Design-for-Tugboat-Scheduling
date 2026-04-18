import math
import random
from typing import List, Dict, Union, Optional, Tuple

def robust_collaborative_matching_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust heuristic that prioritizes feasibility by strictly checking fuel, 
    time windows, and depot-return constraints before suggesting an assignment.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    solution = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    speed_vals = problem_state['speed_values'] # [6.0, 10.0, 15.0]
    dist_mat = problem_state['distance_matrix']
    horizon = problem_state['planning_horizon']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Tugboat State (Current fuel used, time, and position)
    tug_times = [0.0] * num_tugs
    tug_fuel_spent = [0.0] * num_tugs
    tug_nodes = [-1] * num_tugs # -1 is start depot
    
    for k in range(num_tugs):
        route = solution.routes[k]
        curr_fuel = 0.0
        curr_time = 0.0
        prev_node = -1
        
        for task_id in route:
            # Transit to task
            node_key = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
            d_trans = dist_mat.get(node_key, 0.0)
            t_speed_idx = solution.transit_speeds.get((k, prev_node, task_id), 1)
            
            # Transit Fuel: beta * HP * dist * (v^2 / 1000)
            curr_fuel += tug_beta[k] * tug_hp[k] * d_trans * (speed_vals[t_speed_idx]**2 / 1000.0)
            curr_time = max(curr_time + (d_trans / speed_vals[t_speed_idx]), solution.task_start_times[task_id])
            
            # Service
            s_speed_idx = solution.task_service_speeds[task_id]
            s_dist = task_dist[task_id-1]
            # Service Fuel: alpha * HP * dist * (v^2 / 1000)
            curr_fuel += tug_alpha[k] * tug_hp[k] * s_dist * (speed_vals[s_speed_idx]**2 / 1000.0)
            curr_time += (s_dist / speed_vals[s_speed_idx])
            prev_node = task_id
            
        tug_times[k] = curr_time
        tug_fuel_spent[k] = curr_fuel
        tug_nodes[k] = prev_node

    # 4. Search for Best Feasible Task
    best_op = None
    min_cost = float('inf')
    
    # Sort tasks by urgency (lower time window bound)
    unsolved_tasks.sort(key=lambda x: task_tw_l[x-1])
    
    for task_id in unsolved_tasks[:10]: # Check most urgent 10
        # Try different service speeds (prefer medium for fuel/time balance)
        for s_speed_idx in [1, 0, 2]:
            s_time = task_dist[task_id-1] / speed_vals[s_speed_idx]
            s_fuel_coeff = (speed_vals[s_speed_idx]**2 / 1000.0)
            
            candidates = []
            for k in range(num_tugs):
                prev_node = tug_nodes[k]
                node_key = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
                d_trans = dist_mat.get(node_key, 0.0)
                
                # Try transit speeds (fastest first to check time feasibility)
                for t_speed_idx in [2, 1, 0]:
                    t_time = d_trans / speed_vals[t_speed_idx]
                    arrival = tug_times[k] + t_time
                    
                    if arrival <= task_tw_u[task_id-1]:
                        # Potential start time
                        potential_start = max(arrival, task_tw_l[task_id-1])
                        finish_time = potential_start + s_time
                        
                        # Check depot return feasibility (Time)
                        d_return = dist_mat.get(f"{task_id}_{num_tasks+1}", 0.0)
                        return_time = finish_time + (d_return / speed_vals[1]) # assume med speed return
                        
                        if return_time <= horizon:
                            # Check Fuel
                            t_fuel = tug_beta[k] * tug_hp[k] * d_trans * (speed_vals[t_speed_idx]**2 / 1000.0)
                            s_fuel = tug_alpha[k] * tug_hp[k] * task_dist[task_id-1] * s_fuel_coeff
                            r_fuel = tug_beta[k] * tug_hp[k] * d_return * (speed_vals[1]**2 / 1000.0)
                            
                            if tug_fuel_spent[k] + t_fuel + s_fuel + r_fuel <= tug_fuel_cap[k]:
                                candidates.append({
                                    'k': k, 
                                    'start': potential_start, 
                                    't_speed': t_speed_idx,
                                    'hp': tug_hp[k],
                                    'fuel': t_fuel + s_fuel
                                })
                                break # Found a feasible transit for this tug
            
            # HP Matching: Greedily pick tugs with minimal excess HP
            candidates.sort(key=lambda x: x['hp'])
            selected_tugs = []
            total_hp = 0.0
            actual_start = 0.0
            
            for cand in candidates:
                selected_tugs.append(cand['k'])
                total_hp += cand['hp']
                actual_start = max(actual_start, cand['start'])
                
                if total_hp >= task_min_hp[task_id-1]:
                    if len(selected_tugs) <= task_max_tugs[task_id-1]:
                        # Feasible Group Found
                        cost = actual_start + (total_hp - task_min_hp[task_id-1]) * 0.01
                        if cost < min_cost:
                            min_cost = cost
                            t_speeds = [next(c['t_speed'] for c in candidates if c['k'] == tid) for tid in selected_tugs]
                            best_op = AppendTaskOperator(
                                tugboat_ids=selected_tugs,
                                task_id=task_id,
                                start_time=actual_start,
                                service_speed=s_speed_idx,
                                transit_speeds_to=t_speeds
                            )
                    break
            if best_op: break
        if best_op: break

    return (best_op, algorithm_data) if best_op else (None, algorithm_data)