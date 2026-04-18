import math
from typing import List, Dict, Union, Tuple

class AppendTaskOperator:
    def __init__(self, tugboat_ids, task_id, start_time):
        self.tugboat_ids = tugboat_ids
        self.task_id = task_id
        self.start_time = start_time

def global_bottleneck_aware_lookahead_f2c8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Heuristic that prioritizes tasks based on temporal density (bottlenecks) 
    and assigns tugboats using a 'Minimum Opportunity Cost' logic.
    """
    # 1. Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Calculate Current Tugboat States
    tug_info = {} # k: (last_node, available_time, fuel_spent)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        route = solution.routes[k]
        home_base = tug_base_map[k]
        f_spent = 0.0
        if not route:
            tug_info[k] = (home_base, 0.0, 0.0)
        else:
            base_usage[home_base] += 1
            curr_node = home_base
            curr_time = 0.0
            for t_id in route:
                idx = t_id - 1
                travel_key = f"{curr_node}_{t_id}"
                travel_time = time_matrix.get(travel_key, 0)
                f_spent += travel_time * tug_beta[k] * tug_hp[k]
                f_spent += service_time[idx] * tug_alpha[k] * tug_hp[k]
                curr_time += travel_time
                curr_node = t_id
                curr_time += service_time[idx]
            tug_info[k] = (curr_node, curr_time, f_spent)

    # 3. Global Bottleneck Analysis (Task Density)
    # Count how many tasks overlap in time to find "hot zones"
    task_density = []
    for t_id in uncompleted:
        idx = t_id - 1
        overlaps = 0
        for other_id in uncompleted:
            o_idx = other_id - 1
            if not (tw_upper[idx] < tw_lower[o_idx] or tw_lower[idx] > tw_upper[o_idx]):
                overlaps += 1
        
        # Priority: High density (bottleneck), then tight slack, then early window
        slack = max(0.1, tw_upper[idx] - tw_lower[idx])
        priority_score = (overlaps * 5.0) + (10.0 / slack) - (tw_lower[idx] * 0.1)
        task_density.append((priority_score, t_id))
    
    task_density.sort(key=lambda x: x[0], reverse=True)

    # 4. Assignment with Opportunity Cost
    for _, task_id in task_density:
        idx = task_id - 1
        candidates = []
        
        for k in range(num_tugboats):
            last_node, avail_time, f_spent = tug_info[k]
            home_base = tug_base_map[k]
            dest_node = num_tasks + abs(home_base)
            
            # Base capacity check
            if not solution.routes[k] and base_usage[home_base] >= base_capacity[abs(home_base)-1]:
                continue
            
            # Spatio-temporal feasibility
            travel_key = f"{last_node}_{task_id}"
            t_to_task = time_matrix.get(travel_key, 1e6)
            arr_time = avail_time + t_to_task
            start_t = max(arr_time, tw_lower[idx])
            
            if start_t > tw_upper[idx]: continue
            
            return_key = f"{task_id}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            if start_t + service_time[idx] + t_return > planning_horizon: continue
            
            # Fuel check
            f_needed = (t_to_task * tug_beta[k] * tug_hp[k]) + \
                       (service_time[idx] * tug_alpha[k] * tug_hp[k]) + \
                       (t_return * tug_beta[k] * tug_hp[k])
            if f_spent + f_needed > tug_fuel_cap[k]: continue
            
            # Opportunity Cost: 
            # 1. HP Overkill (don't use big tugs for small tasks)
            # 2. Idle time (efficiency)
            # 3. Distance from home (prefer tugs closer to their base loop)
            hp_overkill = max(0, tug_hp[k] - task_min_hp[idx])
            idle = start_t - arr_time
            cost_score = (start_t * 10) + (hp_overkill / 1000.0) + (idle * 2.0)
            
            candidates.append({
                'id': k,
                'start': start_t,
                'cost': cost_score,
                'hp': tug_hp[k],
                't_return': t_return
            })
            
        if not candidates: continue
        
        # Sort by the opportunity cost score
        candidates.sort(key=lambda x: x['cost'])
        
        assigned_tugs = []
        current_hp = 0.0
        required_start = 0.0
        
        for cand in candidates:
            assigned_tugs.append(cand['id'])
            current_hp += cand['hp']
            required_start = max(required_start, cand['start'])
            
            if current_hp >= task_min_hp[idx]:
                if len(assigned_tugs) <= task_max_tugs[idx]:
                    # Final multi-tug synchronization check
                    is_valid = True
                    for tid in assigned_tugs:
                        # Ensure synchronized start doesn't push return past horizon
                        hb = tug_base_map[tid]
                        dn = num_tasks + abs(hb)
                        return_key = f"{task_id}_{dn}"
                        if required_start + service_time[idx] + time_matrix.get(return_key, 1e6) > planning_horizon:
                            is_valid = False
                            break
                    
                    if is_valid:
                        return AppendTaskOperator(
                            tugboat_ids=assigned_tugs,
                            task_id=task_id,
                            start_time=required_start
                        ), algorithm_data
                break # Failed HP or Max Tug constraint for this task
            if len(assigned_tugs) >= task_max_tugs[idx]:
                break

    return None, algorithm_data