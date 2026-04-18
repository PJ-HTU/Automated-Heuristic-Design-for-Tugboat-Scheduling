import random
from typing import List, Dict, Union, Tuple

def robust_synergy_greedy_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes feasibility.
    Fixes:
    - Correct node mapping for base origins and destinations.
    - Strict fuel capacity checks including return-to-base legs.
    - Synchronized start times for collaborative tasks.
    - Planning horizon and time window validation.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment'] # List of negative integers
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of each tugboat
    tug_times = [0.0] * num_tugboats
    tug_pos = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    base_usage = {} # How many tugboats dispatched from each base

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        curr_p = home_base
        curr_t = 0.0
        spent_f = 0.0
        
        if route:
            base_usage[home_base] = base_usage.get(home_base, 0) + 1
            for task_id in route:
                # Transit
                leg = f"{curr_p}_{task_id}"
                t_travel = time_matrix.get(leg, 1e6)
                arrival = curr_t + t_travel
                # Start time is stored in solution
                st = current_sol.task_start_times[task_id]
                
                # Fuel: Transit + Service
                spent_f += beta[k] * tug_hp[k] * t_travel
                spent_f += alpha[k] * tug_hp[k] * service_times[task_id - 1]
                
                curr_t = st + service_times[task_id - 1]
                curr_p = task_id
                
        tug_times[k] = curr_t
        tug_pos[k] = curr_p
        tug_fuel[k] = spent_f

    # 4. Prioritize tasks: High HP and Narrow Time Windows
    task_priorities = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        urgency = 1.0 / (tw_upper[idx] - tw_lower[idx] + 0.1)
        hp_weight = task_min_hp[idx]
        task_priorities.append((hp_weight * urgency, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)

    # 5. Greedy Search
    for _, task_id in task_priorities:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base[k]
            # Check base capacity if tugboat is not yet used
            if not current_sol.routes[k]:
                if base_usage.get(home_base, 0) >= base_capacity[abs(home_base)-1]:
                    continue
            
            # Distance to task
            travel_key = f"{tug_pos[k]}_{task_id}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            earliest_arrival = tug_times[k] + t_travel
            
            if earliest_arrival > tw_upper[t_idx]:
                continue
            
            # Theoretical start (might be delayed by other tugboats in collaboration)
            potential_start = max(earliest_arrival, tw_lower[t_idx])
            
            # Crucial: Check if return to base is possible after this task
            # Destination node: n - b (where b is negative)
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            
            # Estimate fuel if this was the last task
            f_transit = beta[k] * tug_hp[k] * t_travel
            f_service = alpha[k] * tug_hp[k] * service_times[t_idx]
            f_return = beta[k] * tug_hp[k] * t_return
            
            if tug_fuel[k] + f_transit + f_service + f_return <= fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'arrival': earliest_arrival,
                    'cost': t_travel + max(0, tw_lower[t_idx] - earliest_arrival)
                })
        
        if not candidates:
            continue
            
        # Sort by cost (efficiency)
        candidates.sort(key=lambda x: x['cost'])
        
        # Try to build a team
        team = []
        team_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            team.append(cand['id'])
            team_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            
            if team_hp >= req_hp:
                break
        
        if team_hp >= req_hp and len(team) <= task_max_tugs[t_idx]:
            final_start = max(max_arrival, tw_lower[t_idx])
            
            # Final verification of time and fuel for the whole team
            feasible_team = True
            for k_id in team:
                # Time check
                finish_time = final_start + service_times[t_idx]
                dest_node = num_tasks + abs(tug_base[k_id])
                ret_key = f"{task_id}_{dest_node}"
                t_ret = time_matrix.get(ret_key, 1e6)
                
                if finish_time + t_ret > planning_horizon:
                    feasible_team = False; break
                
                # Fuel check with synchronized start
                leg_key = f"{tug_pos[k_id]}_{task_id}"
                t_tran = time_matrix[leg_key]
                # Note: tugboat might wait at the task entrance, fuel for waiting is not explicitly 
                # modeled in fuel constraint C14, but we include transit/service/return.
                f_total = tug_fuel[k_id] + (beta[k_id] * tug_hp[k_id] * t_tran) + \
                          (alpha[k_id] * tug_hp[k_id] * service_times[t_idx]) + \
                          (beta[k_id] * tug_hp[k_id] * t_ret)
                
                if f_total > fuel_cap[k_id]:
                    feasible_team = False; break
            
            if feasible_team:
                return AppendTaskOperator(
                    tugboat_ids=team,
                    task_id=task_id,
                    start_time=final_start
                ), algorithm_data

    return None, algorithm_data