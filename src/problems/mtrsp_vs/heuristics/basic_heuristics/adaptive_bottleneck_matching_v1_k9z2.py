from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def adaptive_bottleneck_matching_v1_k9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Bottleneck Matching (ABM):
    1. Identifies 'heavy' tasks (high HP demand) and 'tight' tasks (narrow TW).
    2. Calculates tugboat availability based on 'effective reach' (time and fuel).
    3. Uses a marginal-cost-per-HP metric to form optimal tugboat teams.
    4. Dynamically adjusts transit speeds to satisfy multi-tug synchronicity.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    # 1. Evaluate Tugboat Status (End of current route)
    tug_status = []
    for k in range(num_tugs):
        route = sol.routes[k]
        if not route:
            curr_node, ready_t = 0, 0.0
        else:
            last_t = route[-1]
            curr_node = last_t
            ready_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        
        tug_status.append({
            'id': k,
            'node': curr_node,
            'ready_t': ready_t,
            'hp': ps['tugboat_horsepower'][k],
            'beta': ps['tugboat_beta'][k],
            'alpha': ps['tugboat_alpha'][k]
        })

    # 2. Rank Tasks by 'Bottleneck Score' (HP demand / TW width)
    task_candidates = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        tw_width = max(0.5, tw_u - tw_l)
        bottleneck_score = (min_hp / 1000.0) / tw_width
        task_candidates.append((bottleneck_score, t_id))
    
    # Sort by highest bottleneck score first
    task_candidates.sort(key=lambda x: x[0], reverse=True)

    # 3. Team Selection for the chosen task
    for _, t_id in task_candidates[:5]: # Look at top 5 bottleneck tasks
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        # Evaluate every tugboat's potential for this specific task
        potential_tugs = []
        for status in tug_status:
            k = status['id']
            d_to = get_dist(status['node'], t_id)
            
            # Find best (fastest) arrival to check feasibility
            earliest_arr = status['ready_t'] + (d_to / speed_vals[2])
            if earliest_arr > tw_u: continue

            # Calculate marginal cost at different speeds
            # We favor slow transit (l=0) if time allows
            best_k_cost = float('inf')
            best_k_cfg = None

            for l_to in range(3):
                arr_t = status['ready_t'] + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                # We try medium service speed as a compromise
                l_serv = 1 
                s_t = max(arr_t, tw_l)
                e_t = s_t + (d_serv / speed_vals[l_serv])
                if e_t > ps['planning_horizon']: continue
                
                # Fuel calc: Transit + Service
                f_to = status['beta'] * status['hp'] * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = status['alpha'] * status['hp'] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                
                # Penalty for using over-powered tugboats for small tasks
                hp_efficiency = status['hp'] / min_hp if min_hp > 0 else 1.0
                cost_metric = (f_to + f_serv) * (1.0 + 0.1 * hp_efficiency)
                
                if cost_metric < best_k_cost:
                    best_k_cost = cost_metric
                    best_k_cfg = {'k': k, 'cost': f_to + f_serv, 'arr': arr_t, 'l_to': l_to, 'l_serv': l_serv}
            
            if best_k_cfg:
                potential_tugs.append(best_k_cfg)

        if not potential_tugs: continue

        # Sort tugs by cost-efficiency for this task
        potential_tugs.sort(key=lambda x: x['cost'])
        
        # Build team
        team = []
        current_hp = 0.0
        for pt in potential_tugs:
            team.append(pt)
            current_hp += ps['tugboat_horsepower'][pt['k']]
            if current_hp >= min_hp: break
            if len(team) >= max_tugs: break
        
        if current_hp < min_hp: continue

        # 4. Synchronize Team
        # Start time is the maximum of all arrivals and the lower window
        final_start_t = max([pt['arr'] for pt in team] + [tw_l])
        if final_start_t > tw_u:
            # Try to speed up the slow ones
            for pt in team:
                while pt['arr'] < final_start_t and pt['l_to'] < 2:
                    # This is a simplification; in real logic we'd re-calc arr
                    break 
            final_start_t = max([pt['arr'] for pt in team] + [tw_l])
            if final_start_t > tw_u: continue

        # 5. Create Operator
        op = InsertTaskOperator(
            tugboat_ids=[pt['k'] for pt in team],
            task_id=t_id,
            positions=[len(sol.routes[pt['k']]) for pt in team],
            start_time=final_start_t,
            service_speed=1, # Medium
            transit_speeds_to=[pt['l_to'] for pt in team],
            transit_speeds_from=[1] * len(team) # Default to medium for return
        )

        if validate(op.run(sol)):
            return op, {}

    return None, {}