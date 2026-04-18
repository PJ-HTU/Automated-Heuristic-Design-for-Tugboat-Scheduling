from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_density_regret_x7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Density Regret (STDR):
    1. Identifies 'bottleneck' tasks by calculating the density of feasible tugboats for each unsolved task.
    2. Prioritizes tasks with high scarcity (few capable tugboats) and high horsepower demand.
    3. For selected tasks, it searches for the optimal multi-tugboat combination by balancing 
       immediate fuel consumption against 'residual flexibility' (remaining time and fuel).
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
        return dist_mat.get(key, 0.0)

    def get_tug_state(k: int) -> tuple[int, float, float]:
        """Returns (last_node, ready_time, fuel_spent)"""
        route = sol.routes[k]
        if not route:
            return 0, 0.0, 0.0
        
        fuel = 0.0
        curr = 0
        time = 0.0
        for task in route:
            d_to = get_dist(curr, task)
            l_to = sol.transit_speeds.get((k, curr, task), 1)
            fuel += ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
            
            arr_t = time + (d_to / speed_vals[l_to])
            start_t = max(arr_t, ps['task_time_window_lower'][task-1])
            
            d_serv = ps['task_service_distance'][task-1]
            l_serv = sol.task_service_speeds[task]
            fuel += ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            
            time = start_t + (d_serv / speed_vals[l_serv])
            curr = task
        return curr, time, fuel

    tug_states = [get_tug_state(k) for k in range(num_tugs)]

    # Step 1: Calculate Task Scarcity (Density)
    task_scarcity = {}
    for t_id in unsolved:
        feasible_count = 0
        min_hp = ps['task_min_horsepower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        
        for k in range(num_tugs):
            last_n, ready_t, fuel_spent = tug_states[k]
            # Optimistic check: can tug k reach task t_id at max speed?
            min_transit = get_dist(last_n, t_id) / speed_vals[2]
            if ready_t + min_transit <= tw_u and fuel_spent < ps['tugboat_fuel_capacity'][k]:
                feasible_count += 1
        
        # Scarcity score: inverse of feasible tugs + normalized HP demand
        hp_factor = min_hp / (ps['avg_task_hp_demand'] if ps['avg_task_hp_demand'] > 0 else 1.0)
        task_scarcity[t_id] = (1.0 / (feasible_count + 0.1)) * 5.0 + hp_factor

    # Step 2: Evaluate tasks in order of scarcity
    sorted_unsolved = sorted(unsolved, key=lambda x: task_scarcity[x], reverse=True)
    
    for t_id in sorted_unsolved[:10]:
        min_hp_req = ps['task_min_horsepower'][t_id - 1]
        max_t_req = ps['task_max_tugs'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        # Find best insertion for each tugboat for this specific task
        tug_options = []
        for k in range(num_tugs):
            last_n, ready_t, fuel_spent = tug_states[k]
            best_k_score = float('inf')
            best_k_params = None
            
            # Try speed combinations
            for l_to in [1, 2, 0]: # Med, Fast, Slow
                arr_t = ready_t + (get_dist(last_n, t_id) / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                for l_serv in [0, 1]: # Slow, Med service
                    start_t = max(arr_t, tw_l)
                    end_t = start_t + (d_serv / speed_vals[l_serv])
                    if end_t > ps['planning_horizon']: continue
                    
                    # Estimate fuel
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * get_dist(last_n, t_id) * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * get_dist(t_id, num_tasks + 1) * (speed_vals[1]**2 / 1000.0)
                    
                    if fuel_spent + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Score: Cost + Time penalty
                    score = (f_to + f_serv) + (end_t * 5.0)
                    if score < best_k_score:
                        best_k_score = score
                        best_k_params = {'l_to': l_to, 'l_serv': l_serv, 'start_t': start_t, 'fuel': f_to + f_serv}
            
            if best_k_params:
                tug_options.append((best_k_score, k, best_k_params))
        
        # Build the team
        tug_options.sort()
        selected_tugs = []
        current_hp = 0.0
        max_start = 0.0
        
        for _, k, params in tug_options:
            selected_tugs.append(k)
            current_hp += ps['tugboat_horsepower'][k]
            max_start = max(max_start, params['start_t'])
            
            if current_hp >= min_hp_req:
                # Found a potential team
                if len(selected_tugs) <= max_t_req:
                    # Final check on synced start time
                    if max_start <= tw_u:
                        # Determine service speed (use the highest one requested by team members for safety)
                        final_l_serv = max(tug_options[i][2]['l_serv'] for i in range(len(selected_tugs)))
                        
                        op = InsertTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            positions=[len(sol.routes[k]) for k in selected_tugs],
                            start_time=max_start,
                            service_speed=final_l_serv,
                            transit_speeds_to=[tug_options[i][2]['l_to'] for i in range(len(selected_tugs))],
                            transit_speeds_from=[1] * len(selected_tugs) # Default med to depot
                        )
                        try:
                            if validate(op.run(sol)):
                                return op, {}
                        except:
                            continue
                break # Only try the best scoring combination for this task

    return None, {}