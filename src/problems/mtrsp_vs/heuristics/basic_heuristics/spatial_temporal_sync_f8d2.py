from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_sync_f8d2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Synchronization Heuristic:
    1. Identifies tasks with high HP-density (HP required / available tugs in TW).
    2. Evaluates insertion points by minimizing a 'Total Impact' score (Fuel + Opportunity Cost of time).
    3. Specifically targets multi-tug synchronization by aligning arrival windows of the most 'proximate' tugboats.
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

    def get_route_timing(tug_id: int) -> List[Tuple[int, float, float]]:
        """Returns list of (task_id, start_time, end_time) for a tugboat."""
        times = []
        route = sol.routes[tug_id]
        for t in route:
            s_t = sol.task_start_times[t]
            d_s = ps['task_service_distance'][t-1]
            v_s = speed_vals[sol.task_service_speeds[t]]
            times.append((t, s_t, s_t + (d_s / v_s)))
        return times

    # 1. Calculate Task Priority (HP Demand vs. Temporal Availability)
    task_priorities = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        min_hp = ps['task_min_horsepower'][t_id-1]
        
        # Count how many tugboats could potentially reach this task in its TW
        reach_count = 0
        for k in range(num_tugs):
            # Simple check: can tug k reach task from depot within TW upper?
            if (get_dist(0, t_id) / speed_vals[1]) <= tw_u:
                reach_count += 1
        
        # Difficulty = HP Demand / (Reachability * TW Width)
        hp_density = min_hp / (max(1, reach_count) * (tw_u - tw_l + 0.5))
        task_priorities.append((hp_density, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)

    # 2. Evaluate top tasks for synchronized insertion
    for _, t_id in task_priorities[:10]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # For each tug, find the best insertion position
        tug_insertion_options = []
        for k in range(num_tugs):
            route = sol.routes[k]
            timings = get_route_timing(k)
            
            for p in range(len(route) + 1):
                prev_node = route[p-1] if p > 0 else 0
                next_node = route[p] if p < len(route) else num_tasks + 1
                
                ready_t = timings[p-1][2] if p > 0 else 0.0
                deadline = sol.task_start_times[next_node] if p < len(route) else ps['planning_horizon']
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                
                # Find best speeds for this specific insertion
                best_tug_score = float('inf')
                best_cfg = None
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(3):
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        
                        # Must be able to reach next node before its start time
                        valid_l_from = -1
                        for lf in range(3):
                            if end_t + (d_from / speed_vals[lf]) <= deadline:
                                valid_l_from = lf
                                break
                        
                        if valid_l_from == -1: continue
                        
                        # Cost function: Fuel + Opportunity cost (time consumed)
                        f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_from * (speed_vals[valid_l_from]**2 / 1000.0)
                        
                        # Penalty for using up time in the planning horizon
                        time_impact = (end_t - ready_t) * 5.0 
                        score = f_to + f_serv + f_from + time_impact
                        
                        if score < best_tug_score:
                            best_tug_score = score
                            best_cfg = {'score': score, 'k': k, 'p': p, 'l_to': l_to, 'l_serv': l_serv, 'l_from': valid_l_from, 'arr_t': arr_t, 'start_t': start_t}
                
                if best_cfg:
                    tug_insertion_options.append(best_cfg)

        # 3. Try to form a team for the task
        # Sort options by individual score
        tug_insertion_options.sort(key=lambda x: x['score'])
        
        selected_configs = []
        accumulated_hp = 0.0
        max_start_t = 0.0
        
        for cfg in tug_insertion_options:
            # Check if this tug is already used in the team
            if any(c['k'] == cfg['k'] for c in selected_configs): continue
            
            selected_configs.append(cfg)
            accumulated_hp += ps['tugboat_horsepower'][cfg['k']]
            max_start_t = max(max_start_t, cfg['arr_t'], tw_l)
            
            if accumulated_hp >= min_hp:
                # Synchronize all tugs to the max_start_t
                if max_start_t > tw_u: break # Team is infeasible
                
                # Check if the synchronized start time is still feasible for all tugs' next nodes
                team_feasible = True
                for sc in selected_configs:
                    end_t = max_start_t + (d_serv / speed_vals[sc['l_serv']])
                    next_node = sol.routes[sc['k']][sc['p']] if sc['p'] < len(sol.routes[sc['k']]) else num_tasks + 1
                    deadline = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                    if end_t + (get_dist(t_id, next_node) / speed_vals[2]) > deadline:
                        team_feasible = False
                        break
                
                if team_feasible:
                    op = InsertTaskOperator(
                        tugboat_ids=[c['k'] for c in selected_configs],
                        task_id=t_id,
                        positions=[c['p'] for c in selected_configs],
                        start_time=max_start_t,
                        service_speed=selected_configs[0]['l_serv'], # Use same service speed for sync
                        transit_speeds_to=[c['l_to'] for c in selected_configs],
                        transit_speeds_from=[c['l_from'] for c in selected_configs]
                    )
                    if validate(op.run(sol)):
                        return op, {}
                
                if len(selected_configs) >= ps['task_max_tugs'][t_id-1]:
                    break

    return None, {}