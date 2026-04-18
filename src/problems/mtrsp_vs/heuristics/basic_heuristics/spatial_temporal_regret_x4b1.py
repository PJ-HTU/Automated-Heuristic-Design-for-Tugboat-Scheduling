from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_regret_x4b1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Reachability Regret Heuristic:
    1. Identifies tasks with the fewest feasible tugboat assignments (bottlenecks).
    2. Uses a synchronized multi-tug arrival logic for collaborative tasks.
    3. Optimizes speed levels by searching for the 'Fuel-Sparsity' frontier.
    4. Prioritizes tasks that are geographically isolated or have narrow time windows.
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

    def get_tug_state(k: int) -> Tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0
        last_t = route[-1]
        # Finish time at last task
        v_s = speed_vals[sol.task_service_speeds[last_t]]
        d_s = ps['task_service_distance'][last_t-1]
        finish_t = sol.task_start_times[last_t] + (d_s / v_s)
        return last_t, finish_t

    # Analyze Tugboat availability for each unsolved task
    task_feasibility_profiles = []
    
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_state(k)
            d_to = get_dist(last_node, t_id)
            
            # Check if reachable at fastest speed
            min_transit_t = d_to / speed_vals[2]
            if ready_t + min_transit_t > tw_u:
                continue
                
            # Calculate best insertion for this specific tug
            best_tug_score = float('inf')
            best_tug_cfg = None
            
            # Try speeds (prefer slow/medium if feasible)
            for l_to in [1, 0, 2]:
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                for l_serv in [1, 0, 2]:
                    t_serv = ps['task_service_distance'][t_id-1] / speed_vals[l_serv]
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    # Fuel cost
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * ps['task_service_distance'][t_id-1] * (speed_vals[l_serv]**2 / 1000.0)
                    
                    # Heuristic cost: fuel + time penalty
                    score = (f_to + f_serv) + (start_t * 10.0)
                    if score < best_tug_score:
                        best_tug_score = score
                        best_tug_cfg = {'k': k, 'l_to': l_to, 'l_serv': l_serv, 'start_t': start_t, 'cost': f_to + f_serv}
            
            if best_tug_cfg:
                tug_options.append(best_tug_cfg)
        
        # Determine if task is solvable and calculate regret
        tug_options.sort(key=lambda x: x['cost'])
        
        feasible_combos = []
        # Simple Greedy Combination to find best multi-tug or single-tug set
        current_hp = 0
        selected_tugs = []
        total_cost = 0
        max_start_t = 0
        
        for opt in tug_options:
            selected_tugs.append(opt)
            current_hp += ps['tugboat_horsepower'][opt['k']]
            total_cost += opt['cost']
            max_start_t = max(max_start_t, opt['start_t'])
            if current_hp >= min_hp:
                if len(selected_tugs) <= max_tugs:
                    feasible_combos.append({
                        'tugs': [o['k'] for o in selected_tugs],
                        'cost': total_cost,
                        'start_t': max_start_t,
                        'l_serv': selected_tugs[0]['l_serv'], # Simplified: use first tug's speed
                        'l_tos': [o['l_to'] for o in selected_tugs]
                    })
                break
        
        if feasible_combos:
            # Calculate a 'Difficulty' score: Inverse of tug options + TW tightness
            reachability = len(tug_options)
            tw_tightness = 1.0 / (tw_u - tw_l + 0.1)
            difficulty = (1.0 / (reachability + 0.5)) * 100.0 + tw_tightness * 50.0
            
            task_feasibility_profiles.append({
                't_id': t_id,
                'difficulty': difficulty,
                'best_combo': feasible_combos[0]
            })

    if not task_feasibility_profiles:
        return None, {}

    # Sort by difficulty (highest first)
    task_feasibility_profiles.sort(key=lambda x: x['difficulty'], reverse=True)

    for profile in task_feasibility_profiles:
        combo = profile['best_combo']
        t_id = profile['t_id']
        
        # Determine return speed (favor slow to save fuel)
        l_froms = []
        for k_id in combo['tugs']:
            l_froms.append(0)
            
        op = InsertTaskOperator(
            tugboat_ids=combo['tugs'],
            task_id=t_id,
            positions=[len(sol.routes[k]) for k in combo['tugs']],
            start_time=combo['start_t'],
            service_speed=combo['l_serv'],
            transit_speeds_to=combo['l_tos'],
            transit_speeds_from=l_froms
        )
        
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}