from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def proximity_hp_efficiency_f7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    PHE (Proximity-HP-Efficiency) Heuristic:
    Focuses on matching tugboat horsepower capabilities with task requirements while 
    minimizing 'displacement' fuel (transit fuel) and optimizing speed levels.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1000.0)

    def get_route_timing(tug_id: int, pos: int) -> Tuple[float, int, int]:
        """Returns (ready_time, prev_node, next_node)"""
        route = sol.routes[tug_id]
        if pos == 0:
            return 0.0, 0, (route[0] if route else num_tasks + 1)
        
        prev_task = route[pos-1]
        start_t = sol.task_start_times[prev_task]
        v_s = speed_vals[sol.task_service_speeds[prev_task]]
        d_s = ps['task_service_distance'][prev_task-1]
        ready_t = start_t + (d_s / v_s)
        
        next_node = route[pos] if pos < len(route) else num_tasks + 1
        return ready_t, prev_task, next_node

    # Sort tasks by a combination of HP demand and TW tightness
    task_rank = []
    for t_id in unsolved:
        hp_req = ps['task_min_horsepower'][t_id-1]
        tw_w = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        # Score prioritizing high HP and tight windows
        rank_score = (hp_req / 1000.0) - (tw_w * 2.0)
        task_rank.append((rank_score, t_id))
    task_rank.sort(key=lambda x: x[0], reverse=True)

    for _, t_id in task_rank:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        # Find feasible insertions for all tugs
        tug_candidates = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            for p in range(len(sol.routes[k]) + 1):
                ready_t, prev_n, next_n = get_route_timing(k, p)
                d_to = get_dist(prev_n, t_id)
                
                # Check if we can reach the task within TW using any speed
                min_transit_t = d_to / speed_vals[2]
                if ready_t + min_transit_t > tw_u:
                    continue
                
                # Calculate best speed level to arrive exactly at tw_l (if possible) or as early as possible
                best_l_to = 0
                for l in [0, 1, 2]:
                    if ready_t + (d_to / speed_vals[l]) <= tw_u:
                        best_l_to = l # Prefer slower speeds for fuel
                    else:
                        break
                
                arr_t = ready_t + (d_to / speed_vals[best_l_to])
                start_t = max(arr_t, tw_l)
                
                # Check feasibility for next node in route
                if next_n <= num_tasks:
                    # must reach next_n by its fixed start time
                    next_start = sol.task_start_times[next_n]
                    # We need to find if there's a service speed + transit speed that works
                    found_feasible_link = False
                    for l_serv in [0, 1]:
                        dur = d_serv / speed_vals[l_serv]
                        if start_t + dur + (get_dist(t_id, next_n) / speed_vals[2]) <= next_start:
                            found_feasible_link = True
                            break
                    if not found_feasible_link: continue

                # If we get here, tug k at position p is a candidate
                # Score based on HP efficiency: don't waste big tugs on small tasks
                hp_eff = hp_k / min_hp if hp_k >= min_hp else (hp_k / min_hp) * 0.5
                fuel_est = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[best_l_to]**2 / 1000.0)
                tug_candidates.append({
                    'k': k, 'p': p, 'start_t': start_t, 'l_to': best_l_to, 
                    'hp': hp_k, 'score': fuel_est * hp_eff
                })

        if not tug_candidates:
            continue

        tug_candidates.sort(key=lambda x: x['score'])

        # Try to form a team
        selected = []
        current_hp = 0.0
        for cand in tug_candidates:
            # Avoid using the same tugboat twice in one team
            if any(s['k'] == cand['k'] for s in selected): continue
            
            selected.append(cand)
            current_hp += cand['hp']
            if current_hp >= min_hp: break
            if len(selected) >= max_tugs: break

        if current_hp >= min_hp:
            # Synchronize start time
            sync_start = max(s['start_t'] for s in selected)
            if sync_start <= tw_u:
                # Pick service speed: medium (1) if time allows, else slow (0) to save fuel
                # Check if medium speed is feasible for the whole team
                l_serv = 1
                is_med_feasible = True
                for s in selected:
                    _, _, next_n = get_route_timing(s['k'], s['p'])
                    dur = d_serv / speed_vals[1]
                    if sync_start + dur > ps['planning_horizon']: is_med_feasible = False; break
                    if next_n <= num_tasks:
                        if sync_start + dur + (get_dist(t_id, next_n) / speed_vals[2]) > sol.task_start_times[next_n]:
                            is_med_feasible = False; break
                
                if not is_med_feasible: l_serv = 0
                
                # Determine transit_from speeds (default to slow)
                l_from_list = []
                for s in selected:
                    _, _, next_n = get_route_timing(s['k'], s['p'])
                    if next_n <= num_tasks:
                        # Find slowest speed to reach next task
                        l_f = 2
                        for lf_test in [0, 1, 2]:
                            if sync_start + (d_serv/speed_vals[l_serv]) + (get_dist(t_id, next_n)/speed_vals[lf_test]) <= sol.task_start_times[next_n]:
                                l_f = lf_test
                                break
                        l_from_list.append(l_f)
                    else:
                        l_from_list.append(0)

                op = InsertTaskOperator(
                    tugboat_ids=[s['k'] for s in selected],
                    task_id=t_id,
                    positions=[s['p'] for s in selected],
                    start_time=sync_start,
                    service_speed=l_serv,
                    transit_speeds_to=[s['l_to'] for s in selected],
                    transit_speeds_from=l_from_list
                )
                
                try:
                    if validate(op.run(sol)):
                        return op, {}
                except:
                    continue

    return None, {}