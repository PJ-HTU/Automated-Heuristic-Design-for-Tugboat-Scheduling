from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def proactive_resource_aware_f7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Proactive Resource-Aware Heuristic:
    Focuses on tasks with high Horsepower requirements and tight windows.
    Uses a look-ahead approach to minimize 'idle gap' between tasks.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    get_ps = ps['get_problem_state']

    solved_tasks = set(sol.task_tugboats.keys())
    unsolved = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1000.0)

    # 1. Calculate Task Difficulty (HP Demand * Urgency)
    task_difficulty = []
    avg_tug_hp = sum(ps['tugboat_horsepower']) / num_tugs
    for t_id in unsolved:
        hp_req = ps['task_min_horsepower'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        tw_width = max(0.1, tw_u - tw_l)
        
        # Difficulty combines high HP needs with narrow windows and early deadlines
        difficulty = (hp_req / avg_tug_hp) * (1.0 / tw_width) * (ps['planning_horizon'] / (tw_l + 1.0))
        task_difficulty.append((difficulty, t_id))
    
    task_difficulty.sort(key=lambda x: x[0], reverse=True)

    # 2. Helper to find tugboat state at any position
    def get_tug_info_at_pos(k: int, pos: int) -> tuple[int, float]:
        route = sol.routes[k]
        if pos == 0:
            return 0, 0.0
        prev_task = route[pos-1]
        finish_t = sol.task_start_times[prev_task] + (ps['task_service_distance'][prev_task-1] / speed_vals[sol.task_service_speeds[prev_task]])
        return prev_task, finish_t

    # 3. Iterate through difficult tasks and find best insertion
    for _, task_id in task_difficulty[:10]:
        min_hp = ps['task_min_horsepower'][task_id - 1]
        max_tugs = ps['task_max_tugs'][task_id - 1]
        tw_l = ps['task_time_window_lower'][task_id - 1]
        tw_u = ps['task_time_window_upper'][task_id - 1]
        d_serv = ps['task_service_distance'][task_id - 1]

        # Find potential tugs and their best insertion positions
        tug_candidates = []
        for k in range(num_tugs):
            for p in range(len(sol.routes[k]) + 1):
                prev_node, ready_t = get_tug_info_at_pos(k, p)
                dist_to = get_dist(prev_node, task_id)
                
                # Check if we can reach the task within its window using any speed
                min_arr = ready_t + (dist_to / speed_vals[2])
                if min_arr <= tw_u:
                    # Score based on 'idle time' created and tug HP efficiency
                    # We prefer tugs that finish their previous task closer to this start time
                    wait_time = max(0, tw_l - min_arr)
                    score = wait_time + (dist_to / speed_vals[1])
                    tug_candidates.append({
                        'k': k, 'p': p, 'ready_t': ready_t, 'prev_node': prev_node, 
                        'dist_to': dist_to, 'score': score, 'hp': ps['tugboat_horsepower'][k]
                    })
        
        tug_candidates.sort(key=lambda x: x['score'])

        # Try to form a team from the best candidates
        team = []
        current_hp = 0.0
        for cand in tug_candidates:
            if cand['k'] not in [t['k'] for t in team]:
                team.append(cand)
                current_hp += cand['hp']
                if current_hp >= min_hp or len(team) >= max_tugs:
                    break
        
        if current_hp < min_hp:
            continue

        # 4. Optimize Team Speed and Timing
        # We try to find the lowest speed that still meets the time window
        best_op = None
        min_added_fuel = float('inf')

        for l_serv in [0, 1]: # Prefer slow/medium service for fuel
            t_serv = d_serv / speed_vals[l_serv]
            if tw_l + t_serv > ps['planning_horizon']: continue
            
            for l_to in [1, 2, 0]: # Try medium, then fast, then slow
                max_arrival = 0.0
                for member in team:
                    arrival = member['ready_t'] + (member['dist_to'] / speed_vals[l_to])
                    max_arrival = max(max_arrival, arrival)
                
                start_t = max(max_arrival, tw_l)
                if start_t > tw_u: continue
                if start_t + t_serv > ps['planning_horizon']: continue

                # Calculate fuel and check feasibility for the whole team
                try:
                    op = InsertTaskOperator(
                        tugboat_ids=[m['k'] for m in team],
                        task_id=task_id,
                        positions=[m['p'] for m in team],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(team),
                        transit_speeds_from=[1] * len(team)
                    )
                    
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Simple fuel estimate
                        added_fuel = 0
                        for m in team:
                            added_fuel += ps['tugboat_alpha'][m['k']] * m['hp'] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        
                        if added_fuel < min_added_fuel:
                            min_added_fuel = added_fuel
                            best_op = op
                            # Early exit if we found a good slow-speed solution
                            if l_to == 1 and l_serv == 0:
                                return best_op, {}
                except:
                    continue
        
        if best_op:
            return best_op, {}

    return None, {}