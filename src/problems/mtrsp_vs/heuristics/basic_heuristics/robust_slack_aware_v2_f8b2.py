from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple
import math

def robust_slack_aware_v2_f8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Robust Slack-Aware Heuristic:
    1. Uses a dynamic urgency score (Time Window + Spatial Distance).
    2. Evaluates multiple tugboat team configurations instead of just the 'closest'.
    3. Fully explores the speed level space (0, 1, 2) for both transit and service.
    4. Implements a cost-to-benefit ratio to select the best insertion.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    validate = ps['validation_solution']
    get_ps = ps['get_problem_state']
    
    speed_vals = ps['speed_values']
    tw_lower = ps['task_time_window_lower']
    tw_upper = ps['task_time_window_upper']
    task_d_serv = ps['task_service_distance']
    tug_hp = ps['tugboat_horsepower']
    planning_h = ps['planning_horizon']

    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return ps['distance_matrix'].get(key, 1000.0)

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0, 0.0 # node, ready_time, fuel_used
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t, 0.0 # Fuel tracking is handled by validation_solution

    # 1. Improved Task Urgency: Combine TW slack and earliest possible arrival
    task_candidates = []
    for t_id in unsolved_tasks:
        # Static slack
        tw_width = tw_upper[t_id-1] - tw_lower[t_id-1]
        # Urgency: tasks ending sooner are more critical
        urgency = tw_upper[t_id-1] 
        # Spatial factor: distance from all available tugs (avg)
        avg_dist = sum(get_dist(get_tug_info(k)[0], t_id) for k in range(num_tugs)) / num_tugs
        
        # Score: Lower is more urgent
        priority_score = (tw_width * 0.4) + (urgency * 0.4) + (avg_dist / speed_vals[1] * 0.2)
        task_candidates.append((priority_score, t_id))
    
    task_candidates.sort()
    top_n = kwargs.get('top_n_tasks', 5)
    
    best_overall_op = None
    best_overall_efficiency = float('inf')

    # 2. Evaluate top tasks with more flexible team building
    for _, task_id in task_candidates[:top_n]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Calculate tugboat suitability for THIS specific task
        tug_scores = []
        for k in range(num_tugs):
            last_node, ready_t, _ = get_tug_info(k)
            dist = get_dist(last_node, task_id)
            earliest_arr = ready_t + (dist / speed_vals[2]) # at max speed
            
            if earliest_arr > tw_upper[task_id-1]:
                continue # Cannot reach even at max speed
            
            # Score tugs by arrival time and HP efficiency
            # We prefer tugs that arrive early but don't over-provide HP excessively
            suitability = earliest_arr + (tug_hp[k] / 1000.0)
            tug_scores.append((suitability, k))
        
        tug_scores.sort()
        
        # Try a few different team sizes if possible
        potential_teams = []
        current_team = []
        current_hp = 0.0
        for _, k in tug_scores:
            current_team.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req:
                potential_teams.append(list(current_team))
                if len(current_team) >= max_t_req:
                    break
        
        # 3. Evaluate each team and speed combination
        for team in potential_teams:
            # Check all speed levels for transit and service
            for l_to in [0, 1, 2]:
                for l_serv in [0, 1, 2]:
                    max_arrival = 0.0
                    for k in team:
                        lnode, rdy, _ = get_tug_info(k)
                        max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    if start_t > tw_upper[task_id-1]: continue
                    if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue

                    op = InsertTaskOperator(
                        tugboat_ids=team,
                        task_id=task_id,
                        positions=[len(sol.routes[k]) for k in team],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(team),
                        transit_speeds_from=[1] * len(team) # Default return to depot
                    )

                    try:
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            stats = get_ps(new_sol)
                            new_cost = stats['total_cost']
                            # Metric: Cost per HP-hour of service provided (efficiency)
                            # Or simply the total cost since the penalty weight is huge
                            if new_cost < best_overall_efficiency:
                                best_overall_efficiency = new_cost
                                best_overall_op = op
                                # If we found a very efficient solution, we can stop early to save time
                                if l_to == 0 and l_serv == 0 and len(team) == 1:
                                    return op, {}
                    except:
                        continue

        if best_overall_op:
            return best_overall_op, {}

    return None, {}