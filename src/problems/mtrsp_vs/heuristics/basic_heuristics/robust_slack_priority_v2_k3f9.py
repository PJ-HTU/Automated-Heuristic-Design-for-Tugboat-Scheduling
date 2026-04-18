from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2_k3f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Slack Priority heuristic with dynamic arrival times, flexible tugboat 
    team composition, and comprehensive speed evaluation to reduce performance variance.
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
    tug_alpha = ps['tugboat_alpha']
    tug_beta = ps['tugboat_beta']
    planning_h = ps['planning_horizon']

    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return ps['distance_matrix'].get(key, float('inf'))

    def get_tug_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Calculate Dynamic Slack
    # Slack = (Latest Start) - (Estimated Earliest Arrival from nearest capable tugboats)
    task_priorities = []
    for t_id in unsolved_tasks:
        min_hp_req = ps['task_min_horsepower'][t_id - 1]
        arrivals = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            # Use medium speed for estimation
            arr = ready_t + (get_dist(last_node, t_id) / speed_vals[1])
            arrivals.append(arr)
        
        # Sort arrivals to find when the HP requirement could potentially be met
        arrivals.sort()
        # Heuristic: use the arrival time of the 1st or 2nd tug as a proxy for team ready time
        est_ready = arrivals[0] 
        dynamic_slack = tw_upper[t_id-1] - max(est_ready, tw_lower[t_id-1])
        
        # Priority: Smallest dynamic slack, tie-break by earliest window upper bound
        task_priorities.append((dynamic_slack, tw_upper[t_id-1], t_id))
    
    task_priorities.sort()

    best_op = None
    best_eval_score = float('inf')
    
    # 2. Evaluate top candidates with more depth
    top_n_tasks = kwargs.get('top_n_tasks', 5)
    for _, _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Identify tugboats and their specific costs to reach this task
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            dist_to = get_dist(last_node, task_id)
            # Cost = time to arrive + small penalty for using high-power tugs for low-power tasks
            arrival_time = ready_t + (dist_to / speed_vals[1])
            if arrival_time > tw_upper[task_id-1]:
                continue
            tug_candidates.append((arrival_time, k))
        
        tug_candidates.sort()
        
        # Try different team sizes (from minimum needed up to max_t_req)
        potential_teams = []
        current_hp = 0.0
        temp_team = []
        for _, k in tug_candidates:
            temp_team.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req:
                potential_teams.append(list(temp_team))
                if len(temp_team) >= max_t_req:
                    break
        
        if not potential_teams:
            continue

        # 3. Optimize speeds for the best identified team
        # We check all service speeds and transit speeds
        for team in potential_teams:
            for l_serv in [0, 1, 2]:
                for l_to in [1, 2]: # Focus on medium/fast to meet windows
                    max_arrival = 0.0
                    for k in team:
                        lnode, rdy = get_tug_info(k)
                        max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    
                    # Feasibility
                    if start_t > tw_upper[task_id-1]: continue
                    duration = task_d_serv[task_id-1] / speed_vals[l_serv]
                    if start_t + duration > planning_h: continue
                    
                    # Evaluation: Fuel + "Opportunity Cost" (time)
                    # We prefer slower transit if it still fits, and lower horsepower teams
                    op = InsertTaskOperator(
                        tugboat_ids=team,
                        task_id=task_id,
                        positions=[len(sol.routes[k]) for k in team],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(team),
                        transit_speeds_from=[1] * len(team) # Return at medium speed
                    )
                    
                    try:
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            res = get_ps(new_sol)
                            # Evaluation score: Actual objective + 10.0 * end_time (to keep tugs available)
                            score = res['total_cost'] + 5.0 * (start_t + duration)
                            if score < best_eval_score:
                                best_eval_score = score
                                best_op = op
                    except:
                        continue
        
        # If we found a solid operator for one of the top priority tasks, return it
        if best_op:
            return best_op, {}

    return None, {}