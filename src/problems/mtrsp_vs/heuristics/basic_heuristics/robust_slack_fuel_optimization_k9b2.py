from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_fuel_optimization_k9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved heuristic that reduces performance variability by:
    1. Expanding the speed search space (including fast service speeds).
    2. Using a more robust scoring function (marginal fuel + time window impact).
    3. Dynamically evaluating multiple tugboat team compositions.
    4. Considering return-to-depot feasibility during insertion.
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

    def get_tug_end_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0 # Node 0 is start depot
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Prioritize tasks by Urgency and Slack
    # Normalized urgency (lower bound) + slack (width)
    task_priorities = []
    for t_id in unsolved_tasks:
        width = tw_upper[t_id-1] - tw_lower[t_id-1]
        # Urgency: tasks that must start early; Slack: tasks with narrow windows
        priority_score = tw_lower[t_id-1] + 1.5 * width 
        task_priorities.append((priority_score, t_id))
    task_priorities.sort()

    top_n_tasks = kwargs.get('top_n_tasks', 10)
    best_overall_op = None
    best_overall_score = float('inf')

    # 2. Evaluate candidates
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Candidate tugboats sorted by arrival time at medium speed
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_end_info(k)
            transit_dist = get_dist(last_node, task_id)
            arrival_med = ready_t + (transit_dist / speed_vals[1])
            if arrival_med <= tw_upper[task_id-1]:
                tug_candidates.append((arrival_med, k))
        
        tug_candidates.sort()
        
        # Try a few different team sizes if possible
        potential_teams = []
        current_team = []
        current_hp = 0.0
        for _, k in tug_candidates:
            current_team.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req:
                potential_teams.append(list(current_team))
                if len(current_team) >= max_t_req:
                    break
        
        if not potential_teams:
            continue

        # 3. Evaluate each team with different speed combinations
        for team in potential_teams:
            # We iterate transit speeds and service speeds
            for l_to in [0, 1, 2]:
                for l_serv in [0, 1, 2]:
                    # Determine earliest start time for the whole team
                    max_arrival = 0.0
                    for k in team:
                        lnode, rdy = get_tug_end_info(k)
                        max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    
                    # Feasibility check
                    if start_t > tw_upper[task_id-1]: continue
                    duration = task_d_serv[task_id-1] / speed_vals[l_serv]
                    if start_t + duration > planning_h: continue
                    
                    # Check return-to-depot feasibility (at medium speed at least)
                    dist_back = get_dist(task_id, num_tasks + 1)
                    if start_t + duration + (dist_back / speed_vals[1]) > planning_h:
                        continue

                    # Create operator
                    op = InsertTaskOperator(
                        tugboat_ids=team,
                        task_id=task_id,
                        positions=[len(sol.routes[k]) for k in team],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(team),
                        transit_speeds_from=[1] * len(team) # Default to medium for return
                    )
                    
                    try:
                        # Scoring: Combination of fuel increase and time window utilization
                        # Marginal Fuel Estimate: (Power_to * Dist_to + Power_serv * Dist_serv) * HP
                        # We use a simplified score to avoid calling validation/get_ps too many times
                        fuel_score = 0.0
                        for k in team:
                            # ρ_l = (v_l/10)^3. We use indices directly for approximation or pre-calc
                            rho_to = ps['speed_power_coefficients'][l_to]
                            rho_serv = ps['speed_power_coefficients'][l_serv]
                            lnode, _ = get_tug_end_info(k)
                            fuel_score += tug_hp[k] * (ps['tugboat_beta'][k] * get_dist(lnode, task_id) * rho_to + 
                                                       ps['tugboat_alpha'][k] * task_d_serv[task_id-1] * rho_serv)
                        
                        # Time score: penalize later starts to keep future windows open
                        time_score = (start_t - tw_lower[task_id-1]) * 50.0 
                        total_score = fuel_score + time_score
                        
                        if total_score < best_overall_score:
                            if validate(op.run(sol)):
                                best_overall_score = total_score
                                best_overall_op = op
                    except:
                        continue
        
        # Early exit if we found a high-quality feasible solution for a top priority task
        if best_overall_op and best_overall_score < 5000:
            return best_overall_op, {}

    return best_overall_op, {}