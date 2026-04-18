from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_slack_priority_v2_k3b9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved TimeWindowSlackPriority: 
    1. Uses a more robust urgency metric combining slack and deadline.
    2. Evaluates tugboat teams using a marginal cost function (fuel + time opportunity cost).
    3. Fully explores the speed level space (0, 1, 2) for both transit and service.
    4. Considers the impact on the return-to-depot trip.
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

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0, 0.0 # node, ready_time, total_fuel_used (approx)
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Improved Priority: Combination of slack and absolute deadline
    # Instances with early deadlines are prioritized even if slack is high.
    task_priorities = []
    for t_id in unsolved_tasks:
        slack = tw_upper[t_id-1] - tw_lower[t_id-1]
        urgency = tw_upper[t_id-1] 
        # Weighted rank: focus on tight windows and early tasks
        priority_score = 0.7 * slack + 0.3 * urgency
        task_priorities.append((priority_score, t_id))
    task_priorities.sort()

    best_op = None
    best_score = float('inf')
    
    # Limit search for efficiency but keep it broad enough for stability
    top_n_tasks = kwargs.get('top_n_tasks', 5)
    
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # 2. Evaluate tugboats based on marginal cost (Transit Fuel + Time Penalty)
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            d_to = get_dist(last_node, task_id)
            
            # Estimate best case arrival
            min_transit_t = d_to / speed_vals[2]
            if ready_t + min_transit_t > tw_upper[task_id-1]:
                continue
                
            # Cost factor: Fuel coefficient + proximity
            # We use medium speed (1) as the baseline for the candidate score
            transit_fuel_est = tug_beta[k] * tug_hp[k] * d_to * (speed_vals[1]**2 / 1000.0)
            time_penalty = max(0, ready_t + (d_to / speed_vals[1]) - tw_lower[task_id-1])
            score = transit_fuel_est + time_penalty * 50.0 
            tug_candidates.append((score, k))
        
        tug_candidates.sort()
        
        # Try different team sizes (from minimum needed up to max_t_req)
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
        
        # 3. Optimize over speeds for the best team
        for team in potential_teams:
            for l_serv in [0, 1, 2]:
                # For each team, we find the minimum transit speed required to be feasible
                # to minimize fuel, or use higher speed if it enables the task.
                for l_to in [0, 1, 2]:
                    max_arrival = 0.0
                    for k in team:
                        lnode, rdy = get_tug_info(k)
                        max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    
                    if start_t > tw_upper[task_id-1] + 1e-5: continue
                    if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h + 1e-5: continue
                    
                    # Create operator
                    positions = [len(sol.routes[k]) for k in team]
                    op = InsertTaskOperator(
                        tugboat_ids=team,
                        task_id=task_id,
                        positions=positions,
                        start_time=float(start_t),
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(team),
                        transit_speeds_from=[1] * len(team) # Default return speed
                    )
                    
                    try:
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            # Scoring the solution: Total cost is the primary metric
                            res = get_ps(new_sol)
                            new_cost = res['total_cost']
                            # Tie-breaker: prefer solutions that finish earlier to save time for future tasks
                            efficiency_bonus = start_t / planning_h
                            total_score = new_cost + efficiency_bonus
                            
                            if total_score < best_score:
                                best_score = total_score
                                best_op = op
                    except:
                        continue
        
        # If we found a valid insertion for the most urgent task, 
        # return immediately to maintain greedy progress
        if best_op:
            return best_op, {}

    return None, {}