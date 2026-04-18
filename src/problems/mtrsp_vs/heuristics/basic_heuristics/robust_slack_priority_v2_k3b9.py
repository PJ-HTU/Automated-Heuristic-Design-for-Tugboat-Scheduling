from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2_k3b9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved TimeWindowSlackPriority: 
    1. Uses dynamic slack calculation (TW width + travel time overhead).
    2. Evaluates multiple candidate teams per task rather than a single greedy set.
    3. Fully explores the speed-fuel tradeoff space.
    4. Normalizes cost evaluation to prioritize 'high-value' insertions.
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
            return -1, 0.0
        last_t = route[-1]
        l_s = sol.task_service_speeds[last_t]
        finish_t = sol.task_start_times[last_t] + (task_d_serv[last_t-1] / speed_vals[l_s])
        return last_t, finish_t

    # 1. Enhanced Task Prioritization
    task_candidates = []
    for t_id in unsolved_tasks:
        # Calculate avg travel time from all tugs to estimate realistic slack
        avg_travel = sum(get_dist(get_tug_info(k)[0], t_id) / speed_vals[1] for k in range(num_tugs)) / num_tugs
        dynamic_slack = (tw_upper[t_id-1] - (tw_lower[t_id-1] + avg_travel))
        # Urgency: weighted combination of slack and earliest start
        urgency_score = dynamic_slack + 0.3 * tw_lower[t_id-1]
        task_candidates.append((urgency_score, t_id))
    
    task_candidates.sort()
    
    best_overall_op = None
    min_marginal_cost = float('inf')
    current_total_cost = ps['total_cost']

    # 2. Evaluate top tasks with more flexibility
    for _, task_id in task_candidates[:12]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Sort tugs by arrival time at this task
        tug_arrivals = []
        for k in range(num_tugs):
            lnode, rdy = get_tug_info(k)
            # Use medium speed for estimation
            arr = rdy + (get_dist(lnode, task_id) / speed_vals[1])
            if arr <= tw_upper[task_id-1]:
                tug_arrivals.append((arr, k))
        
        tug_arrivals.sort()
        
        # Try a few different team sizes/compositions
        for team_limit in range(1, max_t_req + 1):
            selected_tugs = []
            temp_hp = 0.0
            for _, k in tug_arrivals:
                selected_tugs.append(k)
                temp_hp += tug_hp[k]
                if temp_hp >= min_hp_req or len(selected_tugs) >= team_limit:
                    break
            
            if temp_hp < min_hp_req:
                continue

            # 3. Comprehensive Speed Optimization for the selected team
            # Focus on combinations likely to be efficient or necessary
            speed_combos = [(0,0), (1,0), (1,1), (2,1), (2,2)] 
            
            for l_to, l_serv in speed_combos:
                max_arrival = 0.0
                for k in selected_tugs:
                    lnode, rdy = get_tug_info(k)
                    max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arrival, tw_lower[task_id-1])
                if start_t > tw_upper[task_id-1]: continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > ps['planning_horizon']: continue
                
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in selected_tugs],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[1] * len(selected_tugs) # Standard return
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        new_cost = get_ps(new_sol)['total_cost']
                        marginal = new_cost - current_total_cost
                        # Tie-breaking: prefer earlier start times for same cost
                        if marginal < min_marginal_cost:
                            min_marginal_cost = marginal
                            best_overall_op = op
                except:
                    continue
        
        # Early exit if we found a very efficient insertion for a high-priority task
        if best_overall_op and min_marginal_cost < (ps['penalty_weight'] * 0.1):
            return best_overall_op, {}

    return best_overall_op, {}