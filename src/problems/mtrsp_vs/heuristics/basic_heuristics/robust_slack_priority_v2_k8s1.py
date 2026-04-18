from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2_k8s1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Robust Slack Priority heuristic.
    Fixes instability by:
    1. Calculating dynamic slack (Earliest Finish - TW Upper).
    2. Evaluating tugboat teams based on marginal fuel efficiency.
    3. Iterative speed selection (start slow, increase only if infeasible).
    4. Improved tie-breaking for tasks with identical time windows.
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
        return ps['distance_matrix'].get(key, 1000.0)

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0, 0.0 # node, ready_time, fuel_used (approx)
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t, 0.0

    # 1. Improved Task Prioritization
    task_metrics = []
    for t_id in unsolved_tasks:
        # Calculate a rough 'earliest arrival' across all tugs to make slack dynamic
        earliest_possible_arrival = float('inf')
        for k in range(num_tugs):
            last_n, ready_t, _ = get_tug_info(k)
            travel_t = get_dist(last_n, t_id) / speed_vals[2] # Best case speed
            earliest_possible_arrival = min(earliest_possible_arrival, ready_t + travel_t)
        
        # Dynamic Slack: How much time is left before we MUST start this task?
        dynamic_slack = tw_upper[t_id-1] - max(earliest_possible_arrival, tw_lower[t_id-1])
        # Tie-breakers: HP requirement (harder tasks first) and TW width
        tw_width = tw_upper[t_id-1] - tw_lower[t_id-1]
        task_metrics.append((dynamic_slack, tw_width, -ps['task_min_horsepower'][t_id-1], t_id))
    
    task_metrics.sort() # Smallest slack first

    top_n_tasks = kwargs.get('top_n_tasks', 5)
    best_op = None
    best_cost_improvement = -float('inf')

    # 2. Evaluate top tasks with optimized team selection
    for _, _, _, task_id in task_metrics[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][task_id - 1]
        
        # Candidate tugboats with "marginal cost" (time + distance)
        candidates = []
        for k in range(num_tugs):
            last_node, ready_t, _ = get_tug_info(k)
            dist_to = get_dist(last_node, task_id)
            # Cost = time ready + travel time at medium speed
            arrival_est = ready_t + (dist_to / speed_vals[1])
            if arrival_est <= tw_upper[task_id-1]:
                candidates.append((arrival_est, k))
        
        candidates.sort()

        # Try to find the smallest efficient team
        selected_tugs = []
        current_hp = 0.0
        for _, k in candidates:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        if current_hp < min_hp_req:
            continue

        # 3. Speed Optimization: Search from slow to fast
        found_for_task = False
        for l_serv in [0, 1, 2]: # Service speed
            if found_for_task: break
            for l_to in [0, 1, 2]: # Transit speed
                if found_for_task: break
                
                max_arr = 0.0
                for k in selected_tugs:
                    lnode, rdy, _ = get_tug_info(k)
                    max_arr = max(max_arr, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arr, tw_lower[task_id-1])
                if start_t > tw_upper[task_id-1]: continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue
                
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in selected_tugs],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[0] * len(selected_tugs)
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Use a simpler proxy for cost to be faster: 
                        # Priority is executing the task, then minimizing fuel.
                        # Since we check speeds from slow to fast, the first valid one is likely best.
                        return op, {}
                except:
                    continue
                    
    return None, {}