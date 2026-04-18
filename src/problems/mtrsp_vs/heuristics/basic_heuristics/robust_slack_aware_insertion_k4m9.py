from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_aware_insertion_k4m9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved heuristic that reduces performance variance by evaluating the global best 
    insertion across multiple high-priority tasks and optimizing speed levels more comprehensively.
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
        return ps['distance_matrix'].get(key, float('inf'))

    def get_tug_end_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Improved Priority: Use a tighter slack definition
    # Slack = (Upper Bound - Earliest Possible Arrival)
    task_priorities = []
    for t_id in unsolved_tasks:
        # Estimated arrival using medium speed from depot as a baseline
        est_arrival = (get_dist(0, t_id) / speed_vals[1])
        slack = tw_upper[t_id-1] - max(tw_lower[t_id-1], est_arrival)
        # Tie-break with lower bound (urgency)
        task_priorities.append((slack, tw_lower[t_id-1], t_id))
    
    task_priorities.sort() 

    top_n_tasks = kwargs.get('top_n_tasks', 10)
    best_overall_op = None
    best_overall_cost = float('inf')

    # 2. Evaluate top candidates globally to reduce variance
    for _, _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Identify tugboat availability and proximity
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_end_info(k)
            dist_to = get_dist(last_node, task_id)
            # Earliest possible arrival for this tug at max speed
            earliest_arr = ready_t + (dist_to / speed_vals[2])
            if earliest_arr <= tw_upper[task_id-1]:
                # Score based on arrival time at medium speed and HP efficiency
                score = ready_t + (dist_to / speed_vals[1])
                tug_candidates.append((score, k))
        
        if not tug_candidates:
            continue
            
        tug_candidates.sort()

        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        for _, k in tug_candidates:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_t_req:
                break
        
        if current_hp < min_hp_req:
            continue

        # 3. Comprehensive Speed Optimization for the selected team
        # We check all transit speeds and service speeds
        best_task_op = None
        best_task_cost = float('inf')

        for l_to in [0, 1, 2]:
            for l_serv in [0, 1, 2]:
                # Arrival is limited by the slowest tug in the team
                max_arrival = 0.0
                for k in selected_tugs:
                    lnode, rdy = get_tug_end_info(k)
                    max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arrival, tw_lower[task_id-1])
                
                if start_t > tw_upper[task_id-1]: continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue
                
                # Check fuel capacity roughly before creating operator
                # (Simple check: Transit to + Service)
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in selected_tugs],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[0] * len(selected_tugs) # Return to depot at slow speed to save fuel
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        new_cost = get_ps(new_sol)['total_cost']
                        if new_cost < best_task_cost:
                            best_task_cost = new_cost
                            best_task_op = op
                except:
                    continue
        
        # Global comparison
        if best_task_op and best_task_cost < best_overall_cost:
            best_overall_cost = best_task_cost
            best_overall_op = best_task_op

    return best_overall_op, {}