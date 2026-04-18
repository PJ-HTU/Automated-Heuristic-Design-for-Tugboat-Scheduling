from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def time_window_slack_priority_e912(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    TimeWindowSlackPriority heuristic: Prioritizes tasks with the least 'slack' (Time Window width and Earliest Start).
    For the highest priority tasks, it evaluates potential tugboat assignments based on a combination of 
    spatial proximity and fuel efficiency. It optimizes over speed levels to find the most fuel-efficient 
    feasible insertion.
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
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Prioritize tasks by Slack (Upper Bound - Current Possible Arrival) and Urgency (Lower Bound)
    # We use a simple heuristic: (TW_Upper - TW_Lower) + 0.5 * TW_Lower
    task_priorities = []
    for t_id in unsolved_tasks:
        slack = (tw_upper[t_id-1] - tw_lower[t_id-1]) + 0.5 * tw_lower[t_id-1]
        task_priorities.append((slack, t_id))
    task_priorities.sort() # Smallest slack first

    top_n_tasks = kwargs.get('top_n_tasks', 8)
    best_op = None
    best_cost = float('inf')

    # 2. Evaluate top priority tasks
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Identify capable tugboats and their 'proximity'
        capable_tugs = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_end_info(k)
            dist_to = get_dist(last_node, task_id)
            # Score: combination of distance, current time, and fuel coefficient
            score = ready_t + (dist_to / speed_vals[1]) 
            capable_tugs.append((score, k))
        
        capable_tugs.sort()

        # Try to form a team (from 1 to max_t_req tugs)
        selected_tugs = []
        current_hp = 0.0
        for _, k in capable_tugs:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_t_req:
                break
        
        if current_hp < min_hp_req:
            continue

        # 3. Optimize speeds for this specific team
        # To keep it efficient, we check a subset of speed combinations
        # (Transit_To, Service_Speed). Transit_From is usually slow (0)
        for l_to in [0, 1, 2]:
            for l_serv in [0, 1]:
                # Calculate arrival for all tugs in the team
                max_arrival = 0.0
                for k in selected_tugs:
                    lnode, rdy = get_tug_end_info(k)
                    max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arrival, tw_lower[task_id-1])
                
                # Feasibility checks
                if start_t > tw_upper[task_id-1]: continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue
                
                # Try creating the operator (Append style via InsertTaskOperator at end)
                positions = [len(sol.routes[k]) for k in selected_tugs]
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=positions,
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[0] * len(selected_tugs)
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        new_cost = get_ps(new_sol)['total_cost']
                        if new_cost < best_cost:
                            best_cost = new_cost
                            best_op = op
                            # If we found a very good low-speed feasible solution, take it
                            if l_to == 0 and l_serv == 0:
                                return best_op, {}
                except:
                    continue
        
        # If we found any feasible operator for this high-priority task, return it
        if best_op:
            return best_op, {}

    return None, {}