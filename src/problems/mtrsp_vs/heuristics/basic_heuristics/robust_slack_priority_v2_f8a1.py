from typing import Dict, Any, Optional, List, Tuple, Union
from src.problems.mtrsp_vs.components import *

def robust_slack_priority_v2_f8a1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved heuristic that reduces performance variance by using normalized 
    efficiency scores for tugboat selection and a more robust slack evaluation.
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

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0, 0.0 # node, ready_time, fuel_used (simplified)
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t, 0.0

    # 1. Enhanced Task Prioritization
    # Combines TW tightness with a "centrality" factor to avoid isolating tasks
    task_priorities = []
    for t_id in unsolved_tasks:
        tw_width = tw_upper[t_id-1] - tw_lower[t_id-1]
        # Urgency: tasks ending earlier are more critical
        urgency = tw_upper[t_id-1] 
        # Score: smaller is higher priority
        priority_score = (tw_width * 0.7) + (urgency * 0.3)
        task_priorities.append((priority_score, t_id))
    
    task_priorities.sort()
    
    # Increase search breadth slightly for stability
    top_n_tasks = kwargs.get('top_n_tasks', 12)
    best_overall_op = None
    best_overall_score = float('inf')

    # 2. Iterative Evaluation
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Tugboat selection based on "Fit" (HP efficiency + Proximity)
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, _ = get_tug_info(k)
            dist_to = get_dist(last_node, task_id)
            min_transit_t = dist_to / speed_vals[2] # Best case arrival
            
            if ready_t + min_transit_t > tw_upper[task_id-1]:
                continue
                
            # HP Efficiency: Avoid using a huge tug for a small HP task
            hp_fit = tug_hp[k] / min_hp_req if tug_hp[k] >= (min_hp_req * 0.2) else 10.0
            proximity = max(ready_t + (dist_to / speed_vals[1]), tw_lower[task_id-1])
            
            # Weighted score for selection
            selection_score = proximity + (hp_fit * 2.0)
            tug_candidates.append((selection_score, k))
        
        if not tug_candidates:
            continue
            
        tug_candidates.sort()
        
        # Greedy team formation with HP constraint
        selected_tugs = []
        accumulated_hp = 0.0
        for _, k in tug_candidates:
            selected_tugs.append(k)
            accumulated_hp += tug_hp[k]
            if accumulated_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_t_req:
                break
        
        if accumulated_hp < min_hp_req:
            continue

        # 3. Speed and Timing Optimization
        # Evaluation of speeds: (Transit Level, Service Level)
        # We prioritize low service speeds (fuel) and adjust transit to meet TW
        for l_serv in [0, 1, 2]:
            for l_to in [1, 0, 2]: # Try medium first for balance
                max_arrival = 0.0
                for k in selected_tugs:
                    lnode, rdy, _ = get_tug_info(k)
                    max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arrival, tw_lower[task_id-1])
                
                if start_t > tw_upper[task_id-1]:
                    continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h:
                    continue
                
                # Construct Operator
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in selected_tugs],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[1] * len(selected_tugs) # Default medium for return
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Use a heuristic cost that favors low fuel and early completion
                        # total_cost includes the heavy penalty for unexecuted tasks
                        res = get_ps(new_sol)
                        current_score = res['total_cost']
                        
                        # Tie-breaker: prefer lower total fuel for the same number of tasks
                        if current_score < best_overall_score:
                            best_overall_score = current_score
                            best_overall_op = op
                            
                        # If very efficient, we can stop early to save computation
                        if l_serv == 0 and l_to == 0:
                            break
                except:
                    continue
            if best_overall_op and l_serv == 0: # Found a feasible slow-service solution
                break

        if best_overall_op:
            return best_overall_op, {}

    return None, {}