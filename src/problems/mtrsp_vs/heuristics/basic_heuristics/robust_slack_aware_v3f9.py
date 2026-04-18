from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_aware_v3f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved TimeWindowSlackPriority heuristic.
    - Uses individualized transit speeds for each tugboat in a team to minimize fuel.
    - Evaluates all service speed levels (0, 1, 2).
    - Refines task priority by incorporating depot distance.
    - Implements a more robust feasibility check and team selection logic.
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
        return ps['distance_matrix'].get(key, 9999.9)

    def get_tug_end_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Enhanced Priority: Slack + Urgency + Location
    task_priorities = []
    for t_id in unsolved_tasks:
        # Width of window
        slack = tw_upper[t_id-1] - tw_lower[t_id-1]
        # Proximity to depot start (for early tasks)
        dist_depot = get_dist(0, t_id)
        # Priority score: lower is higher priority
        priority = tw_lower[t_id-1] * 0.7 + slack * 0.3 + (dist_depot / speed_vals[1]) * 0.1
        task_priorities.append((priority, t_id))
    
    task_priorities.sort()

    top_n_tasks = kwargs.get('top_n_tasks', 10)
    best_op = None
    best_cost_gain = float('inf')

    # 2. Evaluate top tasks
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Tugboat availability and reachability
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_end_info(k)
            dist_to = get_dist(last_node, task_id)
            # Earliest possible arrival at fast speed
            earliest_arr = ready_t + (dist_to / speed_vals[2])
            if earliest_arr <= tw_upper[task_id-1]:
                # Score based on ready time and distance (standardized)
                score = ready_t + (dist_to / speed_vals[1])
                tug_candidates.append({
                    'id': k,
                    'score': score,
                    'ready_t': ready_t,
                    'last_node': last_node,
                    'dist_to': dist_to,
                    'hp': tug_hp[k]
                })
        
        if not tug_candidates:
            continue
            
        # Sort by distance/time score
        tug_candidates.sort(key=lambda x: x['score'])

        # Try to form a team
        selected_tugs_info = []
        current_hp = 0.0
        for info in tug_candidates:
            selected_tugs_info.append(info)
            current_hp += info['hp']
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs_info) >= max_t_req:
                break
        
        if current_hp < min_hp_req:
            continue

        # 3. Optimize speeds for the selected team
        # Test all service speeds to find best fuel-time tradeoff
        for l_serv in [0, 1, 2]:
            # Earliest start time is constrained by the slowest arrival in the team
            # To minimize fuel, we want the earliest start time to be as late as possible 
            # within the window to allow slower transit speeds.
            
            # First, find the absolute earliest the whole team can arrive (using max speed)
            abs_earliest_start = tw_lower[task_id-1]
            for info in selected_tugs_info:
                arr = info['ready_t'] + (info['dist_to'] / speed_vals[2])
                abs_earliest_start = max(abs_earliest_start, arr)
            
            if abs_earliest_start > tw_upper[task_id-1]:
                continue
            if abs_earliest_start + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h:
                continue

            # Determine transit speeds to this start time
            # We try to use the slowest possible transit speed for each tugboat
            t_ids = [info['id'] for info in selected_tugs_info]
            l_tos = []
            for info in selected_tugs_info:
                best_l_to = 2
                for l_test in [0, 1, 2]:
                    if info['ready_t'] + (info['dist_to'] / speed_vals[l_test]) <= abs_earliest_start + 1e-6:
                        best_l_to = l_test
                        break
                l_tos.append(best_l_to)

            # Create and evaluate operator
            positions = [len(sol.routes[k]) for k in t_ids]
            op = InsertTaskOperator(
                tugboat_ids=t_ids,
                task_id=task_id,
                positions=positions,
                start_time=abs_earliest_start,
                service_speed=l_serv,
                transit_speeds_to=l_tos,
                transit_speeds_from=[0] * len(t_ids) # Return to depot slowly
            )
            
            try:
                new_sol = op.run(sol)
                if validate(new_sol):
                    new_ps = get_ps(new_sol)
                    # We look for the solution that minimizes the total cost
                    # which naturally balances fuel and unexecuted task penalties
                    curr_cost = new_ps['total_cost']
                    if curr_cost < best_cost_gain:
                        best_cost_gain = curr_cost
                        best_op = op
                        # If we found a very efficient solution, we can stop searching speeds for this task
                        if l_serv == 0 and sum(l_tos) == 0:
                            break
            except:
                continue
        
        # If we found a valid assignment for the highest priority task, return it
        if best_op:
            return best_op, {}

    return None, {}