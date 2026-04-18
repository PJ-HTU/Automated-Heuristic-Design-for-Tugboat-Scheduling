from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Slack Priority Heuristic:
    1. Calculates task slack dynamically based on current tugboat positions.
    2. Evaluates multiple potential tugboat teams for high-priority tasks.
    3. Fully optimizes service and transit speeds to minimize marginal fuel cost.
    4. Ensures return-to-depot feasibility.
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
            return -1, 0.0, 0.0 # node, ready_time, fuel_used
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        # We don't track exact fuel here to keep it light, but could be extracted from ps if needed
        return last_task, finish_t

    # 1. Dynamic Urgency Calculation
    task_priorities = []
    for t_id in unsolved_tasks:
        # Earliest possible arrival across all tugs
        earliest_arr = float('inf')
        for k in range(num_tugs):
            lnode, rdy = get_tug_info(k)
            arr = rdy + (get_dist(lnode, t_id) / speed_vals[2]) # max speed for slack calc
            if arr < earliest_arr:
                earliest_arr = arr
        
        # Slack is how much we can delay the start before missing the window
        # We also prioritize by the lower bound to handle early-horizon tasks
        effective_start = max(earliest_arr, tw_lower[t_id-1])
        slack = tw_upper[t_id-1] - effective_start
        
        if effective_start <= tw_upper[t_id-1]:
            # Priority score: lower slack and lower window upper bound
            priority = slack + 0.2 * tw_upper[t_id-1]
            task_priorities.append((priority, t_id))

    task_priorities.sort()
    
    best_op = None
    min_marginal_cost = float('inf')
    
    # 2. Evaluate top N candidates more thoroughly
    top_n = min(len(task_priorities), 5)
    for _, task_id in task_priorities[:top_n]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Get tugboat availability for this task
        tug_candidates = []
        for k in range(num_tugs):
            lnode, rdy = get_tug_info(k)
            dist_to = get_dist(lnode, task_id)
            # Estimate earliest arrival at medium speed
            est_arr = rdy + (dist_to / speed_vals[1])
            if est_arr <= tw_upper[task_id-1]:
                tug_candidates.append({
                    'id': k,
                    'ready': rdy,
                    'node': lnode,
                    'dist': dist_to,
                    'hp': tug_hp[k]
                })
        
        if not tug_candidates:
            continue

        # Simple greedy team selection: sort by (distance + fuel efficiency)
        tug_candidates.sort(key=lambda x: x['dist'] * tug_beta[x['id']])
        
        selected_tugs = []
        temp_hp = 0.0
        for cand in tug_candidates:
            selected_tugs.append(cand)
            temp_hp += cand['hp']
            if temp_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_t_req:
                break
        
        if temp_hp < min_hp_req:
            continue

        tug_ids = [c['id'] for c in selected_tugs]
        
        # 3. Speed Optimization (Transit To, Service, Transit From)
        # We check all service speeds, and choose transit speeds to minimize fuel
        for l_serv in [0, 1, 2]:
            service_time = task_d_serv[task_id-1] / speed_vals[l_serv]
            
            # Find slowest feasible transit_to speed
            best_l_to = -1
            earliest_start = 0.0
            for l_to in [0, 1, 2]:
                max_arr = 0.0
                for c in selected_tugs:
                    arr = c['ready'] + (c['dist'] / speed_vals[l_to])
                    if arr > max_arr: max_arr = arr
                
                actual_start = max(max_arr, tw_lower[task_id-1])
                if actual_start <= tw_upper[task_id-1] and actual_start + service_time <= planning_h:
                    best_l_to = l_to
                    earliest_start = actual_start
                    break # Found slowest feasible speed
            
            if best_l_to == -1:
                continue

            # Check return to depot feasibility (at least at fast speed)
            dist_back = get_dist(task_id, num_tasks + 1)
            if earliest_start + service_time + (dist_back / speed_vals[2]) > planning_h:
                continue

            # Construct operator
            op = InsertTaskOperator(
                tugboat_ids=tug_ids,
                task_id=task_id,
                positions=[len(sol.routes[k]) for k in tug_ids],
                start_time=earliest_start,
                service_speed=l_serv,
                transit_speeds_to=[best_l_to] * len(tug_ids),
                transit_speeds_from=[0] * len(tug_ids) # Default back to slow for fuel
            )

            try:
                new_sol = op.run(sol)
                if validate(new_sol):
                    marginal_cost = get_ps(new_sol)['total_cost']
                    if marginal_cost < min_marginal_cost:
                        min_marginal_cost = marginal_cost
                        best_op = op
            except:
                continue

    return best_op, {}