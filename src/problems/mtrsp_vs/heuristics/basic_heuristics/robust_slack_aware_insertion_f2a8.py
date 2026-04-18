from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_aware_insertion_f2a8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Robust Slack-Aware Insertion heuristic:
    1. Calculates a dynamic 'urgency' score for each task based on remaining time window and reachability.
    2. Evaluates multiple tugboat team compositions rather than a single greedy set.
    3. Performs a more exhaustive speed level search to find the balance between fuel and time.
    4. Uses a multi-criteria scoring function (fuel + time-loss) to select the best insertion.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    validate = ps['validation_solution']
    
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

    def get_tug_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Improved Urgency Score
    # Combines TW tightness with the earliest possible start across all tugs
    task_priorities = []
    for t_id in unsolved_tasks:
        earliest_possible_arrival = float('inf')
        for k in range(num_tugs):
            lnode, rdy = get_tug_info(k)
            arrival = rdy + (get_dist(lnode, t_id) / speed_vals[2]) # at max speed
            earliest_possible_arrival = min(earliest_possible_arrival, arrival)
        
        # Slack is the buffer between earliest possible arrival and the deadline
        effective_lower = max(tw_lower[t_id-1], earliest_possible_arrival)
        slack = tw_upper[t_id-1] - effective_lower
        
        # If slack is negative, task is likely impossible, but we still prioritize it to try
        task_priorities.append((slack, t_id))
    
    task_priorities.sort() # Smallest slack (most urgent) first

    top_n_tasks = kwargs.get('top_n_tasks', 5)
    best_op = None
    min_insertion_cost = float('inf')

    # 2. Evaluate top priority tasks
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Get tugboat candidates for this specific task
        candidates = []
        for k in range(num_tugs):
            lnode, rdy = get_tug_info(k)
            dist = get_dist(lnode, task_id)
            # Filter out tugs that absolutely cannot make it
            if rdy + (dist / speed_vals[2]) > tw_upper[task_id-1]:
                continue
            candidates.append({
                'id': k,
                'ready_t': rdy,
                'dist': dist,
                'hp': tug_hp[k],
                'last_node': lnode
            })
        
        # Sort candidates by arrival time at medium speed
        candidates.sort(key=lambda x: x['ready_t'] + (x['dist'] / speed_vals[1]))
        
        # Try a few different team sizes if possible
        for team_limit in range(1, max_t_req + 1):
            selected_tugs = []
            current_hp = 0.0
            for cand in candidates:
                selected_tugs.append(cand)
                current_hp += cand['hp']
                if current_hp >= min_hp_req or len(selected_tugs) >= team_limit:
                    break
            
            if current_hp < min_hp_req or len(selected_tugs) > max_t_req:
                continue

            # 3. Comprehensive Speed Optimization
            # We test combinations of (Transit Speed, Service Speed)
            for l_to in [0, 1, 2]:
                for l_serv in [0, 1, 2]:
                    max_arrival = 0.0
                    for tug in selected_tugs:
                        arrival = tug['ready_t'] + (tug['dist'] / speed_vals[l_to])
                        max_arrival = max(max_arrival, arrival)
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    
                    # Basic Feasibility
                    if start_t > tw_upper[task_id-1]: continue
                    service_duration = task_d_serv[task_id-1] / speed_vals[l_serv]
                    if start_t + service_duration > planning_h: continue
                    
                    tug_ids = [t['id'] for t in selected_tugs]
                    positions = [len(sol.routes[t['id']]) for t in selected_tugs]
                    
                    # Transit from task to depot (using medium speed as default for safety)
                    op = InsertTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        positions=positions,
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(tug_ids),
                        transit_speeds_from=[1] * len(tug_ids)
                    )
                    
                    try:
                        # Use a lightweight heuristic cost instead of full validation + objective
                        # Cost = Fuel Estimate + Time Penalty
                        # Fuel ~ HP * dist * speed_factor
                        fuel_est = 0.0
                        for tug in selected_tugs:
                            alpha = ps['tugboat_alpha'][tug['id']]
                            beta = ps['tugboat_beta'][tug['id']]
                            # Service fuel
                            fuel_est += alpha * tug['hp'] * task_d_serv[task_id-1] * (speed_vals[l_serv]**2 / 1000.0)
                            # Transit fuel
                            fuel_est += beta * tug['hp'] * tug['dist'] * (speed_vals[l_to]**2 / 1000.0)
                        
                        # Time penalty: delay in availability for the team
                        time_penalty = (start_t + service_duration) * 10.0
                        total_score = fuel_est + time_penalty

                        if total_score < min_insertion_cost:
                            if validate(op.run(sol)):
                                min_insertion_cost = total_score
                                best_op = op
                    except:
                        continue
        
        # If we found a solid operator for a high-priority task, return it early to maintain greediness
        if best_op:
            return best_op, {}

    return None, {}