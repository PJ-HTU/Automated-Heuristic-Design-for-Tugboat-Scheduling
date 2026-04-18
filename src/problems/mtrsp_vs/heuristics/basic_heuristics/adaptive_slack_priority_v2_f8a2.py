from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def adaptive_slack_priority_v2_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved heuristic that uses dynamic slack (considering current tugboat positions) 
    and evaluates insertion cost across a pool of high-priority tasks to ensure stability.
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
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # Pre-calculate tugboat availability
    tug_status = [get_tug_info(k) for k in range(num_tugs)]

    # 1. Rank tasks by a more robust Urgency Metric
    # Dynamic Slack = tw_upper - max(tw_lower, earliest_possible_arrival)
    task_candidates = []
    for t_id in unsolved_tasks:
        min_hp_req = ps['task_min_horsepower'][t_id - 1]
        
        # Estimate earliest arrival using medium speed (index 1)
        arrivals = []
        for k in range(num_tugs):
            lnode, rdy = tug_status[k]
            arr = rdy + (get_dist(lnode, t_id) / speed_vals[1])
            arrivals.append(arr)
        
        # Sort arrivals to find when the HP requirement could be met
        sorted_arrivals = sorted([(arr, k) for k, arr in enumerate(arrivals)])
        temp_hp = 0
        earliest_feasible_arr = 0
        potential_tugs = []
        for arr, k in sorted_arrivals:
            temp_hp += tug_hp[k]
            potential_tugs.append(k)
            earliest_feasible_arr = arr
            if temp_hp >= min_hp_req:
                break
        
        if temp_hp < min_hp_req:
            continue # Task impossible with current tugboat capabilities

        dynamic_slack = tw_upper[t_id-1] - max(tw_lower[t_id-1], earliest_feasible_arr)
        # Priority: Small slack, then small lower window (urgency)
        priority_score = dynamic_slack * 0.7 + tw_lower[t_id-1] * 0.3
        task_candidates.append((priority_score, t_id, potential_tugs))

    task_candidates.sort(key=lambda x: x[0])
    
    best_overall_op = None
    min_insertion_cost = float('inf')
    
    # 2. Evaluate top N candidates to reduce greedy instability
    top_n = kwargs.get('eval_pool_size', 5)
    for _, task_id, _ in task_candidates[:top_n]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_limit = ps['task_max_tugs'][task_id - 1]
        
        # Re-evaluate best tug team for this specific task based on cost
        # We consider tugboats that minimize (ready_time + travel_time)
        tug_scores = []
        for k in range(num_tugs):
            lnode, rdy = tug_status[k]
            travel_time = get_dist(lnode, task_id) / speed_vals[1]
            tug_scores.append((rdy + travel_time, k))
        tug_scores.sort()
        
        selected_tugs = []
        current_hp = 0
        for _, k in tug_scores:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req or len(selected_tugs) >= max_t_limit:
                break
        
        if current_hp < min_hp_req:
            continue

        # 3. Search Speed Space for the best balance
        # Transit speed levels to check: 1 (med) and 2 (fast) for responsiveness
        # Service speed levels: 0 (slow), 1 (med), 2 (fast)
        for l_to in [1, 2]:
            for l_serv in [0, 1, 2]:
                max_arr = 0
                for k in selected_tugs:
                    lnode, rdy = tug_status[k]
                    max_arr = max(max_arr, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arr, tw_lower[task_id-1])
                if start_t > tw_upper[task_id-1]:
                    continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h:
                    continue
                
                # Build operator
                positions = [len(sol.routes[k]) for k in selected_tugs]
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=positions,
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[0] * len(selected_tugs) # Return to depot slowly to save fuel
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Calculate insertion cost
                        # We want the task that adds the least fuel for its priority
                        new_cost = get_ps(new_sol)['total_cost']
                        # Subtract penalty of unexecuted task to see true fuel impact
                        insertion_cost = new_cost - (ps['total_cost'] - ps['penalty_weight'])
                        
                        if insertion_cost < min_insertion_cost:
                            min_insertion_cost = insertion_cost
                            best_overall_op = op
                except:
                    continue

    return best_overall_op, {}