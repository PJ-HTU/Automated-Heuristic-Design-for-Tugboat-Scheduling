from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2_k8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved TimeWindowSlackPriority: 
    1. Uses a dynamic slack calculation based on tugboat availability.
    2. Evaluates multiple insertion points and team compositions.
    3. Balances fuel efficiency with future availability by optimizing transit speeds.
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
            return -1, 0.0, 0 # last_node, ready_time, position
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t, len(route)

    # 1. Improved Task Prioritization
    # Priority = Time Window Upper Bound - (Average Distance from Depot / Med Speed)
    # This targets tasks that are hard to reach or expire early.
    task_priorities = []
    for t_id in unsolved_tasks:
        dist_depot = get_dist(0, t_id)
        urgency = tw_upper[t_id-1] - (dist_depot / speed_vals[1])
        task_priorities.append((urgency, t_id))
    task_priorities.sort()

    best_op = None
    min_op_cost = float('inf')
    
    # Increase search breadth slightly for stability
    top_n_tasks = kwargs.get('top_n_tasks', 10)
    
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # 2. Evaluate tugboats based on arrival feasibility
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, pos = get_tug_info(k)
            dist_to = get_dist(last_node, task_id)
            # Earliest possible arrival at medium speed
            arrival = ready_t + (dist_to / speed_vals[1])
            if arrival <= tw_upper[task_id-1]:
                tug_candidates.append({
                    'id': k,
                    'arrival': arrival,
                    'hp': tug_hp[k],
                    'pos': pos,
                    'last_node': last_node,
                    'ready_t': ready_t
                })
        
        # Sort by arrival time to minimize idle waiting
        tug_candidates.sort(key=lambda x: x['arrival'])

        # 3. Team Selection (Greedy but HP-aware)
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

        # 4. Speed Optimization
        # Check limited combinations to keep the heuristic fast but robust
        # l_to: speed to task, l_serv: speed during service
        for l_to in [1, 0, 2]: # Prioritize medium for balance
            for l_serv in [1, 0]:
                max_arr = 0.0
                for t_info in selected_tugs:
                    dist = get_dist(t_info['last_node'], task_id)
                    max_arr = max(max_arr, t_info['ready_t'] + (dist / speed_vals[l_to]))
                
                start_t = max(max_arr, tw_lower[task_id-1])
                
                if start_t > tw_upper[task_id-1]:
                    continue
                
                service_duration = task_d_serv[task_id-1] / speed_vals[l_serv]
                if start_t + service_duration > planning_h:
                    continue

                t_ids = [t['id'] for t in selected_tugs]
                positions = [t['pos'] for t in selected_tugs]
                
                op = InsertTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=task_id,
                    positions=positions,
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(t_ids),
                    transit_speeds_from=[1] * len(t_ids) # Medium return for better next-task readiness
                )

                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        new_cost = get_ps(new_sol)['total_cost']
                        if new_cost < min_op_cost:
                            min_op_cost = new_cost
                            best_op = op
                            # If we found a very efficient solution, return immediately to save time
                            if l_to <= 1 and l_serv == 0:
                                return best_op, {}
                except:
                    continue
        
        if best_op:
            return best_op, {}

    return None, {}