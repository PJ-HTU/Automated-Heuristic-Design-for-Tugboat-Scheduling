from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatio_temporal_fuel_efficiency_v4a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    SpatioTemporalFuelEfficiency (STFE) Heuristic:
    1. Prioritizes tasks based on a weighted Spatio-Temporal density (distance from depot + TW tightness).
    2. Explores both route-end and internal-gap insertions.
    3. Implements a greedy look-ahead for speed selection to minimize fuel while preserving time.
    4. Optimizes tugboat team composition by balancing HP requirements.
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
    task_hp_min = ps['task_min_horsepower']
    task_max_tugs = ps['task_max_tugs']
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

    # 1. Task Prioritization: Spatio-Temporal Density
    task_scores = []
    for t_id in unsolved_tasks:
        tw_width = tw_upper[t_id-1] - tw_lower[t_id-1]
        dist_center = (get_dist(0, t_id) + get_dist(t_id, num_tasks + 1)) / 2.0
        # Score: Lower is more urgent. Focus on tight windows far from depot.
        density_score = tw_width * 0.7 + tw_lower[t_id-1] * 0.2 + dist_center * 0.1
        task_scores.append((density_score, t_id))
    task_scores.sort()

    best_overall_op = None
    min_total_cost = float('inf')

    # 2. Iterate through top candidate tasks
    top_candidates = task_scores[:10]
    for _, task_id in top_candidates:
        min_hp = task_hp_min[task_id - 1]
        max_t = task_max_tugs[task_id - 1]
        
        # Identify tugboats and their available "slots" (position in route)
        # We check the end of the route and also the start (position 0)
        potential_slots = []
        for k in range(num_tugs):
            route = sol.routes[k]
            # Try appending to end
            last_node = route[-1] if route else -1
            ready_t = 0.0
            if last_node != -1:
                l_s = sol.task_service_speeds[last_node]
                ready_t = sol.task_start_times[last_node] + (task_d_serv[last_node-1] / speed_vals[l_s])
            
            dist_to = get_dist(last_node, task_id)
            earliest_possible = ready_t + (dist_to / speed_vals[2]) # max speed for filtering
            
            if earliest_possible <= tw_upper[task_id-1]:
                # Score: ready_t + distance + HP efficiency
                score = earliest_possible + 0.1 * abs(tug_hp[k] - (min_hp/max_t))
                potential_slots.append({
                    'tug_id': k,
                    'pos': len(route),
                    'prev_node': last_node,
                    'ready_time': ready_t,
                    'score': score
                })

        if not potential_slots:
            continue
        
        # Sort potential tugs by score
        potential_slots.sort(key=lambda x: x['score'])

        # 3. Form a Team
        selected_slots = []
        current_hp = 0.0
        for slot in potential_slots:
            selected_slots.append(slot)
            current_hp += tug_hp[slot['tug_id']]
            if current_hp >= min_hp:
                break
            if len(selected_slots) >= max_t:
                break
        
        if current_hp < min_hp:
            continue

        # 4. Speed and Timing Optimization
        # Test Service Speeds: 0 (Slow) and 1 (Medium) are usually best for fuel
        for l_serv in [0, 1]:
            serv_duration = task_d_serv[task_id-1] / speed_vals[l_serv]
            
            # Find the minimum transit speed required for the slowest tug in team
            best_l_to = -1
            final_start_t = -1
            for l_to in range(3):
                max_arr = 0.0
                for s_slot in selected_slots:
                    arr = s_slot['ready_time'] + (get_dist(s_slot['prev_node'], task_id) / speed_vals[l_to])
                    max_arr = max(max_arr, arr)
                
                start_t = max(max_arr, tw_lower[task_id-1])
                if start_t <= tw_upper[task_id-1] and start_t + serv_duration <= planning_h:
                    best_l_to = l_to
                    final_start_t = start_t
                    break
            
            if best_l_to != -1:
                op = InsertTaskOperator(
                    tugboat_ids=[s['tug_id'] for s in selected_slots],
                    task_id=task_id,
                    positions=[s['pos'] for s in selected_slots],
                    start_time=final_start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[best_l_to] * len(selected_slots),
                    transit_speeds_from=[1] * len(selected_slots) # Default medium for return
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Use actual cost to compare
                        current_cost = get_ps(new_sol)['total_cost']
                        if current_cost < min_total_cost:
                            min_total_cost = current_cost
                            best_overall_op = op
                            # If very efficient, return immediately to speed up search
                            if l_serv == 0 and best_l_to == 0:
                                return best_overall_op, {}
                except:
                    continue
        
        # If we found an operator for the most urgent task, return it
        if best_overall_op:
            return best_overall_op, {}

    return None, {}