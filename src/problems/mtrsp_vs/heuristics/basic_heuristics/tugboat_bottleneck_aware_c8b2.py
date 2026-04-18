from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def tugboat_bottleneck_aware_c8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    TugboatBottleneckAware Heuristic:
    1. Identifies 'bottleneck' tasks based on a combination of HP requirement and temporal tightness.
    2. Evaluates tugboats based on 'marginal displacement' - how much a tugboat must deviate 
       from its current trajectory to serve the task.
    3. Uses a dynamic speed adjustment: finds a feasible window with medium speed, then 
       optimizes down to slow speed for fuel efficiency.
    4. Prioritizes assignments that preserve the availability of high-HP tugboats for 
       future demanding tasks.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    # Calculate Tugboat availability and "cost-effectiveness" (HP per fuel unit)
    tug_scores = []
    for k in range(num_tugs):
        route = sol.routes[k]
        last_node = route[-1] if route else 0
        current_time = 0.0
        if route:
            last_task = route[-1]
            finish_t = sol.task_start_times[last_task] + (ps['task_service_distance'][last_task-1] / speed_vals[sol.task_service_speeds[last_task]])
            current_time = finish_t
        
        # Tug score: Higher HP and lower fuel coefficients are better
        hp_eff = ps['tugboat_horsepower'][k] / (ps['tugboat_alpha'][k] + ps['tugboat_beta'][k])
        tug_scores.append({'id': k, 'last_node': last_node, 'ready_time': current_time, 'hp_eff': hp_eff})

    # Task prioritization: HP demand * Tightness
    task_priorities = []
    for t_id in unsolved:
        hp_req = ps['task_min_horsepower'][t_id-1]
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        # Urgency is higher if window is narrow and HP is high
        urgency = hp_req / (tw_width + 0.5)
        task_priorities.append((urgency, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)

    # Try top candidates
    for _, t_id in task_priorities[:10]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        # Find best tugboat candidates for this task based on "displacement"
        potential_team = []
        for k_info in tug_scores:
            k = k_info['id']
            # Only consider appending to the end for this heuristic to maintain speed
            route = sol.routes[k]
            prev_node = k_info['last_node']
            ready_t = k_info['ready_time']
            
            dist_to = get_dist(prev_node, t_id)
            # Use medium speed (index 1) as baseline for feasibility
            travel_time = dist_to / speed_vals[1]
            arrival_t = ready_t + travel_time
            
            if arrival_t <= tw_u:
                # Score based on travel distance and fuel coefficient
                displacement_cost = dist_to * ps['tugboat_beta'][k]
                potential_team.append({
                    'k': k, 
                    'arrival': arrival_t, 
                    'dist': dist_to, 
                    'hp': ps['tugboat_horsepower'][k],
                    'cost': displacement_cost
                })
        
        # Sort team by displacement cost
        potential_team.sort(key=lambda x: x['cost'])
        
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for tug in potential_team:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            max_arrival = max(max_arrival, tug['arrival'])
            if current_hp >= min_hp or len(selected_tugs) >= max_tugs:
                break
        
        if current_hp >= min_hp:
            # Feasible team found, now optimize speeds (Service speed 0 or 1)
            start_t = max(max_arrival, tw_l)
            for s_speed in [0, 1]: # Prefer slow, then medium
                if start_t + (d_serv / speed_vals[s_speed]) <= ps['planning_horizon']:
                    # Build operator
                    t_ids = [t['k'] for t in selected_tugs]
                    # Calculate transit speeds to task (try to save fuel if arrival is early)
                    t_speeds_to = []
                    for t_info in selected_tugs:
                        # If we can arrive at start_t with slow speed, use it
                        dist = t_info['dist']
                        prev_ready = tug_scores[t_info['k']]['ready_time']
                        if dist == 0 or prev_ready + (dist / speed_vals[0]) <= start_t:
                            t_speeds_to.append(0)
                        elif prev_ready + (dist / speed_vals[1]) <= start_t:
                            t_speeds_to.append(1)
                        else:
                            t_speeds_to.append(2)
                    
                    op = InsertTaskOperator(
                        tugboat_ids=t_ids,
                        task_id=t_id,
                        positions=[len(sol.routes[k]) for k in t_ids],
                        start_time=start_t,
                        service_speed=s_speed,
                        transit_speeds_to=t_speeds_to,
                        transit_speeds_from=[0] * len(t_ids) # Return to depot slowly
                    )
                    
                    try:
                        if validate(op.run(sol)):
                            return op, {}
                    except:
                        continue
                        
    return None, {}