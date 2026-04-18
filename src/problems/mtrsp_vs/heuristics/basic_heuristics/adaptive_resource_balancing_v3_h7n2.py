from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_resource_balancing_v3_h7n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Adaptive Resource Balancing Heuristic:
    1. Ranks tasks by 'Urgency' (Tightness of TW) and 'Resource Pressure' (HP requirement).
    2. Evaluates multiple tugboat team combinations per task to find the global cost optimum.
    3. Uses a normalized scoring for speed levels (balancing fuel cost against time window consumption).
    4. Protects 'Specialist' tugboats (high HP) from being wasted on low-HP tasks.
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
    tug_fuel_cap = ps['tugboat_fuel_capacity']
    planning_h = ps['planning_horizon']

    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return ps['distance_matrix'].get(key, 0.0)

    def get_tug_status(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_t = route[-1]
        # Calculate finish time based on selected service speed
        s_speed_idx = sol.task_service_speeds[last_t]
        finish_t = sol.task_start_times[last_t] + (task_d_serv[last_t-1] / speed_vals[s_speed_idx])
        return last_t, finish_t

    # Calculate Resource Scarcity (How many tugs can handle high HP tasks?)
    hp_sorted_tugs = sorted(tug_hp)
    
    # 1. Prioritize tasks based on Urgency and Complexity
    task_rankings = []
    for t_id in unsolved_tasks:
        idx = t_id - 1
        tw_width = tw_upper[idx] - tw_lower[idx]
        min_hp = ps['task_min_horsepower'][idx]
        
        # Resource pressure: how many tugs can satisfy this task's HP?
        capable_tugs = sum(1 for hp in tug_hp if hp >= min_hp * 0.5) # Rough proxy
        resource_pressure = 1.0 / (capable_tugs + 1)
        
        # Urgency: tasks ending sooner or with tighter windows
        urgency = tw_upper[idx] / planning_h
        
        score = 0.5 * urgency + 0.3 * (tw_width / planning_h) + 0.2 * resource_pressure
        task_rankings.append((score, t_id))
    
    task_rankings.sort() # Lower score = more urgent/difficult

    best_op = None
    min_op_cost = float('inf')

    # 2. Iterate through top urgent tasks
    for _, task_id in task_rankings[:5]:
        idx = task_id - 1
        min_hp = ps['task_min_horsepower'][idx]
        max_tugs = ps['task_max_tugs'][idx]
        
        # Evaluate tugboats for this specific task
        candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_status(k)
            dist_to = get_dist(last_node, task_id)
            
            # Use medium speed (1) as baseline for filtering
            min_transit_t = dist_to / speed_vals[2]
            if ready_t + min_transit_t > tw_upper[idx]:
                continue
                
            # Efficiency score: Distance + HP Waste (don't use 10k HP for 2k task)
            hp_waste = max(0, tug_hp[k] - min_hp)
            # Normalize distance by planning horizon
            dist_score = (dist_to / 50.0) 
            hp_score = (hp_waste / max(tug_hp))
            
            candidates.append({
                'id': k,
                'ready_t': ready_t,
                'dist': dist_to,
                'hp': tug_hp[k],
                'fitness': dist_score * 0.6 + hp_score * 0.4
            })
        
        if not candidates:
            continue
            
        candidates.sort(key=lambda x: x['fitness'])
        
        # 3. Try different team sizes (from 1 to max_tugs)
        for team_size in range(1, max_tugs + 1):
            if team_size > len(candidates): break
            
            selected = candidates[:team_size]
            total_hp = sum(c['hp'] for c in selected)
            if total_hp < min_hp:
                continue
            
            tug_ids = [c['id'] for c in selected]
            
            # 4. Find best speed level combination
            # Optimization: Try slow service first, then speed up transit if needed
            for l_serv in [0, 1]: # Prefer slow/med service for fuel
                for l_to in [2, 1, 0]: # Try fast to slow transit
                    arrival_times = [c['ready_t'] + (c['dist'] / speed_vals[l_to]) for c in selected]
                    start_t = max(max(arrival_times), tw_lower[idx])
                    
                    if start_t > tw_upper[idx]:
                        continue # Too slow at this level
                    
                    # Check if return to depot is possible (coarse check)
                    dist_back = get_dist(task_id, num_tasks + 1)
                    finish_t = start_t + (task_d_serv[idx] / speed_vals[l_serv])
                    if finish_t + (dist_back / speed_vals[1]) > planning_h:
                        continue
                        
                    op = InsertTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        positions=[len(sol.routes[k]) for k in tug_ids],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(tug_ids),
                        transit_speeds_from=[1] * len(tug_ids)
                    )
                    
                    try:
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            stats = get_ps(new_sol)
                            cost = stats['total_cost']
                            if cost < min_op_cost:
                                min_op_cost = cost
                                best_op = op
                                # If we found a very efficient solution for an urgent task, take it
                                if l_serv == 0 and l_to <= 1:
                                    return best_op, {}
                    except:
                        continue
            
            # If team_size satisfied HP, don't necessarily need to try larger teams 
            # unless the current best_op is still None
            if total_hp >= min_hp and best_op is not None:
                break

        if best_op:
            return best_op, {}

    return None, {}