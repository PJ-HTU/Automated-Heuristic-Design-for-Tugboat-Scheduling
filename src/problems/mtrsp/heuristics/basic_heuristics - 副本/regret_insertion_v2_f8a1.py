from src.problems.mtrsp.components import *
import math

def regret_insertion_v2_f8a1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved 2-Regret Insertion heuristic with strict feasibility checks.
    Ensures that insertions do not violate downstream time windows, fuel limits, 
    or collaborative synchronization.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    sol = problem_state['current_solution']
    time_matrix = problem_state['time_matrix']
    num_tugs = problem_state['num_tugboats']
    
    def get_travel_time(i, j):
        return time_matrix.get(f"{i}_{j}", problem_state['big_M'])

    def check_route_feasibility(tug_id, task_id, pos, start_time):
        """
        Checks if inserting task_id into tug_id's route at pos is feasible for:
        1. Time propagation (including all subsequent tasks)
        2. Fuel capacity (total route fuel)
        """
        route = sol.routes[tug_id]
        new_route = route[:pos] + [task_id] + route[pos:]
        
        # 1. Time Propagation Check
        curr_time = 0.0
        curr_loc = 0
        temp_start_times = {}
        
        for tid in new_route:
            arr_time = curr_time + get_travel_time(curr_loc, tid)
            # If this is our target task, we must start at exactly start_time 
            # (coordinated for collaborative tasks)
            s_time = start_time if tid == task_id else max(arr_time, problem_state['task_time_window_lower'][tid-1])
            
            # Constraint: Time window upper bound
            if s_time > problem_state['task_time_window_upper'][tid-1]:
                return False, 0
            
            # Constraint: Planning Horizon
            dur = problem_state['task_service_time'][tid-1]
            if s_time + dur > problem_state['planning_horizon']:
                return False, 0
            
            temp_start_times[tid] = s_time
            curr_time = s_time + dur
            curr_loc = tid
            
        # Return to depot check
        if curr_time + get_travel_time(curr_loc, num_tugs + 1) > problem_state['planning_horizon']:
            return False, 0

        # 2. Fuel Capacity Check
        total_fuel = 0.0
        curr_loc = 0
        hp = problem_state['tugboat_horsepower'][tug_id]
        alpha = problem_state['tugboat_alpha'][tug_id]
        beta = problem_state['tugboat_beta'][tug_id]
        
        for tid in new_route:
            # Transit to task
            total_fuel += beta * hp * get_travel_time(curr_loc, tid)
            # Service
            total_fuel += alpha * hp * problem_state['task_service_time'][tid-1]
            curr_loc = tid
        # Transit to depot
        total_fuel += beta * hp * get_travel_time(curr_loc, num_tugs + 1)
        
        if total_fuel > problem_state['tugboat_fuel_capacity'][tug_id]:
            return False, 0
            
        return True, total_fuel

    task_regret_scores = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_low = problem_state['task_time_window_lower'][idx]
        tw_high = problem_state['task_time_window_upper'][idx]
        
        feasible_options = []

        # Try Single Tugboat
        for k in range(num_tugs):
            if problem_state['tugboat_horsepower'][k] < min_hp:
                continue
            
            route = sol.routes[k]
            for pos in range(len(route) + 1):
                # Calculate earliest possible arrival
                prev = 0 if pos == 0 else route[pos-1]
                prev_finish = 0.0 if pos == 0 else sol.task_start_times[prev] + problem_state['task_service_time'][prev-1]
                arrival = prev_finish + get_travel_time(prev, task_id)
                s_time = max(arrival, tw_low)
                
                if s_time <= tw_high:
                    is_ok, fuel = check_route_feasibility(k, task_id, pos, s_time)
                    if is_ok:
                        # Cost is fuel increase + small penalty for delay
                        feasible_options.append({'cost': fuel, 'tugs': [k], 'pos': [pos], 'time': s_time})

        # Try Dual Tugboat (Collaborative) - only if max_tugs >= 2
        if not feasible_options and max_tugs >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if (problem_state['tugboat_horsepower'][k1] + problem_state['tugboat_horsepower'][k2]) < min_hp:
                        continue
                    
                    # Find synchronized start time
                    route1, route2 = sol.routes[k1], sol.routes[k2]
                    for p1 in range(len(route1) + 1):
                        for p2 in range(len(route2) + 1):
                            prev1 = 0 if p1 == 0 else route1[p1-1]
                            prev2 = 0 if p2 == 0 else route2[p2-1]
                            finish1 = 0.0 if p1 == 0 else sol.task_start_times[prev1] + problem_state['task_service_time'][prev1-1]
                            finish2 = 0.0 if p2 == 0 else sol.task_start_times[prev2] + problem_state['task_service_time'][prev2-1]
                            
                            arrival1 = finish1 + get_travel_time(prev1, task_id)
                            arrival2 = finish2 + get_travel_time(prev2, task_id)
                            s_time = max(arrival1, arrival2, tw_low)
                            
                            if s_time <= tw_high:
                                ok1, f1 = check_route_feasibility(k1, task_id, p1, s_time)
                                ok2, f2 = check_route_feasibility(k2, task_id, p2, s_time)
                                if ok1 and ok2:
                                    feasible_options.append({'cost': f1 + f2, 'tugs': [k1, k2], 'pos': [p1, p2], 'time': s_time})

        if feasible_options:
            feasible_options.sort(key=lambda x: x['cost'])
            best_cost = feasible_options[0]['cost']
            second_best = feasible_options[1]['cost'] if len(feasible_options) > 1 else best_cost + problem_state['penalty_weight']
            task_regret_scores.append({
                'task_id': task_id,
                'regret': second_best - best_cost,
                'best': feasible_options[0]
            })

    if not task_regret_scores:
        return None, algorithm_data

    # Maximize regret
    winner = max(task_regret_scores, key=lambda x: x['regret'])
    best_config = winner['best']
    
    return InsertTaskOperator(
        tugboat_ids=best_config['tugs'],
        task_id=winner['task_id'],
        positions=best_config['pos'],
        start_time=best_config['time']
    ), algorithm_data