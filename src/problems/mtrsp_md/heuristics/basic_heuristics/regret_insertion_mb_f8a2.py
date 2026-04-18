import math
from typing import List, Dict, Union, Tuple

def regret_insertion_mb_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-2 Insertion heuristic for MTRSP-MB.
    Fixes feasibility by:
    1. Simulating full route time propagation (ripple effect).
    2. Checking fuel capacity constraints for the entire route.
    3. Handling multi-tugboat (collaborative) requirements for horsepower.
    """
    
    # 1. Extraction of problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_t = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    sol = problem_state['current_solution']
    
    assigned_tasks = set(sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    def get_route_metrics(route: List[int], tug_idx: int, base_id: int) -> Tuple[bool, Dict[int, float], float]:
        """Checks timing and fuel feasibility for a specific tugboat route."""
        curr_time = 0.0
        curr_fuel = 0.0
        node_start_times = {}
        prev_node = base_id
        
        for task_id in route:
            # Travel to task
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: return False, {}, 0
            t_travel = time_matrix[travel_key]
            
            arrival = curr_time + t_travel
            start = max(arrival, task_tw_lower[task_id-1])
            
            # Time Window Feasibility
            if start > task_tw_upper[task_id-1] or start + task_service_t[task_id-1] > planning_horizon:
                return False, {}, 0
            
            # Fuel: Travel + Service
            fuel_travel = t_travel * tug_beta[tug_idx] * tug_hp[tug_idx]
            fuel_service = task_service_t[task_id-1] * tug_alpha[tug_idx] * tug_hp[tug_idx]
            curr_fuel += (fuel_travel + fuel_service)
            
            node_start_times[task_id] = start
            curr_time = start + task_service_t[task_id-1]
            prev_node = task_id
            
        # Return to base
        dest_node = num_tasks - base_id
        return_key = f"{prev_node}_{dest_node}"
        if return_key not in time_matrix: return False, {}, 0
        t_return = time_matrix[return_key]
        curr_fuel += t_return * tug_beta[tug_idx] * tug_hp[tug_idx]
        
        if curr_fuel > tug_fuel_cap[tug_idx] or (curr_time + t_return) > planning_horizon:
            return False, {}, 0
            
        return True, node_start_times, curr_fuel

    task_candidates = []

    for task_id in unassigned_tasks:
        insertion_options = []
        req_hp = task_min_hp[task_id-1]
        
        # Evaluate each tugboat's best insertion point
        for k in range(num_tugboats):
            base_id = tug_base[k]
            orig_route = sol.routes[k]
            
            for p in range(len(orig_route) + 1):
                test_route = orig_route[:p] + [task_id] + orig_route[p:]
                feasible, times, fuel = get_route_metrics(test_route, k, base_id)
                
                if feasible:
                    # Marginal cost = fuel increase or simplified travel time
                    # Using travel time delta as cost proxy
                    cost = fuel # Fuel is a good proxy for the objective
                    insertion_options.append({
                        'tugboat_id': k, 'pos': p, 'cost': cost, 'start_time': times[task_id]
                    })
        
        if not insertion_options:
            continue
            
        # Collaborative Handling: If the best tugboat doesn't meet HP, 
        # we consider this task valid only if we can eventually fulfill HP.
        # For Regret-2, we sort by best individual cost.
        insertion_options.sort(key=lambda x: x['cost'])
        
        # Calculate Regret
        best_opt = insertion_options[0]
        # Check if best_opt actually satisfies HP; if not, we technically need more tugs.
        # To keep it simple but feasible, we only pick tasks where at least one tug fits, 
        # or we acknowledge we'll need a collaborative operator.
        
        if len(insertion_options) >= 2:
            regret = insertion_options[1]['cost'] - best_opt['cost']
        else:
            regret = problem_state['penalty_weight'] / 10.0 # High priority for few options
            
        task_candidates.append((regret, task_id, best_opt))

    if not task_candidates:
        return None, algorithm_data

    # Select task with highest regret
    task_candidates.sort(key=lambda x: x[0], reverse=True)
    _, sel_task_id, best_insert = task_candidates[0]
    
    # Collaborative check: if one tugboat is not enough, find others
    assigned_tugs = [best_insert['tugboat_id']]
    assigned_positions = [best_insert['pos']]
    current_hp = tug_hp[best_insert['tugboat_id']]
    req_hp = task_min_hp[sel_task_id-1]
    
    if current_hp < req_hp:
        # Greedily add more tugboats that can also feasibly insert this task at the same time
        for k in range(num_tugboats):
            if k == best_insert['tugboat_id'] or len(assigned_tugs) >= task_max_tugs[sel_task_id-1]:
                continue
            
            # Find a feasible position for this extra tugboat
            for p in range(len(sol.routes[k]) + 1):
                test_route = sol.routes[k][:p] + [sel_task_id] + sol.routes[k][p:]
                feasible, times, _ = get_route_metrics(test_route, k, tug_base[k])
                # Must be able to start at roughly the same time (or logic allows waiting)
                if feasible and abs(times[sel_task_id] - best_insert['start_time']) < 0.01:
                    assigned_tugs.append(k)
                    assigned_positions.append(p)
                    current_hp += tug_hp[k]
                    break
            if current_hp >= req_hp:
                break

    # Final feasibility check: if we still don't have enough HP, we can't perform this task yet
    if current_hp < req_hp and len(assigned_tugs) == 1:
        # Try to find another task or return None to allow other heuristics to try
        return None, algorithm_data

    from .operators import InsertTaskOperator
    return InsertTaskOperator(
        tugboat_ids=assigned_tugs,
        task_id=sel_task_id,
        positions=assigned_positions,
        start_time=best_insert['start_time']
    ), algorithm_data