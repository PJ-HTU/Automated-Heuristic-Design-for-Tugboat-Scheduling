from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_regret_insertion_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Refined Regret-based insertion with strict feasibility propagation.
    
    Fixes:
    1. Full route time-propagation check (not just the immediate next task).
    2. Precise fuel consumption calculation for the entire modified route.
    3. Collaborative synchronization: ensures the max arrival time of all tugs is feasible for all.
    """
    
    # Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    def get_travel_time(from_node: int, to_node: int) -> float:
        """Helper to safely fetch from sparse time matrix."""
        if from_node == to_node: return 0.0
        # Node 0 is start depot, num_tasks + 1 is end depot
        key = f"{from_node}_{to_node}"
        return time_matrix.get(key, 1e9) # Return large value if path not in matrix

    def check_route_feasibility(kid: int, route: List[int], start_times: Dict[int, float]) -> Tuple[bool, float]:
        """Strictly validates time windows and fuel for a complete route sequence."""
        curr_time = 0.0
        curr_loc = 0
        total_fuel = 0.0
        
        for tid in route:
            # Travel to task
            travel_time = get_travel_time(curr_loc, tid)
            arrival_time = curr_time + travel_time
            
            # Start time is synchronized (provided by the operator/caller)
            actual_start = start_times[tid]
            
            # 1. Time Window Check
            if actual_start < arrival_time - 1e-6 or actual_start > task_tw_upper[tid-1] + 1e-6:
                return False, 0.0
            
            # 2. Fuel: Travel + Service
            total_fuel += beta[kid] * tug_hp[kid] * travel_time
            total_fuel += alpha[kid] * tug_hp[kid] * task_duration[tid-1]
            
            curr_time = actual_start + task_duration[tid-1]
            curr_loc = tid
            
        # 3. Return to depot
        return_travel = get_travel_time(curr_loc, num_tasks + 1)
        total_fuel += beta[kid] * tug_hp[kid] * return_travel
        
        if total_fuel > tug_fuel_cap[kid] + 1e-6:
            return False, 0.0
        if curr_time + return_travel > problem_state['planning_horizon'] + 1e-6:
            return False, 0.0
            
        return True, total_fuel

    task_candidates = []

    for tid in unassigned:
        feasible_tug_options = []
        
        for kid in range(num_tugboats):
            route = current_sol.routes[kid]
            # Try every insertion position including append (pos = len(route))
            for pos in range(len(route) + 1):
                # Simulate new route
                temp_route = route[:pos] + [tid] + route[pos:]
                
                # Calculate the earliest possible start time for the new task
                if pos == 0:
                    arrival = get_travel_time(0, tid)
                else:
                    prev_id = route[pos-1]
                    arrival = current_sol.task_start_times[prev_id] + task_duration[prev_id-1] + get_travel_time(prev_id, tid)
                
                earliest_start = max(arrival, task_tw_lower[tid-1])
                
                if earliest_start > task_tw_upper[tid-1]:
                    continue
                
                # Check if this insertion delays subsequent tasks beyond their windows
                # We assume subsequent tasks start as early as possible after the insertion
                temp_starts = current_sol.task_start_times.copy()
                temp_starts[tid] = earliest_start
                
                valid_sequence = True
                curr_sim_time = earliest_start + task_duration[tid-1]
                curr_sim_loc = tid
                
                for i in range(pos, len(route)):
                    nxt_id = route[i]
                    nxt_arrival = curr_sim_time + get_travel_time(curr_sim_loc, nxt_id)
                    # The next task must start at or after nxt_arrival, and within its TW
                    # We also must respect the original start time if possible or push it
                    new_nxt_start = max(nxt_arrival, task_tw_lower[nxt_id-1], current_sol.task_start_times[nxt_id])
                    
                    if new_nxt_start > task_tw_upper[nxt_id-1]:
                        valid_sequence = False
                        break
                    temp_starts[nxt_id] = new_nxt_start
                    curr_sim_time = new_nxt_start + task_duration[nxt_id-1]
                    curr_sim_loc = nxt_id
                
                if not valid_sequence:
                    continue
                
                # Final fuel check for the tugboat
                is_feasible, fuel_val = check_route_feasibility(kid, temp_route, temp_starts)
                if is_feasible:
                    feasible_tug_options.append({
                        'kid': kid, 'pos': pos, 'start': earliest_start, 'fuel': fuel_val, 'hp': tug_hp[kid]
                    })

        if not feasible_tug_options:
            continue

        # Try to form the best group for this task (Greedy HP satisfaction)
        feasible_tug_options.sort(key=lambda x: x['start'])
        
        best_group = []
        current_hp = 0.0
        max_required_start = 0.0
        
        # We need to find a subset of options that can all start at the same time
        # For simplicity in this heuristic, we pick tugboats and check if the latest arrival among them 
        # is feasible for all assigned routes.
        for opt in feasible_tug_options:
            if opt['kid'] not in [g['kid'] for g in best_group]:
                best_group.append(opt)
                current_hp += opt['hp']
                max_required_start = max(max_required_start, opt['start'])
                
                if current_hp >= task_min_hp[tid-1] and len(best_group) <= task_max_tugs[tid-1]:
                    # Verify if 'max_required_start' is feasible for ALL tugs in the group
                    # (i.e., doesn't push any of their subsequent tasks out of window)
                    group_valid = True
                    for member in best_group:
                        # Re-verify sequence with the synchronized start time
                        m_route = current_sol.routes[member['kid']][:member['pos']] + [tid] + current_sol.routes[member['kid']][member['pos']:]
                        m_starts = current_sol.task_start_times.copy()
                        m_starts[tid] = max_required_start
                        
                        # Propagate time for this specific tugboat
                        m_curr = max_required_start + task_duration[tid-1]
                        m_loc = tid
                        for i in range(member['pos'], len(current_sol.routes[member['kid']])):
                            nxt = current_sol.routes[member['kid']][i]
                            nxt_start = max(m_curr + get_travel_time(m_loc, nxt), task_tw_lower[nxt-1], current_sol.task_start_times[nxt])
                            m_starts[nxt] = nxt_start
                            m_curr = nxt_start + task_duration[nxt-1]
                            m_loc = nxt
                        
                        feasible, _ = check_route_feasibility(member['kid'], m_route, m_starts)
                        if not feasible:
                            group_valid = False
                            break
                    
                    if group_valid:
                        task_candidates.append({
                            'tid': tid,
                            'group': best_group,
                            'start': max_required_start,
                            'urgency': task_tw_upper[tid-1] - max_required_start,
                            'hp_excess': current_hp - task_min_hp[tid-1]
                        })
                    break

    if not task_candidates:
        return None, algorithm_data

    # Selection: Regret-like logic (prioritize tasks with low urgency and low HP waste)
    task_candidates.sort(key=lambda x: (x['urgency'], x['hp_excess']))
    
    best_task = task_candidates[0]
    kids = [g['kid'] for g in best_task['group']]
    poss = [g['pos'] for g in best_task['group']]
    
    # Decide between Append and Insert
    # If all positions are at the end of current routes, we can use Append for simplicity
    is_append = True
    for g in best_task['group']:
        if g['pos'] != len(current_sol.routes[g['kid']]):
            is_append = False
            break
            
    if is_append:
        return AppendTaskOperator(
            tugboat_ids=kids,
            task_id=best_task['tid'],
            start_time=best_task['start']
        ), algorithm_data
    else:
        return InsertTaskOperator(
            tugboat_ids=kids,
            task_id=best_task['tid'],
            positions=poss,
            start_time=best_task['start']
        ), algorithm_data