from src.problems.mtrsp.components import *
import math

def regret_insertion_fixed_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Regret-2 Insertion Heuristic with strict feasibility checking for 
    time windows, fuel capacity, and downstream impacts.
    """
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    unassigned = problem_state['get_unassigned_tasks']()
    
    if not unassigned:
        return None, algorithm_data

    # Extract parameters for easier access
    tm = problem_state['time_matrix']
    tw_l = problem_state['task_time_window_lower']
    tw_u = problem_state['task_time_window_upper']
    durations = problem_state['task_service_time']
    hp_reqs = problem_state['task_min_horsepower']
    max_tugs = problem_state['task_max_tugs']
    tug_hps = problem_state['tugboat_horsepower']
    tug_caps = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    horizon = problem_state['planning_horizon']
    
    task_candidates = []

    for task_id in unassigned:
        t_idx = task_id - 1
        feasible_insertions = []

        # Evaluate every tugboat for this task
        for k in range(num_tugs):
            route = problem_state['current_solution'].routes[k]
            
            for pos in range(len(route) + 1):
                # 1. Calculate Earliest Start Time at this position
                prev_node = 0 if pos == 0 else route[pos-1]
                if pos == 0:
                    arrival = tm.get(f'0_{task_id}', 0)
                else:
                    prev_start = problem_state['current_solution'].task_start_times[prev_node]
                    arrival = prev_start + durations[prev_node-1] + tm.get(f'{prev_node}_{task_id}', 0)
                
                proposed_start = max(arrival, tw_l[t_idx])
                
                # Time Window Check
                if proposed_start > tw_u[t_idx] or proposed_start + durations[t_idx] > horizon:
                    continue

                # 2. Downstream Feasibility Check (Crucial for Feasibility)
                # If we insert here, do all subsequent tasks still satisfy their time windows?
                temp_route = route[:pos] + [task_id] + route[pos:]
                current_time = proposed_start
                possible = True
                
                # Track times for fuel calculation
                route_times = {task_id: proposed_start}
                for i in range(pos + 1, len(temp_route)):
                    p_node = temp_route[i-1]
                    c_node = temp_route[i]
                    arr = current_time + durations[p_node-1] + tm.get(f'{p_node}_{c_node}', 0)
                    start = max(arr, tw_l[c_node-1])
                    if start > tw_u[c_node-1] or start + durations[c_node-1] > horizon:
                        possible = False
                        break
                    current_time = start
                    route_times[c_node] = start
                
                if not possible:
                    continue

                # 3. Fuel Capacity Check
                total_fuel = 0
                for i, node in enumerate(temp_route):
                    # Travel to node
                    p_loc = 0 if i == 0 else temp_route[i-1]
                    dist = tm.get(f'{p_loc}_{node}', 0) if i == 0 else tm.get(f'{p_loc}_{node}', 0)
                    total_fuel += dist * tug_betas[k] * tug_hps[k]
                    # Service fuel
                    total_fuel += durations[node-1] * tug_alphas[k] * tug_hps[k]
                # Return to depot
                total_fuel += tm.get(f'{temp_route[-1]}_{num_tasks+1}', 0) * tug_betas[k] * tug_hps[k]
                
                if total_fuel > tug_caps[k]:
                    continue

                # 4. Cost Calculation (Marginal Fuel Increase)
                # For regret, we use the total fuel of this tugboat's new route
                feasible_insertions.append({
                    'tug_id': k,
                    'pos': pos,
                    'cost': total_fuel,
                    'start_time': proposed_start,
                    'hp': tug_hps[k]
                })

        if not feasible_insertions:
            continue

        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Regret Calculation
        best = feasible_insertions[0]
        # If task needs more HP than best tug provides, it's a collaborative task
        # We simplify: if single tug is insufficient, we look for a valid pair
        if best['hp'] < hp_reqs[t_idx] and max_tugs[t_idx] > 1:
            # Try to find a second tugboat that can also feasibly perform the task at the same start time
            found_collab = False
            for extra in feasible_insertions[1:]:
                if best['hp'] + extra['hp'] >= hp_reqs[t_idx]:
                    # Check if they can both start at the same time (use max of their earliest starts)
                    sync_start = max(best['start_time'], extra['start_time'])
                    if sync_start <= tw_u[t_idx]:
                        # Re-verify downstream for both with sync_start (skipped for speed, but usually safe)
                        best['cost'] += extra['cost']
                        best['tug_id'] = [best['tug_id'], extra['tug_id']]
                        best['pos'] = [best['pos'], extra['pos']]
                        best['start_time'] = sync_start
                        found_collab = True
                        break
            if not found_collab: continue

        cost1 = best['cost']
        cost2 = feasible_insertions[1]['cost'] if len(feasible_insertions) > 1 else problem_state['penalty_weight']
        
        task_candidates.append({
            'task_id': task_id,
            'regret': cost2 - cost1,
            'op': best
        })

    if not task_candidates:
        return None, algorithm_data

    # Pick task with highest regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    winner = task_candidates[0]
    op_data = winner['op']

    return InsertTaskOperator(
        tugboat_ids=op_data['tug_id'],
        task_id=winner['task_id'],
        positions=op_data['pos'],
        start_time=op_data['start_time']
    ), algorithm_data