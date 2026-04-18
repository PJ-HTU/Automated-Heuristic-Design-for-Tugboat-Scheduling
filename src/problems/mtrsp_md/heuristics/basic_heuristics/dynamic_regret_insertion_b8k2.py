from src.problems.mtrsp_md.components import *
import math

def dynamic_regret_insertion_b8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Dynamic Regret-Based Insertion Heuristic (DRI).
    
    This heuristic calculates the 'regret' of not inserting a task into its best 
    feasible position across all tugboat routes. It prioritizes tasks that have 
    the most limited options to improve global solution quality.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, algorithm_data

    # 2. Pre-calculate Base Usage
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[tug_bases[k]] += 1

    def calculate_route_stats(tug_idx, route):
        """Calculates total fuel and time for a specific route."""
        k = tug_idx
        b_id = tug_bases[k]
        hp = tug_hp[k]
        total_fuel = 0.0
        curr_time = 0.0
        prev_node = str(b_id)
        
        for tid in route:
            # Transit
            t_key = f"{prev_node}_{tid}"
            transit = time_matrix.get(t_key, 0.0)
            total_fuel += transit * tug_betas[k] * hp
            # Service
            start_t = task_start_times[tid]
            total_fuel += task_durations[tid-1] * tug_alphas[k] * hp
            curr_time = start_t + task_durations[tid-1]
            prev_node = str(tid)
            
        return total_fuel, curr_time, prev_node

    # 3. Evaluate Insertion for each uncompleted task
    task_insertion_options = []

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_insertions = []
        
        # For each tugboat, find the best insertion position
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            hp = tug_hp[k]
            
            # Base Capacity check
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id) - 1]:
                continue
                
            # We check every possible insertion index p in the current route
            for p in range(len(routes[k]) + 1):
                temp_route = routes[k][:p] + [tid] + routes[k][p:]
                
                # Feasibility Check: Time, Fuel, Return
                # For simplicity in this heuristic, we check if appending at p is feasible
                # given the existing start times of other tasks in the route (minimal perturbation)
                prev_node = str(b_id) if p == 0 else str(routes[k][p-1])
                prev_time = 0.0 if p == 0 else (task_start_times[routes[k][p-1]] + task_durations[routes[k][p-1]-1])
                
                t_to_key = f"{prev_node}_{tid}"
                if t_to_key not in time_matrix: continue
                
                arr_time = prev_time + time_matrix[t_to_key]
                start_time = max(arr_time, task_tw_lower[t_idx])
                
                if start_time > task_tw_upper[t_idx]: continue
                
                # Check link to next node if exists
                if p < len(routes[k]):
                    next_node = str(routes[k][p])
                    t_from_key = f"{tid}_{next_node}"
                    if t_from_key not in time_matrix: continue
                    if start_time + task_durations[t_idx] + time_matrix[t_from_key] > task_start_times[int(next_node)]:
                        continue
                else:
                    # Check return to base
                    base_dest = num_tasks + abs(b_id)
                    t_ret_key = f"{tid}_{base_dest}"
                    if t_ret_key not in time_matrix: continue
                    if start_time + task_durations[t_idx] + time_matrix[t_ret_key] > horizon:
                        continue
                
                # Fuel check (approximate for this insertion)
                f_cost = (time_matrix[t_to_key] * tug_betas[k] * hp) + (task_durations[t_idx] * tug_alphas[k] * hp)
                
                feasible_insertions.append({
                    'tug_id': k,
                    'pos': p,
                    'start': start_time,
                    'hp': hp,
                    'cost': f_cost
                })

        if not feasible_insertions:
            continue

        # Find best coalition for this task at its best positions
        # Sort insertions by cost efficiency
        feasible_insertions.sort(key=lambda x: x['cost'] / x['hp'])
        
        best_coalitions = []
        # Greedy search for coalitions
        for i in range(len(feasible_insertions)):
            selected = []
            current_hp = 0.0
            latest_start = 0.0
            total_coalition_cost = 0.0
            
            for j in range(i, len(feasible_insertions)):
                cand = feasible_insertions[j]
                if cand['tug_id'] in [s['tug_id'] for s in selected]: continue
                
                selected.append(cand)
                current_hp += cand['hp']
                latest_start = max(latest_start, cand['start'])
                total_coalition_cost += cand['cost']
                
                if current_hp >= task_hp_req[t_idx]:
                    if len(selected) <= task_max_vessels[t_idx]:
                        best_coalitions.append({
                            'tugs': [s['tug_id'] for s in selected],
                            'positions': [s['pos'] for s in selected],
                            'start': latest_start,
                            'cost': total_coalition_cost
                        })
                    break
            if len(best_coalitions) >= 5: break # Limit search

        if best_coalitions:
            best_coalitions.sort(key=lambda x: x['cost'])
            # Regret is difference between best and second best coalition cost
            regret = (best_coalitions[1]['cost'] - best_coalitions[0]['cost']) if len(best_coalitions) > 1 else 5000.0
            task_insertion_options.append({
                'task_id': tid,
                'regret': regret,
                'op_data': best_coalitions[0]
            })

    if not task_insertion_options:
        return None, algorithm_data

    # 4. Pick task with highest regret
    task_insertion_options.sort(key=lambda x: x['regret'], reverse=True)
    best_choice = task_insertion_options[0]
    
    op = InsertTaskOperator(
        tugboat_ids=best_choice['op_data']['tugs'],
        task_id=best_choice['task_id'],
        positions=best_choice['op_data']['positions'],
        start_time=best_choice['op_data']['start']
    )

    return op, algorithm_data