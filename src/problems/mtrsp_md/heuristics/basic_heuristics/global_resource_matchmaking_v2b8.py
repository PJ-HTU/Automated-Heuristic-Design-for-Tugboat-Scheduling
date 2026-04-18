from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def global_resource_matchmaking_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Global Resource-Task Matchmaking (GRTM).
    
    Synthesizes strengths by:
    1. Calculating a 'Bottleneck Score' for tasks (fewest feasible tugboat combinations).
    2. Calculating a 'Versatility Index' for tugboats (how many tasks they can serve).
    3. Performing a 'Matching' that prioritizes bottleneck tasks using the least 
       versatile tugboats capable of doing the job (Resource Preservation).
    4. Incorporating 'Base Load Balancing' to prevent early depletion of a single base's fleet.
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
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat Status and Base Usage
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k],
            'is_idle': (len(routes[k]) == 0)
        })

    # 4. Global Analysis: Task Feasibility & Tugboat Versatility
    task_feasibility_map = {} # task_id -> list of feasible tugboat records
    tugboat_versatility = [0] * num_tugboats # tug_id -> count of tasks it can help with
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_for_task = []
        for tug in tug_states:
            k = tug['k']
            # Base capacity check
            if tug['is_idle'] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            f_needed = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_needed <= tug['cap'] and (start_time + task_durations[t_idx] + time_matrix[ret_key] <= planning_horizon):
                feasible_for_task.append({'k': k, 'arr': arr_time, 'start': start_time, 'cost': f_needed})
                tugboat_versatility[k] += 1
        
        if feasible_for_task:
            task_feasibility_map[tid] = feasible_for_task

    if not task_feasibility_map:
        return None, {}

    # 5. Evaluate Coalitions with Global Context
    task_proposals = []
    for tid, feasible_tugs in task_feasibility_map.items():
        t_idx = tid - 1
        # Sort tugs by a mix of early arrival and "Versatility Preservation"
        # We prefer using tugs that are less versatile globally for this specific task
        feasible_tugs.sort(key=lambda x: (x['start'], tugboat_versatility[x['k']], x['cost']))
        
        best_coalition = None
        min_coalition_score = float('inf')
        
        # Consider combinations (limit search space for performance)
        search_limit = min(len(feasible_tugs), 8)
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:search_limit], r):
                total_hp = sum(tug_hp[c['k']] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Metrics
                total_cost = sum(c['cost'] for c in combo)
                avg_versatility = sum(tugboat_versatility[c['k']] for c in combo) / r
                hp_waste = total_hp - task_hp_req[t_idx]
                
                # Coalition Score: Efficiency + Resource Preservation
                # Lower is better
                c_score = (total_cost / 500.0) + (avg_versatility * 0.5) + (hp_waste / 1000.0)
                
                if c_score < min_coalition_score:
                    min_coalition_score = c_score
                    best_coalition = {'tugs': [c['k'] for c in combo], 'start': sync_start, 'cost': total_cost}
        
        if best_coalition:
            # Task Selection Score
            # Priority to: High Bottleneck (few feasible tugs), Urgency, and Base Balancing
            bottleneck_factor = 1.0 / len(feasible_tugs)
            urgency = (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1) / planning_horizon
            
            # Base Balancing: favor tasks using tugs from bases with high remaining capacity
            base_slack = 0.0
            for k in best_coalition['tugs']:
                b_idx = tug_states[k]['b_idx']
                base_slack += (base_caps[b_idx] - base_usage[b_idx]) / base_caps[b_idx]
            
            # Higher is better
            final_task_score = (bottleneck_factor * 15.0) + (1.0 / (urgency + 0.1) * 2.0) + (base_slack * 1.5) - (min_coalition_score * 0.1)
            task_proposals.append((final_task_score, tid, best_coalition))

    if not task_proposals:
        return None, {}

    # 6. Select Best Task and Coalition
    task_proposals.sort(key=lambda x: x[0], reverse=True)
    _, selected_tid, selected_coalition = task_proposals[0]

    return AppendTaskOperator(
        tugboat_ids=selected_coalition['tugs'],
        task_id=selected_tid,
        start_time=selected_coalition['start']
    ), {}