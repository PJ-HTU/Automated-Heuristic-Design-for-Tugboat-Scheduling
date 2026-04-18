from src.problems.mtrsp_md.components import *
import math

def spatio_temporal_regret_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Aware Heuristic (STRAH).
    
    Focuses on identifying tasks with high 'regret' (limited alternative tugboat options)
    and optimizes coalition synchronization to minimize idle time.
    """
    
    # 1. Extract Problem Data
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

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Tugboat States and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        h_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(h_base)
        
        if routes[k]:
            base_usage[h_base] += 1
            prev = str(h_base)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                dist_time = time_matrix.get(travel_key, 0.0)
                c_fuel += (dist_time * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'base': h_base, 'hp': tug_hp[k]
        })

    # 4. Evaluate Tasks using Regret and Synchronization Logic
    best_op = None
    best_score = -float('inf')
    
    # Sort tasks by earliest possible start to look at immediate opportunities
    uncompleted.sort(key=lambda x: task_tw_lower[x-1])
    
    # Adaptive search window
    candidates = uncompleted[:min(len(uncompleted), 25)]
    
    for tid in candidates:
        t_idx = tid - 1
        possible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check
            if not routes[k] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            # Fuel check (Travel + Service + Return)
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            if max(arr_time, task_tw_lower[t_idx]) + task_durations[t_idx] + ret_time > horizon: continue
            
            possible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 'travel': time_matrix[travel_key]
            })
            
        if not possible_tugs: continue
        
        # Collaborative Selection: Minimize Synchronization Delay
        # We sort by arrival time to find the most 'ready' group
        possible_tugs.sort(key=lambda x: x['arr'])
        
        best_coalition = None
        min_sync_cost = float('inf')
        
        # Sliding window to find coalition with minimum max_arrival (earliest start)
        for i in range(len(possible_tugs)):
            current_group = []
            group_hp = 0.0
            for j in range(i, len(possible_tugs)):
                current_group.append(possible_tugs[j])
                group_hp += possible_tugs[j]['hp']
                if group_hp >= task_hp_req[t_idx]:
                    if len(current_group) <= task_max_vessels[t_idx]:
                        max_arr = current_group[-1]['arr']
                        sync_start = max(max_arr, task_tw_lower[t_idx])
                        
                        # Calculate Regret/Cost: (Total Travel Time) + (Sync Delay)
                        sync_delay = sum(sync_start - pt['arr'] for pt in current_group)
                        total_travel = sum(pt['travel'] for pt in current_group)
                        cost = total_travel + sync_delay
                        
                        if cost < min_sync_cost:
                            min_sync_cost = cost
                            best_coalition = (current_group, sync_start)
                    break
        
        if not best_coalition: continue
        
        # Scoring the Task Assignment
        coalition, start_t = best_coalition
        
        # 1. Regret Factor: Fewer available tugs for this task increases score
        regret_weight = 20.0 / (len(possible_tugs) + 1)
        
        # 2. Urgency: How much of the window is left?
        remaining_window = task_tw_upper[t_idx] - start_t
        urgency_score = 10.0 * (1.0 - (remaining_window / horizon))
        
        # 3. Efficiency: Normalized fuel/time cost
        efficiency_score = -1.5 * (min_sync_cost / horizon)
        
        # 4. Resource Intensity: Prefer clearing high HP tasks when resources are available
        hp_score = 2.0 * (task_hp_req[t_idx] / (sum(tug_hp)/num_tugboats))

        total_score = regret_weight + urgency_score + efficiency_score + hp_score
        
        if total_score > best_score:
            best_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in coalition],
                task_id=tid,
                start_time=start_t
            )

    return best_op, {}