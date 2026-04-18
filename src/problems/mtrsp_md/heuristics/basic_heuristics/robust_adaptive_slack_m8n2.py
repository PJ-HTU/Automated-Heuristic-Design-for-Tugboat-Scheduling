from src.problems.mtrsp_md.components import *
import math

def robust_adaptive_slack_m8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Adaptive Slack-Aware Heuristic (RASA).
    
    This version improves stability by using dynamic normalization of scoring components
    and a robust greedy coalition builder. It balances task criticality (bottlenecking)
    with geographical proximity and base resource management.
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

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {}
    for b_id in range(1, problem_state['num_bases'] + 1):
        base_usage[-b_id] = 0
        
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        base_usage[b_id] += (1 if routes[k] else 0)
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            prev = str(b_id)
            for tid in routes[k]:
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort uncompleted by deadline and then by HP requirement (harder first)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Consider a reasonable subset to maintain performance
    search_scope = uncompleted[:min(20, len(uncompleted))]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Base Capacity check for new departures
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'dist': time_matrix[travel_key],
                'slack': horizon - (early_start + task_durations[t_idx] + ret_time)
            })

        if not feasible_pool: continue

        # Resource Scarcity Metric
        total_hp = sum(f['hp'] for f in feasible_pool)
        if total_hp < task_hp_req[t_idx]: continue
        rsi = total_hp / (task_hp_req[t_idx] + 1.0)

        # Greedy Coalition Building (More stable than combinations)
        # Sort by cost efficiency and arrival time
        feasible_pool.sort(key=lambda x: (x['cost'] / x['hp'], x['arr']))
        
        selected_tugs = []
        current_hp = 0.0
        for f in feasible_pool:
            selected_tugs.append(f)
            current_hp += f['hp']
            if current_hp >= task_hp_req[t_idx] or len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        if current_hp >= task_hp_req[t_idx]:
            sync_start = max(max(f['arr'] for f in selected_tugs), task_tw_lower[t_idx])
            
            # Final feasible check for the coalition
            valid_coalition = True
            total_coalition_cost = 0
            for f in selected_tugs:
                total_coalition_cost += f['cost']
                dest_node = num_tasks + abs(tug_states[f['id']]['b_id'])
                if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                    valid_coalition = False
                    break
            
            if valid_coalition:
                # Normalized Scoring
                urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
                bottleneck = 1.0 / (rsi + 0.5)
                avg_slack = sum(f['slack'] for f in selected_tugs) / len(selected_tugs) / horizon
                
                # Base balance: penalize using tugs from heavily loaded bases
                base_balance = sum(base_usage[tug_states[f['id']]['b_id']] / base_caps[abs(tug_states[f['id']]['b_id'])-1] for f in selected_tugs if not routes[f['id']])
                
                # Composite Score
                score = (10.0 * bottleneck) + (6.0 * urgency) + (2.0 * avg_slack) - (0.0001 * total_coalition_cost) - (1.5 * base_balance)
                
                if score > max_global_score:
                    max_global_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[f['id'] for f in selected_tugs],
                        task_id=tid,
                        start_time=sync_start
                    )

    return best_op, {}