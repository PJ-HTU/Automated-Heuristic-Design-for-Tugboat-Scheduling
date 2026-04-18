from src.problems.mtrsp_md.components import *
import math

def spatiotemporal_regret_adaptive_v7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatiotemporal Regret-Based Collaborative Heuristic (SRCH).
    
    Synthesizes the strengths of bottleneck identification and multi-criteria balancing 
    by using a regret-based lookahead strategy. It prioritizes tasks where the 
    opportunity cost of delaying service is highest.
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

    # 2. Identify Candidates
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Assess Tugboat and Base Status
    tug_states = []
    base_counts = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_counts[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluate Tasks using Regret Logic
    task_proposals = []
    
    # Heuristic: Limit search to most urgent tasks to keep regret calculation efficient
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_scope = uncompleted[:min(len(uncompleted), 25)]

    for tid in search_scope:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['active'] and base_counts[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability and Timing
            tk_in = f"{tug['node']}_{tid}"
            if tk_in not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_in]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return to Home Base
            dest_node = num_tasks + abs(tug['b_id'])
            tk_out = f"{tid}_{dest_node}"
            if tk_out not in time_matrix: continue
            
            ret_time = time_matrix[tk_out]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            leg_fuel = (time_matrix[tk_in] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + leg_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'marginal_fuel': leg_fuel - (ret_time * tug_betas[k] * tug['hp'])
            })

        if not feasible_tugs: continue
        
        # Collaborative Coalition Building (Greedy for Efficiency)
        # Sort by: 1. Arrival Time (Synchronization), 2. Efficiency (Fuel/HP)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['marginal_fuel']))
        
        # We look for the best coalition (min start time, then min fuel)
        # and potentially a second-best to calculate regret
        task_options = []
        
        # Sliding window to find different possible start times/coalitions
        for i in range(len(feasible_tugs)):
            coalition = []
            curr_hp = 0.0
            max_arr = 0.0
            total_fuel = 0.0
            
            for j in range(i, len(feasible_tugs)):
                t = feasible_tugs[j]
                coalition.append(t['id'])
                curr_hp += t['hp']
                max_arr = max(max_arr, t['arr'])
                total_fuel += t['marginal_fuel']
                
                if curr_hp >= task_hp_req[t_idx]:
                    if len(coalition) <= task_max_vessels[t_idx]:
                        s_time = max(max_arr, task_tw_lower[t_idx])
                        # Score: Weight timing heavily, then fuel efficiency
                        score = (s_time * 100) + (total_fuel / 100.0)
                        task_options.append({'tugs': coalition[:], 'start': s_time, 'score': score})
                    break
        
        if task_options:
            task_options.sort(key=lambda x: x['score'])
            best_opt = task_options[0]
            # Regret is difference between best and second best option (if exists)
            regret = (task_options[1]['score'] - best_opt['score']) if len(task_options) > 1 else 500.0
            
            # Task priority score
            urgency = 1.0 - (task_tw_upper[t_idx] - best_opt['start']) / horizon
            task_priority = regret + (urgency * 200.0)
            
            task_proposals.append({
                'priority': task_priority,
                'op': AppendTaskOperator(best_opt['tugs'], tid, best_opt['start'])
            })

    if not task_proposals:
        return None, {}

    # 5. Return the operator with the highest regret/priority
    task_proposals.sort(key=lambda x: x['priority'], reverse=True)
    return task_proposals[0]['op'], {}