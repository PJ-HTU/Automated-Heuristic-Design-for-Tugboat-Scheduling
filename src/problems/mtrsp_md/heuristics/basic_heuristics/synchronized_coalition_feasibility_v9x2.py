from src.problems.mtrsp_md.components import *
import math

def synchronized_coalition_feasibility_v9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Synchronized Coalition Feasibility Heuristic (SCFH).
    
    Fixes feasibility issues by implementing strict cumulative state tracking for 
    time and fuel, and properly handling base capacity constraints for multi-base 
    routing.
    """
    
    # 1. Extract Problem Parameters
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

    # 3. Accurate State Tracking (Cumulative)
    tug_states = []
    # Base usage: count tugboats that have at least one task in their route
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        hb = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, float(hb), str(hb)
        
        if routes[k]:
            base_usage[hb] += 1
            prev_node = str(hb)
            for tid in routes[k]:
                # Travel to task
                t_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(t_key, 0.0)
                c_fuel += (travel_time * tug_betas[k] * tug_hp[k])
                
                # Service task
                # Use actual task start time from solution for accuracy
                c_time = task_start_times[tid]
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time += task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'base': hb, 'hp': tug_hp[k], 'is_idle': not routes[k]
        })

    # 4. Evaluate Coalitions for Uncompleted Tasks
    # Sort by urgency (earliest deadline)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    candidates = uncompleted[:min(len(uncompleted), 20)]
    
    task_proposals = []

    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check - Only applies if starting a new route
            if tug['is_idle']:
                b_idx = abs(tug['base']) - 1
                if base_usage[tug['base']] >= base_caps[b_idx]:
                    continue
            
            # Reachability check
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            travel_t = time_matrix[tk]
            arr_t = tug['time'] + travel_t
            if arr_t > task_tw_upper[t_idx]: continue
            
            # Earliest possible start for this specific tugboat
            potential_start = max(arr_t, task_tw_lower[t_idx])
            
            # C4/C9: Return to home base check
            dest_node = num_tasks + abs(tug['base'])
            ret_k = f"{tid}_{dest_node}"
            if ret_k not in time_matrix: continue
            
            ret_t = time_matrix[ret_k]
            # C11: Planning horizon check
            if potential_start + task_durations[t_idx] + ret_t > horizon: continue
            
            # C14: Cumulative Fuel check
            fuel_for_this_leg = (travel_t * tug_betas[k] * tug_hp[k]) + \
                                (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                                (ret_t * tug_betas[k] * tug_hp[k])
            
            if tug['fuel_used'] + fuel_for_this_leg > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_t, 
                'marginal_fuel': fuel_for_this_leg - (ret_t * tug_betas[k] * tug_hp[k])
            })

        if not feasible_tugs: continue
        
        # Sort by arrival time to minimize idle waiting (Synchronization)
        feasible_tugs.sort(key=lambda x: x['arr'])
        
        # Sliding window to find the most efficient coalition
        for i in range(len(feasible_tugs)):
            coalition = []
            cum_hp = 0.0
            max_arr = 0.0
            total_fuel = 0.0
            
            for j in range(i, len(feasible_tugs)):
                ft = feasible_tugs[j]
                coalition.append(ft)
                cum_hp += ft['hp']
                max_arr = max(max_arr, ft['arr'])
                total_fuel += ft['marginal_fuel']
                
                # Check C1 (Tug Count) and C2 (Horsepower)
                if len(coalition) > task_max_vessels[t_idx]: break
                
                if cum_hp >= task_hp_req[t_idx]:
                    # Valid coalition found
                    start_time = max(max_arr, task_tw_lower[t_idx])
                    
                    # Scoring: Combination of urgency, resource efficiency, and Slack
                    urgency = (horizon - task_tw_upper[t_idx]) / horizon
                    hp_efficiency = task_hp_req[t_idx] / cum_hp
                    
                    score = (10.0 * urgency) + (5.0 * hp_efficiency) - (total_fuel / 1000.0)
                    
                    task_proposals.append({
                        'op': AppendTaskOperator([t['id'] for t in coalition], tid, start_time),
                        'score': score
                    })
                    break # Found smallest coalition starting from i

    if not task_proposals:
        return None, {}

    # Return highest scoring feasible operator
    task_proposals.sort(key=lambda x: x['score'], reverse=True)
    return task_proposals[0]['op'], {}