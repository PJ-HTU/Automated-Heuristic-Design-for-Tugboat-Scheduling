from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatiotemporal Regret-Based Coalition Heuristic (SRCH).
    
    This heuristic focuses on 'regret' logic—identifying tasks that will become 
    significantly more expensive or impossible to serve if not prioritized 
    immediately, while optimizing for synchronized coalition arrivals.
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

    # 3. Pre-calculate Tugboat States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        hb = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(hb)
        
        if routes[k]:
            base_usage[hb] += 1
            prev = str(hb)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += (t_travel * tug_betas[k] * tug_hp[k])
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'base': hb, 'hp': tug_hp[k], 'is_at_base': not routes[k]
        })

    # 4. Evaluate Candidates using Regret-like Logic
    # We look at the top N most urgent tasks and evaluate their best possible coalitions
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    candidates = uncompleted[:min(len(uncompleted), 15)]
    
    task_proposals = []

    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if tug['is_at_base'] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            travel_t = time_matrix[tk]
            arr_t = tug['time'] + travel_t
            start_t = max(arr_t, task_tw_lower[t_idx])
            
            if start_t > task_tw_upper[t_idx]: continue
            
            # Return check
            dest_node = num_tasks + abs(tug['base'])
            ret_k = f"{tid}_{dest_node}"
            if ret_k not in time_matrix: continue
            
            ret_t = time_matrix[ret_k]
            if start_t + task_durations[t_idx] + ret_t > horizon: continue
            
            # Fuel check
            fuel_req = (travel_t * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_t * tug_betas[k] * tug['hp'])
            
            if tug['fuel_used'] + fuel_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_t, 
                'cost': fuel_req - (ret_t * tug_betas[k] * tug['hp']),
                'base': tug['base']
            })

        if not feasible_tugs: continue
        
        # Sort tugs by arrival time to minimize waiting (Synchronization)
        feasible_tugs.sort(key=lambda x: x['arr'])
        
        # Sliding window to find the best coalition for this task
        best_coalition_for_task = None
        min_task_cost = float('inf')
        
        for i in range(len(feasible_tugs)):
            current_coalition = []
            cum_hp = 0.0
            max_arrival = 0.0
            total_fuel = 0.0
            
            for j in range(i, len(feasible_tugs)):
                ft = feasible_tugs[j]
                current_coalition.append(ft)
                cum_hp += ft['hp']
                max_arrival = max(max_arrival, ft['arr'])
                total_fuel += ft['cost']
                
                if cum_hp >= task_hp_req[t_idx]:
                    if len(current_coalition) <= task_max_vessels[t_idx]:
                        # Valid coalition found
                        st_time = max(max_arrival, task_tw_lower[t_idx])
                        if st_time <= task_tw_upper[t_idx]:
                            if total_fuel < min_task_cost:
                                min_task_cost = total_fuel
                                best_coalition_for_task = (current_coalition, st_time, total_fuel)
                    break 
        
        if best_coalition_for_task:
            coalition, st, cost = best_coalition_for_task
            
            # Scoring: Urgency + Cost + Regret Factor
            # Regret factor: if this task has few feasible tugs, RSI is low
            rsi = sum(t['hp'] for t in feasible_tugs) / (task_hp_req[t_idx])
            
            urgency = 1.0 - (task_tw_upper[t_idx] - st) / horizon
            tightness = task_durations[t_idx] / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
            
            # Base diversity bonus: prefer tugs from bases with more slack
            base_slack_bonus = 0.0
            for ct in coalition:
                if tug_states[ct['id']]['is_at_base']:
                    b_idx = abs(ct['base']) - 1
                    base_slack_bonus += (base_caps[b_idx] - base_usage[ct['base']]) / base_caps[b_idx]

            score = (8.0 * urgency) + (3.0 * tightness) + (5.0 / (rsi + 0.1)) + (1.0 * base_slack_bonus) - (cost / 5000.0)
            
            task_proposals.append({
                'op': AppendTaskOperator([t['id'] for t in coalition], tid, st),
                'score': score
            })

    if not task_proposals:
        return None, {}

    # Sort proposals by score and return the best
    task_proposals.sort(key=lambda x: x['score'], reverse=True)
    return task_proposals[0]['op'], {}