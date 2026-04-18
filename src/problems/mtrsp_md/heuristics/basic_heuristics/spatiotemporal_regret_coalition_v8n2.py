from src.problems.mtrsp_md.components import *
import math

def spatiotemporal_regret_coalition_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-based Coalition (STRC) Heuristic.
    
    Strategy:
    1. Multi-Dimensional Regret: Calculates the 'loss' if a task is not scheduled 
       immediately by comparing the best and second-best available tugboat coalitions.
    2. Temporal Anchoring: Prioritizes tasks that 'anchor' tugboats early in the horizon 
       to maximize downstream flexibility.
    3. Marginal Efficiency Coalition: Builds tugboat groups by selecting the most 
       fuel-efficient horsepower contributors first.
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

    # 3. Calculate Tugboat and Base States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': b_id})

    # 4. Evaluate Task Candidates with Regret Analysis
    task_evaluation = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        hp_req = task_hp_req[t_idx]
        
        # Step A: Find all individually feasible tugboats
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Return-to-base feasibility
            ret_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            # Fuel and Horizon constraint
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if (tug['fuel'] + f_trip <= tug_fuel_cap[k]) and \
               (max(arr_time, task_tw_lower[t_idx]) + task_durations[t_idx] + time_matrix[ret_key] <= horizon):
                
                # Efficiency Metric: Fuel per HP per hour of travel
                efficiency = f_trip / (tug['hp'] + 0.1)
                feasible_tugs.append({'id': k, 'arr': arr_time, 'hp': tug['hp'], 'eff': efficiency})
        
        if not feasible_tugs: continue
        
        # Step B: Coalition Building (Greedy by Efficiency)
        # We sort by efficiency to find the 'cheapest' way to meet HP requirement
        feasible_tugs.sort(key=lambda x: x['eff'])
        
        # We find up to two different coalitions to calculate regret
        coalitions = []
        # Simple sliding window/subset approach for two best coalitions
        for offset in range(min(2, len(feasible_tugs))):
            current_coalition = []
            current_hp = 0.0
            max_arr = 0.0
            
            for i in range(offset, len(feasible_tugs)):
                if len(current_coalition) >= task_max_vessels[t_idx]: break
                t_info = feasible_tugs[i]
                current_coalition.append(t_info)
                current_hp += t_info['hp']
                max_arr = max(max_arr, t_info['arr'])
                if current_hp >= hp_req: break
            
            if current_hp >= hp_req:
                start_t = max(max_arr, task_tw_lower[t_idx])
                # Score: Combination of efficiency, urgency, and early-start bonus
                total_eff = sum(c['eff'] for c in current_coalition)
                urgency = (horizon - task_tw_upper[t_idx]) / horizon
                score = 1000.0 - (total_eff * 0.1) - (start_t * 2.0) + (urgency * 50.0)
                coalitions.append({'tugs': [c['id'] for c in current_coalition], 'start': start_t, 'score': score})
        
        if coalitions:
            # Regret is the difference between best and second best score
            best_c = coalitions[0]
            regret = (best_c['score'] - coalitions[1]['score']) if len(coalitions) > 1 else (best_c['score'] * 0.5)
            task_evaluation.append({
                'tid': tid, 
                'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start']),
                'regret': regret,
                'score': best_c['score']
            })

    # 5. Select Best Task based on Regret + Performance Score
    if not task_evaluation:
        return None, {}

    # Combine absolute score and regret to pick the task
    task_evaluation.sort(key=lambda x: (x['regret'] * 0.7 + x['score'] * 0.3), reverse=True)
    
    return task_evaluation[0]['op'], {}