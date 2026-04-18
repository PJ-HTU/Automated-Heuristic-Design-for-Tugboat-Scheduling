from src.problems.mtrsp.components import *
import math

def opportunity_cost_guided_p2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Opportunity-Cost Guided Collaborative Scheduler.
    
    Strategy:
    1. Identify 'Bottleneck Tasks': Tasks with the fewest feasible tugboat options.
    2. Calculate 'Opportunity Cost': For each feasible assignment, estimate how many 
       future tasks become impossible for the assigned tugboats.
    3. Multi-objective Scoring: Combine HP efficiency, temporal slack, and opportunity cost.
    4. Fleet Balancing: Prioritize tugboats with higher fuel reserves for long transits.
    """
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # Update algorithm tracking
    if 'assigned_count' not in algorithm_data:
        algorithm_data['assigned_count'] = 0
    algorithm_data['assigned_count'] = len(current_solution.task_tugboats)

    # 1. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tugboat_hp[k]
        })

    # 2. Evaluate Feasibility and Bottlenecks
    task_options = {} # task_id -> list of feasible tugboats
    for tid in unassigned_tasks:
        t_idx = tid - 1
        feasible_for_this_task = []
        for tug in tug_states:
            move_key = f"{tug['loc']}_{tid}"
            if move_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[move_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            # Basic fuel check (including return)
            ret_key = f"{tid}_{num_tasks + 1}"
            fuel_req = (time_matrix[move_key] + time_matrix.get(ret_key, 0)) * tug_beta[tug['id']] * tug['hp'] + \
                       task_service_time[t_idx] * tug_alpha[tug['id']] * tug['hp']
            
            if fuel_req <= tug['fuel_rem']:
                feasible_for_this_task.append({
                    'tug_id': tug['id'],
                    'start_time': start_time,
                    'fuel_cost': fuel_req
                })
        
        if feasible_for_this_task:
            task_options[tid] = feasible_for_this_task

    if not task_options:
        return None, algorithm_data

    # 3. Opportunity Cost & Scoring
    scored_assignments = []
    
    for tid, candidates in task_options.items():
        t_idx = tid - 1
        # Bottleneck factor: Inverse of number of tugboats that can reach this task
        bottleneck_score = 1.0 / len(candidates)
        
        # Try to find best grouping for this task
        candidates.sort(key=lambda x: x['start_time'])
        
        # We look for a subset of candidates that satisfy HP
        # Heuristic: Try to find a group that minimizes (HP_excess + Opportunity_Cost)
        for i in range(len(candidates)):
            current_group = []
            current_hp = 0
            latest_start = 0
            
            # Greedy group formation starting from candidate i
            for j in range(i, len(candidates)):
                cand = candidates[j]
                if cand['tug_id'] not in [c['tug_id'] for c in current_group]:
                    current_group.append(cand)
                    current_hp += tugboat_hp[cand['tug_id']]
                    latest_start = max(latest_start, cand['start_time'])
                
                if current_hp >= task_min_hp[t_idx]:
                    break
            
            if current_hp >= task_min_hp[t_idx] and len(current_group) <= task_max_tugs[t_idx]:
                # Calculate Opportunity Cost for this group
                # How many other tasks would become impossible for these tugboats?
                opp_cost = 0
                for member in current_group:
                    k_id = member['tug_id']
                    end_time = latest_start + task_service_time[t_idx]
                    for other_tid in unassigned_tasks:
                        if other_tid == tid: continue
                        o_idx = other_tid - 1
                        # If this other task was achievable before but not after
                        dist_to_other = time_matrix.get(f"{tid}_{other_tid}", 999)
                        if end_time + dist_to_other > task_tw_upper[o_idx]:
                            opp_cost += 1
                
                # Composite Score: Lower is better
                # Weighting: Penalty for unassigned tasks is high, so prioritize bottleneck and low opp_cost
                hp_efficiency = current_hp / task_min_hp[t_idx]
                time_slack = (task_tw_upper[t_idx] - latest_start) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
                
                score = (opp_cost * 2.0) + (hp_efficiency * 15.0) - (bottleneck_score * 50.0) - (time_slack * 10.0)
                
                scored_assignments.append({
                    'task_id': tid,
                    'tug_ids': [c['tug_id'] for c in current_group],
                    'start_time': latest_start,
                    'score': score
                })

    if not scored_assignments:
        return None, algorithm_data

    # 4. Selection
    scored_assignments.sort(key=lambda x: x['score'])
    best = scored_assignments[0]
    
    return AppendTaskOperator(
        tugboat_ids=best['tug_ids'] if len(best['tug_ids']) > 1 else best['tug_ids'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    ), algorithm_data