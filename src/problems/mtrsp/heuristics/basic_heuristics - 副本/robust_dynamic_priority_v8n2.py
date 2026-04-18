from src.problems.mtrsp.components import *
import math

def robust_dynamic_priority_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Dynamic Priority Heuristic.
    
    Strategy:
    1. Dynamic Parameter Scaling: Adjusts weights based on instance-specific statistics.
    2. Normalized Multi-Objective Scoring: Prevents scale dominance between fuel and time.
    3. Opportunity Cost Lookahead: Considers the scarcity of high-HP tugboats.
    4. Slack-Optimized Scheduling: Balances early start times with deadline pressure.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 1. Dynamic Weighting based on instance stats
    avg_tw = problem_state.get('avg_time_window_width', 2.0)
    # Tight instances need more risk focus
    urgency_factor = 1.0 / (avg_tw + 0.5)
    
    completion_rate = len(assigned_tasks) / num_tasks
    fuel_w = 3.0 * (1.0 - completion_rate)
    risk_w = 2.0 + (5.0 * urgency_factor) + (3.0 * completion_rate)
    lookahead_w = 2.5

    # Calculate tugboat current states
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        if route:
            curr_t = 0.0
            curr_l = 0
            for tid in route:
                trav_t = time_matrix.get(f'{curr_l}_{tid}', 0.0)
                start_t = current_solution.task_start_times.get(tid, curr_t + trav_t)
                
                # Update fuel
                tug_fuel[k] += (tugboat_beta[k] * tugboat_hp[k] * trav_t + 
                               tugboat_alpha[k] * tugboat_hp[k] * task_service_time[tid-1])
                curr_t = start_t + task_service_time[tid-1]
                curr_l = tid
            tug_times[k] = curr_t
            tug_locs[k] = curr_l

    # Evaluation loop
    candidates = []
    
    # Pre-calculate high-HP task count for opportunity cost
    high_hp_threshold = sum(tugboat_hp) / num_tugboats
    remaining_high_hp_tasks = sum(1 for t in unassigned_tasks if task_min_hp[t-1] > high_hp_threshold)

    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        
        # Identify viable tugboats for this task
        viable = []
        for k in range(num_tugboats):
            trav_t = time_matrix.get(f'{tug_locs[k]}_{tid}', 0.0)
            arr_t = tug_times[k] + trav_t
            ret_t = time_matrix.get(f'{tid}_{num_tasks+1}', 0.0)
            
            if arr_t > task_tw_upper[t_idx]: continue
            
            f_task = (tugboat_beta[k] * tugboat_hp[k] * (trav_t + ret_t) + 
                     tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            if tug_fuel[k] + f_task > tugboat_fuel_cap[k]: continue
            
            viable.append({
                'id': k, 'arr': arr_t, 'hp': tugboat_hp[k], 
                'fuel_cost': f_task, 'reserve': 1.0 - (tug_fuel[k]/tugboat_fuel_cap[k])
            })
        
        if not viable: continue
        
        # Find best combination (minimal HP waste + earliest start)
        viable.sort(key=lambda x: (x['hp'], x['arr']))
        
        best_pool = None
        # Simple greedy pool selection
        for r in range(1, min(task_max_tugs[t_idx] + 1, len(viable) + 1)):
            from itertools import combinations
            for combo in combinations(viable, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp >= req_hp:
                    start_t = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    if start_t <= task_tw_upper[t_idx] and start_t + task_service_time[t_idx] <= planning_horizon:
                        hp_waste = total_hp - req_hp
                        # Opportunity cost: using high HP tugs for low HP tasks
                        opp_cost = 0
                        if req_hp < high_hp_threshold:
                            opp_cost = sum(1 for c in combo if c['hp'] > high_hp_threshold)
                        
                        score = -(start_t * 2.0 + hp_waste * 0.01 + opp_cost * 50.0)
                        if best_pool is None or score > best_pool['score']:
                            best_pool = {'ids': [c['id'] for c in combo], 'start': start_t, 'score': score, 'hp': total_hp}
            if best_pool and r >= 1: break # Heuristic: stop at smallest sufficient fleet size

        if not best_pool: continue

        # Calculate Risk and Lookahead
        tw_range = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        slack = task_tw_upper[t_idx] - best_pool['start']
        risk_score = 100.0 / (slack + 0.1) + 50.0 / (tw_range + 1.0)
        
        # Lookahead: how many unassigned tasks can the selected tugs still reach?
        reachable = 0
        for k_id in best_pool['ids']:
            for fut_id in unassigned_tasks:
                if fut_id == tid: continue
                if time_matrix.get(f'{tid}_{fut_id}', 999) + best_pool['start'] + task_service_time[t_idx] <= task_tw_upper[fut_id-1]:
                    reachable += 1
        lookahead_score = reachable / len(best_pool['ids'])

        candidates.append({
            'tid': tid, 'tugs': best_pool['ids'], 'start': best_pool['start'],
            'risk': risk_score, 'lookahead': lookahead_score, 'hp_eff': req_hp / best_pool['hp']
        })

    if not candidates:
        return None, algorithm_data

    # Normalize and Rank
    max_risk = max(c['risk'] for c in candidates) or 1.0
    max_la = max(c['lookahead'] for c in candidates) or 1.0
    
    for c in candidates:
        c['total_priority'] = (
            (c['risk'] / max_risk) * risk_w +
            (c['lookahead'] / max_la) * lookahead_w +
            (c['hp_eff']) * fuel_w
        )

    candidates.sort(key=lambda x: -x['total_priority'])
    selected = candidates[0]

    # Create Operator
    t_ids = selected['tugs']
    s_time = selected['start']
    
    # Check if we can use Append (all tugs are currently free until s_time)
    can_append = all(s_time >= tug_times[k] for k in t_ids)
    
    if can_append:
        operator = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=selected['tid'],
            start_time=s_time
        )
    else:
        # Fallback to insertion at the end of current routes
        operator = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=selected['tid'],
            positions=[len(current_solution.routes[k]) for k in t_ids] if len(t_ids) > 1 else len(current_solution.routes[t_ids[0]]),
            start_time=s_time
        )

    return operator, algorithm_data