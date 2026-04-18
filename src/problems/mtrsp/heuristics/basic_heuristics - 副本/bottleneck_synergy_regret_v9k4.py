from src.problems.mtrsp.components import *
import math

def bottleneck_synergy_regret_v9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Bottleneck-aware Synergy Regret Heuristic.
    
    This heuristic identifies bottleneck resources (high-HP tugboats) and 
    evaluates task assignments based on a hybrid of temporal slack, 
    multi-tugboat synchronization synergy, and resource opportunity cost.
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Extract Parameters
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
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Resource Analysis: Identify Bottleneck Tugboats
    avg_hp = sum(tugboat_hp) / num_tugboats
    is_bottleneck_tug = [hp > avg_hp * 1.2 for hp in tugboat_hp]
    
    # 2. Get Current State of Tugboats
    tugboat_states = []
    for k in range(num_tugboats):
        # Using helper logic to determine current position and time
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0 # Depot
        fuel_consumed = 0.0
        
        if route:
            for tid in route:
                t_idx = tid - 1
                travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
                fuel_consumed += tugboat_beta[k] * tugboat_hp[k] * travel
                
                start_t = current_solution.task_start_times[tid]
                fuel_consumed += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                curr_time = start_t + task_service_time[t_idx]
                curr_loc = tid
        
        tugboat_states.append({'time': curr_time, 'loc': curr_loc, 'fuel': fuel_consumed})

    # 3. Task Evaluation Function
    def evaluate_task(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        
        # Calculate feasibility and cost for every tugboat
        options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_in = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            travel_out = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_in
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx] or (start_time + task_service_time[t_idx]) > planning_horizon:
                continue
                
            f_service = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            f_transit = tugboat_beta[k] * tugboat_hp[k] * (travel_in + travel_out)
            
            if state['fuel'] + f_service + f_transit > tugboat_fuel_cap[k]:
                continue
            
            options.append({
                'id': k,
                'start': start_time,
                'cost': f_service + f_transit,
                'hp': tugboat_hp[k],
                'is_bottleneck': is_bottleneck_tug[k]
            })
            
        if not options:
            return None

        # Sort options by cost and then by bottleneck status (prefer non-bottleneck for small tasks)
        # If task requires low HP, we penalize using bottleneck tugboats
        def tug_rank(opt):
            bottleneck_penalty = 5000.0 if (opt['is_bottleneck'] and req_hp < avg_hp) else 0.0
            return opt['cost'] + bottleneck_penalty

        options.sort(key=tug_rank)
        
        # Find the best combination (Greedy Synergy)
        combos = []
        for i in range(len(options)):
            current_combo = [options[i]]
            
            # Check if single tugboat works
            if current_combo[0]['hp'] >= req_hp:
                combos.append({
                    'tugs': [c['id'] for c in current_combo],
                    'total_cost': sum(c['cost'] for c in current_combo),
                    'start_time': max(c['start'] for c in current_combo)
                })
            else:
                # Try to add more tugboats to meet HP
                for j in range(i + 1, len(options)):
                    current_combo.append(options[j])
                    temp_hp = sum(c['hp'] for c in current_combo)
                    if temp_hp >= req_hp:
                        if len(current_combo) <= task_max_tugs[t_idx]:
                            # Check if synchronized start is still valid
                            max_start = max(c['start'] for c in current_combo)
                            if max_start <= task_tw_upper[t_idx]:
                                combos.append({
                                    'tugs': [c['id'] for c in current_combo],
                                    'total_cost': sum(c['cost'] for c in current_combo),
                                    'start_time': max_start
                                })
                        break
            if len(combos) >= 2:
                break
        
        return combos

    # 4. Scoring all unassigned tasks
    scored_tasks = []
    time_progress = problem_state.get('time_progress', 0.0)
    
    for task_id in unassigned_tasks:
        combos = evaluate_task(task_id)
        if not combos:
            continue
            
        best = combos[0]
        # Regret: Difference to second best combo
        regret = (combos[1]['total_cost'] - best['total_cost']) if len(combos) > 1 else 10000.0
        
        # Slack: normalized by planning horizon
        t_idx = task_id - 1
        slack = task_tw_upper[t_idx] - best['start_time']
        
        # Dynamic Weighting: as time progress increases, slack becomes more important than fuel regret
        slack_weight = 2000.0 * (1.0 + time_progress)
        regret_weight = 1.0
        
        # Synergy bonus: reward combinations that start close to their earliest possible arrivals
        # (minimizes idle time)
        synergy_score = 500.0 / (1.0 + (best['start_time'] - min(tugboat_states[k]['time'] for k in best['tugs'])))
        
        priority = (regret * regret_weight) + (slack_weight / (slack + 0.1)) + synergy_score
        
        scored_tasks.append({
            'task_id': task_id,
            'priority': priority,
            'data': best
        })

    if not scored_tasks:
        return None, algorithm_data

    # 5. Execute best task
    scored_tasks.sort(key=lambda x: x['priority'], reverse=True)
    best_task = scored_tasks[0]
    
    op_data = best_task['data']
    
    operator = AppendTaskOperator(
        tugboat_ids=op_data['tugs'] if len(op_data['tugs']) > 1 else op_data['tugs'][0],
        task_id=best_task['task_id'],
        start_time=op_data['start_time']
    )

    return operator, algorithm_data