from src.problems.mtrsp.components import *
import math

def slack_based_regret_insertion_k8w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A regret-based insertion heuristic that prioritizes tasks with limited 
    scheduling flexibility (slack) and high competition for efficient tugboats.
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Extract parameters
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
    
    # Identified unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        fuel_used = 0.0
        curr_time = 0.0
        curr_loc = 0 # Depot
        
        if route:
            for task_id in route:
                t_idx = task_id - 1
                # Travel
                d_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * d_time
                # Service
                start_t = current_solution.task_start_times[task_id]
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                curr_time = start_t + task_service_time[t_idx]
                curr_loc = task_id
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used
        })

    def eval_task_assignment(task_id):
        """Finds feasible tugboat combinations and returns the best and second best cost."""
        t_idx = task_id - 1
        feasible_combos = []
        
        # Calculate individual tugboat feasibility for this task
        tug_options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            if start_time > task_tw_upper[t_idx] or end_time > planning_horizon:
                continue
                
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
                
            tug_options.append({
                'id': k,
                'start_time': start_time,
                'hp': tugboat_hp[k],
                'fuel_cost': service_fuel + transit_fuel
            })
        
        if not tug_options:
            return None

        # Simple greedy selection of tugboats for this specific task
        tug_options.sort(key=lambda x: (x['fuel_cost'], x['start_time']))
        
        # Try to find valid combinations
        # Strategy: Minimum tugboats that satisfy HP
        selected = []
        current_hp = 0.0
        max_start = 0.0
        total_cost = 0.0
        
        for opt in tug_options:
            selected.append(opt['id'])
            current_hp += opt['hp']
            max_start = max(max_start, opt['start_time'])
            total_cost += opt['fuel_cost']
            
            if len(selected) <= task_max_tugs[t_idx] and current_hp >= task_min_hp[t_idx]:
                # Check if the max_start is still valid for all selected
                if max_start <= task_tw_upper[t_idx]:
                    feasible_combos.append({'tugs': list(selected), 'cost': total_cost, 'start': max_start})
                if len(feasible_combos) >= 2: break 

        return feasible_combos

    # Analyze all tasks to find the one with the highest regret or highest urgency
    task_evals = []
    for task_id in unassigned_tasks:
        combos = eval_task_assignment(task_id)
        if not combos:
            continue
            
        best = combos[0]
        # Regret is the cost difference to the next best option (or a penalty if no other option)
        regret = (combos[1]['cost'] - best['cost']) if len(combos) > 1 else 5000.0
        
        # Slack is how much longer the task can wait
        t_idx = task_id - 1
        slack = task_tw_upper[t_idx] - best['start']
        slack_penalty = 1.0 / (slack + 0.5)
        
        # Priority: high regret, low slack
        priority_score = regret + (slack_penalty * 2000.0)
        
        task_evals.append({
            'task_id': task_id,
            'priority': priority_score,
            'operator_data': best
        })

    if not task_evals:
        return None, algorithm_data

    # Pick the task that we 'regret' not scheduling the most
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    best_eval = task_evals[0]
    
    # Construct Operator
    op_data = best_eval['operator_data']
    target_tugs = op_data['tugs']
    
    # We use Append because eval_task_assignment checks feasibility at the end of current routes
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
        task_id=best_eval['task_id'],
        start_time=op_data['start']
    )

    return operator, algorithm_data