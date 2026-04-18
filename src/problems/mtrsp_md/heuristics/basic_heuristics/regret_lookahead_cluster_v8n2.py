import math
from typing import List, Dict, Union, Tuple

def regret_lookahead_cluster_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Lookahead strategy combined with Base-Task Clustering.
    Instead of choosing the cheapest insertion, it chooses the task that will be 
    hardest to place if not placed now (maximal difference between 1st and 2nd best insertion).
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    sol = problem_state['current_solution']
    
    # Identify unserved tasks
    served_tasks = set(sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    task_regrets = []

    for task_id in unserved_tasks:
        insertion_costs = []
        
        # We look for the best tugboat or group of tugboats for this task
        # To handle multi-base return, we only consider tugboats that can reach the task
        for k in range(num_tugboats):
            base_idx = tug_base_map[k]
            route = sol.routes[k]
            
            # Determine last node and departure time
            if not route:
                prev_node = base_idx # Start node is negative (e.g., -1)
                ready_time = 0.0
            else:
                prev_node = route[-1]
                ready_time = sol.task_start_times[prev_node] + task_dur[prev_node-1]
            
            # Travel time from previous node to task entrance
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix:
                continue
                
            arrival_time = ready_time + time_matrix[travel_key]
            start_time = max(arrival_time, task_tw_lower[task_id-1])
            
            # Check feasibility (Time Window and Fuel)
            if start_time <= task_tw_upper[task_id-1]:
                # Calculate simple cost: Travel time + potential wait
                cost = (start_time - ready_time) * tug_hp[k]
                insertion_costs.append((cost, k, start_time))
        
        # Sort costs to find Best and Second Best
        insertion_costs.sort(key=lambda x: x[0])
        
        if not insertion_costs:
            continue
            
        # If task requires multiple tugboats (Collaborative), we aggregate costs
        req_hp = task_min_hp[task_id-1]
        best_coalition = []
        current_hp = 0
        total_cost = 0
        latest_start = 0
        
        for cost, k, start in insertion_costs:
            best_coalition.append(k)
            current_hp += tug_hp[k]
            total_cost += cost
            latest_start = max(latest_start, start)
            if current_hp >= req_hp and len(best_coalition) <= task_max_tugs[task_id-1]:
                break
        
        if current_hp >= req_hp:
            # Find a "Second Best" by excluding the primary tugboat of the best coalition
            second_best_cost = float('inf')
            alt_coalition = []
            alt_hp = 0
            alt_total_cost = 0
            
            if len(insertion_costs) > len(best_coalition):
                # Simple logic: shift the window of tugboats
                for cost, k, start in insertion_costs[1:]:
                    alt_coalition.append(k)
                    alt_hp += tug_hp[k]
                    alt_total_cost += cost
                    if alt_hp >= req_hp and len(alt_coalition) <= task_max_tugs[task_id-1]:
                        second_best_cost = alt_total_cost
                        break
            
            regret = second_best_cost - total_cost if second_best_cost != float('inf') else 1000000
            task_regrets.append({
                'task_id': task_id,
                'regret': regret,
                'tug_ids': best_coalition,
                'start_time': latest_start
            })

    if not task_regrets:
        return None, algorithm_data

    # Select task with MAXIMAL regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_regrets[0]
    
    # Create the operator
    from target_operators import AppendTaskOperator
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['tug_ids'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start_time']
    )
    
    return operator, algorithm_data