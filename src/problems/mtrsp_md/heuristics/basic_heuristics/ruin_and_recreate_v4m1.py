import random
import math

def ruin_and_recreate_v4m1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate heuristic (LNS logic).
    Strategy: Random Ruin + Regret-based Reinsertion.
    """
    # 1. Initialization and Input Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    
    # 2. Ruin Phase: Select tasks to remove
    completed_tasks = list(current_sol.task_tugboats.keys())
    if not completed_tasks:
        # If empty, try to insert an uncompleted task greedily as a fallback
        all_tasks = set(range(1, num_tasks + 1))
        uncompleted = list(all_tasks - set(completed_tasks))
        target_task = random.choice(uncompleted) if uncompleted else 1
        # Simple insertion attempt at the end of a suitable boat
        for k in range(num_tugboats):
            return AppendTaskOperator(k, target_task, tw_lower[target_task-1]), algorithm_data
    
    # Ruin size: remove ~20% of completed tasks
    ruin_size = max(1, int(len(completed_tasks) * 0.2))
    tasks_to_remove = random.sample(completed_tasks, ruin_size)
    
    # For this specific operator-based framework, we pick ONE task from the 'ruined' 
    # or 'uncompleted' set and find its BEST insertion point (Recreate).
    uncompleted = list(set(range(1, num_tasks + 1)) - set(completed_tasks) | set(tasks_to_remove))
    if not uncompleted:
        return None, algorithm_data # No changes possible

    target_task = random.choice(uncompleted)
    req_hp = task_min_hp[target_task-1]
    max_tugs = task_max_tugs[target_task-1]
    
    # 3. Recreate Phase: Identify Best Insertion (Regret-style evaluation)
    best_op = None
    min_cost_increase = float('inf')
    
    # Try all tugboats to serve this task
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        
        # Try all insertion positions in the route
        for pos in range(len(route) + 1):
            # Check feasibility (simplified temporal check)
            # Find arrival time
            if pos == 0:
                prev_node = home_base
                arrival_time = time_matrix.get(f"{prev_node}_{target_task}", 0)
            else:
                prev_node = route[pos-1]
                prev_start = current_sol.task_start_times[prev_node]
                arrival_time = prev_start + serv_time[prev_node-1] + time_matrix.get(f"{prev_node}_{target_task}", 0)
            
            start_time = max(arrival_time, tw_lower[target_task-1])
            
            # Basic Feasibility
            if start_time > tw_upper[target_task-1]:
                continue
            
            # Check next task in route if exists
            if pos < len(route):
                next_node = route[pos]
                travel_to_next = time_matrix.get(f"{target_task}_{next_node}", 0)
                if start_time + serv_time[target_task-1] + travel_to_next > current_sol.task_start_times[next_node]:
                    continue
            
            # Calculate local "cost" (travel time delta)
            if pos == 0:
                if len(route) == 0:
                    cost_delta = time_matrix.get(f"{home_base}_{target_task}", 0)
                else:
                    cost_delta = time_matrix.get(f"{home_base}_{target_task}", 0) + \
                                 time_matrix.get(f"{target_task}_{route[0]}", 0) - \
                                 time_matrix.get(f"{home_base}_{route[0]}", 0)
            elif pos == len(route):
                cost_delta = time_matrix.get(f"{route[-1]}_{target_task}", 0)
            else:
                cost_delta = time_matrix.get(f"{route[pos-1]}_{target_task}", 0) + \
                             time_matrix.get(f"{target_task}_{route[pos]}", 0) - \
                             time_matrix.get(f"{route[pos-1]}_{route[pos]}", 0)
            
            # Heuristic: Prioritize HP efficiency (don't waste big boats on small tasks)
            hp_efficiency = abs(tug_hp[k] - req_hp)
            total_score = cost_delta * 10 + hp_efficiency
            
            if total_score < min_cost_increase:
                # Check if tugboat alone can handle HP or if we need collaboration 
                # (For simplicity in this operator, we try single insertion first)
                if tug_hp[k] >= req_hp:
                    min_cost_increase = total_score
                    best_op = InsertTaskOperator(k, target_task, pos, start_time)

    # 4. Return the best reconstruction move found
    if best_op:
        return best_op, algorithm_data
    
    # Fallback: if insertion fails, return a dummy or None to let the HH pick another
    return None, algorithm_data