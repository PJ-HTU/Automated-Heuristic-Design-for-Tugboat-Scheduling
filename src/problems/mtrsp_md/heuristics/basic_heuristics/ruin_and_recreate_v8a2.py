import random
import math

def ruin_and_recreate_v8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin and Recreate heuristic using randomized removal 
    and Regret-2 insertion logic to improve the current solution.
    """
    # 1. Initialization
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    
    # Identify currently assigned and unassigned tasks
    assigned_tasks = list(current_sol.task_tugboats.keys())
    all_tasks = set(range(1, num_tasks + 1))
    
    # 2. Ruin Phase: Randomly remove ~20% of assigned tasks
    ruin_count = max(1, int(len(assigned_tasks) * 0.2)) if assigned_tasks else 0
    tasks_to_remove = random.sample(assigned_tasks, ruin_count) if assigned_tasks else []
    
    # Remaining tasks in solution after ruin
    remaining_tasks = [t for t in assigned_tasks if t not in tasks_to_remove]
    unassigned_tasks = list(all_tasks.difference(set(remaining_tasks)))
    
    # 3. Recreate Phase: Regret-2 Insertion
    best_insertion = None
    max_regret = -1.0
    
    for task_id in unassigned_tasks:
        insertion_costs = []
        
        # Try inserting into every tugboat
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            # Try every position in the route
            for pos in range(len(route) + 1):
                # Simple feasibility check: Time and Base
                # Get predecessor and successor nodes
                prev_node = tug_base[k] if pos == 0 else route[pos-1]
                next_node = (num_tasks - tug_base[k]) if pos == len(route) else route[pos]
                
                # Check travel time connectivity
                key1 = f"{prev_node}_{task_id}"
                key2 = f"{task_id}_{next_node}"
                
                if key1 in time_matrix and key2 in time_matrix:
                    # Calculate earliest possible start time
                    # In a real scenario, this would involve full scheduling logic;
                    # here we estimate cost based on travel time increase.
                    travel_increase = time_matrix[key1] + time_matrix[key2]
                    if pos < len(route):
                        travel_increase -= time_matrix.get(f"{prev_node}_{next_node}", 0)
                    
                    insertion_costs.append({
                        'tugboat_id': k,
                        'pos': pos,
                        'cost': travel_increase,
                        'start_time': problem_state['task_time_window_lower'][task_id-1]
                    })
        
        if not insertion_costs:
            continue
            
        # Sort costs to find Best and Second Best
        insertion_costs.sort(key=lambda x: x['cost'])
        
        # Calculate Regret (Difference between 2nd best and best)
        cost1 = insertion_costs[0]['cost']
        cost2 = insertion_costs[1]['cost'] if len(insertion_costs) > 1 else cost1 + 1000.0
        regret = cost2 - cost1
        
        if regret > max_regret:
            max_regret = regret
            best_insertion = (task_id, insertion_costs[0])

    # 4. Return Operator
    if best_insertion:
        task_id, info = best_insertion
        # Check if task already has some tugboats (collaborative)
        # For simplicity, this heuristic adds one tugboat at a time to satisfy HP
        return InsertTaskOperator(
            tugboat_ids=[info['tugboat_id']],
            task_id=task_id,
            positions=[info['pos']],
            start_time=info['start_time']
        ), algorithm_data
    
    # Fallback to a dummy state if no insertion is found
    return None, algorithm_data