import random
import math

def ruin_and_recreate_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate Heuristic:
    1. Ruin: Removes 'expensive' tasks based on a regret-like distance cost.
    2. Recreate: Re-inserts tasks into the best available positions considering fuel and time.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    
    # Identify currently solved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    # If no tasks are solved, we cannot ruin; return a dummy or skip
    if not solved_tasks:
        return None, algorithm_data

    # --- RUIN PHASE: Remove a percentage of tasks ---
    # We target tasks that have high transit distances/costs in their current routes
    ruin_count = max(1, int(len(solved_tasks) * 0.2))
    task_costs = []
    
    for task_id in solved_tasks:
        tugs = current_sol.task_tugboats[task_id]
        cost = 0
        for k in tugs:
            route = current_sol.routes[k]
            idx = route.index(task_id)
            prev_node = route[idx-1] if idx > 0 else -1 # -1 maps to depot 0
            next_node = route[idx+1] if idx < len(route)-1 else num_tasks # num_tasks maps to depot n+1
            
            # Distance cost calculation
            d_in = dist_matrix.get(f"{prev_node+1 if prev_node != -1 else 0}_{task_id}", 0)
            d_out = dist_matrix.get(f"{task_id}_{next_node+1}", 0)
            cost += (d_in + d_out)
        task_costs.append((task_id, cost))
    
    # Sort by cost descending and pick top tasks to remove
    task_costs.sort(key=lambda x: x[1], reverse=True)
    to_remove = [t[0] for t in task_costs[:ruin_count]]
    
    # Construct a new solution state without these tasks
    # (In this framework, we do this by creating an operator for one of the removed tasks)
    # To comply with the operator framework, we pick one "ruined" task to re-insert 
    # or one unassigned task to insert into a better spot.
    
    target_task = to_remove[0] if to_remove else None
    if not target_task:
        return None, algorithm_data

    # --- RECREATE PHASE: Find the best insertion point ---
    best_op = None
    min_insertion_cost = float('inf')
    
    # Try different tugboat combinations and positions
    # For simplicity and diversity, we try inserting the target_task into routes 
    # that have enough remaining horsepower and time slack.
    
    available_tugs = list(range(problem_state['num_tugboats']))
    # Filter tugs that can satisfy HP alone or in small groups
    for k in available_tugs:
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k >= problem_state['task_min_horsepower'][target_task - 1]:
            # Try every position in route k
            route_k = current_sol.routes[k]
            for pos in range(len(route_k) + 1):
                # Try medium speed (1) as default for balance
                service_speed = 1
                transit_speed = 1
                
                # Calculate estimated start time based on previous task in route
                if pos == 0:
                    prev_finish = 0
                    travel_dist = dist_matrix.get(f"0_{target_task}", 0)
                else:
                    prev_task = route_k[pos-1]
                    prev_service_time = problem_state['task_service_distance'][prev_task-1] / problem_state['speed_values'][1]
                    prev_finish = current_sol.task_start_times[prev_task] + prev_service_time
                    travel_dist = dist_matrix.get(f"{prev_task}_{target_task}", 0)
                
                arrival_time = prev_finish + (travel_dist / problem_state['speed_values'][transit_speed])
                start_time = max(arrival_time, problem_state['task_time_window_lower'][target_task-1])
                
                # Check feasibility
                if start_time <= problem_state['task_time_window_upper'][target_task-1]:
                    # Simple cost: transit distance increase
                    if pos < len(route_k):
                        next_task = route_k[pos]
                        d_new = travel_dist + dist_matrix.get(f"{target_task}_{next_task}", 0)
                        d_old = dist_matrix.get(f"{route_k[pos-1] if pos > 0 else 0}_{next_task}", 0)
                        insertion_cost = d_new - d_old
                    else:
                        insertion_cost = travel_dist + dist_matrix.get(f"{target_task}_{num_tasks + 1}", 0)
                    
                    if insertion_cost < min_insertion_cost:
                        min_insertion_cost = insertion_cost
                        from InsertTaskOperator import InsertTaskOperator
                        best_op = InsertTaskOperator(
                            tugboat_ids=[k],
                            task_id=target_task,
                            positions=[pos],
                            start_time=start_time,
                            service_speed=service_speed,
                            transit_speeds_to=[transit_speed],
                            transit_speeds_from=[transit_speed]
                        )

    return best_op, algorithm_data