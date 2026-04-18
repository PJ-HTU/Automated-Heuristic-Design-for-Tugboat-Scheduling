import random

def worst_cost_removal_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Implements a Worst-Cost Removal strategy (LNS Destruction).
    Identifies tasks with the highest marginal fuel cost contribution and removes them.
    """
    from typing import List, Dict, Tuple

    class RemoveTaskOperator:
        """Operator to remove a task from all routes it is assigned to."""
        def __init__(self, task_id: int):
            self.task_id = task_id

        def run(self, solution):
            num_tasks = solution.num_tasks
            new_routes = [route[:] for route in solution.routes]
            new_task_tugboats = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items()}
            new_task_start_times = solution.task_start_times.copy()
            new_task_service_speeds = solution.task_service_speeds.copy()
            new_transit_speeds = solution.transit_speeds.copy()

            # Identify which tugboats are serving this task
            tugs_to_modify = new_task_tugboats.get(self.task_id, [])

            for tug_id in tugs_to_modify:
                route = new_routes[tug_id]
                if self.task_id not in route:
                    continue
                
                idx = route.index(self.task_id)
                prev_node = route[idx - 1] if idx > 0 else -1
                next_node = route[idx + 1] if idx < len(route) - 1 else num_tasks
                
                # Remove arcs related to the task
                keys_to_del = [
                    (tug_id, prev_node, self.task_id),
                    (tug_id, self.task_id, next_node)
                ]
                for k in keys_to_del:
                    if k in new_transit_speeds:
                        del new_transit_speeds[k]
                
                # Remove task from route
                route.pop(idx)
                
                # Reconnect the route if not empty
                if len(route) > 0:
                    # If we removed an intermediate task, we need a new transit speed for the bridge
                    # Default to medium speed (1) for simplicity in destruction phase
                    if prev_node != -1 or next_node != num_tasks:
                        new_transit_speeds[(tug_id, prev_node, next_node)] = 1
                elif prev_node == -1 and next_node == num_tasks:
                    # Route is now empty
                    pass

            # Cleanup task global data
            if self.task_id in new_task_tugboats:
                del new_task_tugboats[self.task_id]
            if self.task_id in new_task_start_times:
                del new_task_start_times[self.task_id]
            if self.task_id in new_task_service_speeds:
                del new_task_service_speeds[self.task_id]

            from Solution_Module import Solution # Assuming environment context
            return Solution(
                routes=new_routes,
                task_tugboats=new_task_tugboats,
                task_start_times=new_task_start_times,
                task_service_speeds=new_task_service_speeds,
                transit_speeds=new_transit_speeds,
                num_tasks=num_tasks
            )

    solution = problem_state['current_solution']
    solved_tasks = list(solution.task_tugboats.keys())

    if not solved_tasks:
        # If no tasks are solved, return a dummy or wait for next iteration
        return None, algorithm_data

    # Calculate marginal cost for each solved task
    task_costs = []
    for s_id in solved_tasks:
        cost = 0.0
        tugs = solution.task_tugboats[s_id]
        s_idx = s_id - 1
        
        # 1. Service Fuel
        speed_l = solution.task_service_speeds[s_id]
        rho_l = problem_state['speed_power_coefficients'][speed_l]
        dist_s = problem_state['task_service_distance'][s_idx]
        v_l = problem_state['speed_values'][speed_l]
        
        for k_id in tugs:
            hp = problem_state['tugboat_horsepower'][k_id]
            alpha = problem_state['tugboat_alpha'][k_id]
            # Service fuel formula: alpha * HP * (dist/v) * rho
            cost += alpha * hp * (dist_s / v_l) * rho_l
            
            # 2. Transit Fuel (Inbound)
            # Find the arc in transit_speeds
            for (t_id, prev_n, next_n), speed_idx in solution.transit_speeds.items():
                if t_id == k_id and next_n == s_id:
                    d_ij = problem_state['distance_matrix'].get(f"{prev_n if prev_n != -1 else 0}_{s_id}", 0)
                    beta = problem_state['tugboat_beta'][k_id]
                    rho_transit = problem_state['speed_power_coefficients'][speed_idx]
                    v_transit = problem_state['speed_values'][speed_idx]
                    cost += beta * hp * (d_ij / v_transit) * rho_transit
                    break
        
        task_costs.append((s_id, cost))

    # Sort tasks by cost descending
    task_costs.sort(key=lambda x: x[1], reverse=True)

    # Determinism vs Randomness: Use a randomized power factor to pick "worst" tasks
    # This prevents the heuristic from getting stuck in a cycle
    p = 3 # Power factor for biased selection
    idx = int(random.random()**p * len(task_costs))
    target_task_id = task_costs[idx][0]

    operator = RemoveTaskOperator(target_task_id)
    
    # Update algorithm data for tracking
    if 'removed_count' not in algorithm_data:
        algorithm_data['removed_count'] = 0
    algorithm_data['removed_count'] += 1
    algorithm_data['last_removed_task'] = target_task_id

    return operator, algorithm_data