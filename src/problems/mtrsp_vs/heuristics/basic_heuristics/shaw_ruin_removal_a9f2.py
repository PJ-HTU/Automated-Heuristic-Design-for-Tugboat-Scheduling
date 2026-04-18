import random
import math

def shaw_ruin_removal_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Implements a Shaw-based Ruin strategy to remove a cluster of related tasks.
    Diversity focus: Ruin-and-recreate (Removal operator).
    Relatedness is based on: Distance, Time, and Horsepower demand.
    """
    from copy import deepcopy

    class RemoveTasksOperator:
        def __init__(self, task_ids: list[int]):
            self.task_ids = task_ids

        def run(self, solution):
            # Create a deep copy to avoid modifying the original
            new_routes = [r[:] for r in solution.routes]
            new_task_tugboats = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items()}
            new_task_start_times = solution.task_start_times.copy()
            new_task_service_speeds = solution.task_service_speeds.copy()
            new_transit_speeds = solution.transit_speeds.copy()

            for task_id in self.task_ids:
                # 1. Remove from tugboat routes
                tugs_serving = new_task_tugboats.get(task_id, [])
                for tug_id in tugs_serving:
                    route = new_routes[tug_id]
                    if task_id in route:
                        idx = route.index(task_id)
                        prev_node = route[idx-1] if idx > 0 else -1
                        next_node = route[idx+1] if idx < len(route)-1 else solution.num_tasks
                        
                        # Remove old arcs
                        arcs_to_del = [
                            (tug_id, prev_node, task_id),
                            (tug_id, task_id, next_node)
                        ]
                        for arc in arcs_to_del:
                            if arc in new_transit_speeds:
                                del new_transit_speeds[arc]
                        
                        # Remove task
                        route.pop(idx)
                        
                        # Reconnect route with a default transit speed (medium)
                        new_transit_speeds[(tug_id, prev_node, next_node)] = 1

                # 2. Clear task data
                if task_id in new_task_tugboats: del new_task_tugboats[task_id]
                if task_id in new_task_start_times: del new_task_start_times[task_id]
                if task_id in new_task_service_speeds: del new_task_service_speeds[task_id]

            # Re-instantiate solution
            from solution_lib import Solution # Assuming Solution is in scope
            return Solution(
                routes=new_routes,
                task_tugboats=new_task_tugboats,
                task_start_times=new_task_start_times,
                task_service_speeds=new_task_service_speeds,
                transit_speeds=new_transit_speeds,
                num_tasks=solution.num_tasks
            )

    curr_sol = problem_state['current_solution']
    solved_tasks = list(curr_sol.task_tugboats.keys())
    
    if not solved_tasks:
        # Return a dummy neutral operator if no tasks to remove
        return None, algorithm_data

    # Parameters for Shaw removal
    num_to_remove = max(1, int(len(solved_tasks) * kwargs.get('ruin_fraction', 0.2)))
    phi = 2.0  # Relatedness exponent
    
    # 1. Select a seed task
    seed_id = random.choice(solved_tasks)
    removed_ids = [seed_id]
    
    # Pre-calculate normalized values for relatedness
    max_dist = max(problem_state['distance_matrix'].values()) if problem_state['distance_matrix'] else 1
    max_hp = max(problem_state['task_min_horsepower'])
    max_tw = problem_state['planning_horizon']

    while len(removed_ids) < num_to_remove:
        # Pick a task already in the removed set to find neighbors
        ref_id = random.choice(removed_ids)
        candidates = [t for t in solved_tasks if t not in removed_ids]
        if not candidates: break
        
        # Calculate relatedness R(i, j)
        relatedness = []
        for cand_id in candidates:
            # Distance term (Distance from exit of i to entrance of j)
            d_ij = problem_state['distance_matrix'].get(f'{ref_id}_{cand_id}', max_dist)
            # Time term (Difference in time window start)
            t_ij = abs(problem_state['task_time_window_lower'][ref_id-1] - problem_state['task_time_window_lower'][cand_id-1])
            # Demand term (Difference in HP requirement)
            h_ij = abs(problem_state['task_min_horsepower'][ref_id-1] - problem_state['task_min_horsepower'][cand_id-1])
            
            # Normalized score (Lower is more related)
            score = (d_ij / max_dist) + (t_ij / max_tw) + (h_ij / max_hp)
            relatedness.append((cand_id, score))
        
        # Sort by relatedness
        relatedness.sort(key=lambda x: x[1])
        
        # Select using a randomized greediness (Shaw selection)
        idx = int(math.pow(random.random(), phi) * len(relatedness))
        removed_ids.append(relatedness[idx][0])

    op = RemoveTasksOperator(removed_ids)
    return op, algorithm_data