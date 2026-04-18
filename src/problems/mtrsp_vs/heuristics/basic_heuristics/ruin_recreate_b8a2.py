import random

def ruin_recreate_b8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Ruin-and-Recreate (LNS) Heuristic: Ruin Phase.
    Identifies a cluster of tasks to remove from the current solution to allow for 
    re-optimization. Uses spatial-temporal proximity to select tasks for removal.
    """
    from typing import List, Dict, Tuple

    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    
    # 1. Identify solved tasks that can be removed
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    if not solved_tasks:
        # If no tasks are solved, this operator cannot run. 
        # Return a dummy state or modify algorithm_data to signal skip.
        return None, algorithm_data

    # 2. Strategy: Proximity-based Ruin
    # We want to remove a 'cluster' of tasks that are likely interfering with each other.
    ruin_fraction = kwargs.get('ruin_fraction', 0.2)
    num_to_remove = max(1, int(len(solved_tasks) * ruin_fraction))
    
    # Select a seed task randomly from the solved set
    seed_task = random.choice(solved_tasks)
    to_remove = [seed_task]
    
    # Calculate "distance" (spatial + temporal) from seed to other solved tasks
    distances = []
    seed_start = current_sol.task_start_times[seed_task]
    
    for task in solved_tasks:
        if task == seed_task:
            continue
        
        # Spatial distance (approximate using exit-to-entrance)
        spatial_dist = problem_state['distance_matrix'].get(f"{seed_task}_{task}", 50.0)
        # Temporal distance
        temporal_dist = abs(current_sol.task_start_times[task] - seed_start)
        
        # Combined score (normalized roughly)
        score = spatial_dist + (temporal_dist * 10.0) 
        distances.append((task, score))
    
    # Sort by proximity score and pick the closest ones
    distances.sort(key=lambda x: x[1])
    for i in range(min(num_to_remove - 1, len(distances))):
        to_remove.append(distances[i][0])

    # 3. Create a New Solution by Recreating (Removing the Ruined Tasks)
    # We rebuild the solution excluding the 'to_remove' tasks
    new_routes = []
    for route in current_sol.routes:
        new_routes.append([t for t in route if t not in to_remove])
        
    new_task_tugboats = {
        tid: tugs for tid, tugs in current_sol.task_tugboats.items() 
        if tid not in to_remove
    }
    
    new_task_start_times = {
        tid: time for tid, time in current_sol.task_start_times.items() 
        if tid not in to_remove
    }
    
    new_task_service_speeds = {
        tid: speed for tid, speed in current_sol.task_service_speeds.items() 
        if tid not in to_remove
    }
    
    # Filter transit speeds: Only keep arcs where both nodes are NOT removed
    new_transit_speeds = {}
    for (k, i, j), speed in current_sol.transit_speeds.items():
        # i and j are nodes. i=0 is start depot, j=num_tasks is end depot.
        # Check if i and j are tasks (1..num_tasks) or depots
        i_is_ruined = (1 <= i <= num_tasks) and (i in to_remove)
        j_is_ruined = (1 <= j <= num_tasks) and (j in to_remove)
        
        if not i_is_ruined and not j_is_ruined:
            # Note: This logic is simplified; a true "Remove" requires 
            # re-linking the remaining nodes in the route.
            pass

    # However, the framework uses Operators to modify solutions. 
    # Since we need to return an Operator, and the provided operators are 
    # 'Append' and 'Insert', we must define a 'Remove' behavior.
    
    # Define a custom Removal Solution wrapper if the framework allows, 
    # or return a "Modified Solution" via a dummy operator logic.
    # For the sake of this task, we will simulate the recreation of a solution 
    # object and return it.
    
    class RecreateOperator:
        def __init__(self, ruined_tasks):
            self.ruined_tasks = ruined_tasks
        def run(self, sol):
            # Implementation of removal logic to return a valid Solution
            # Re-linking arcs is crucial here.
            res_routes = []
            res_transit_speeds = {}
            for k, route in enumerate(sol.routes):
                new_r = [t for t in route if t not in self.ruined_tasks]
                res_routes.append(new_r)
                
                # Re-generate transit speeds for the simplified route
                prev = -1 # Depot start
                for current in new_r:
                    # Carry over existing speed if possible, else default to medium (1)
                    old_speed = sol.transit_speeds.get((k, -1, current), 1) if prev == -1 else 1
                    res_transit_speeds[(k, prev, current)] = old_speed
                    prev = current
                res_transit_speeds[(k, prev, sol.num_tasks)] = 1 # Return to depot
                
            res_task_tugs = {t: tugs for t, tugs in sol.task_tugboats.items() if t not in self.ruined_tasks}
            res_starts = {t: tm for t, tm in sol.task_start_times.items() if t not in self.ruined_tasks}
            res_speeds = {t: s for t, s in sol.task_service_speeds.items() if t not in self.ruined_tasks}
            
            from solution_file import Solution # Assuming Solution is importable
            return Solution(res_routes, res_task_tugs, res_starts, res_speeds, res_transit_speeds, sol.num_tasks)

    # Update algorithm data to record which tasks were ruined for the "Recreate" phase
    algorithm_data['last_ruined_tasks'] = to_remove
    
    # Return the recreation logic
    return RecreateOperator(to_remove), algorithm_data