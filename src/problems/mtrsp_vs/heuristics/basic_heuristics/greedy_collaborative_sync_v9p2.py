import math
import random
from typing import List, Dict, Union, Optional, Tuple

def greedy_collaborative_sync_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Instance #18 (low differentiation).
    Focuses on 'HP-Clustering' and 'Synchronized Insertion'. 
    It prioritizes tasks with high HP demand by grouping tugboats with complementary 
    capacities and uses a balanced speed strategy to maximize time-window slack.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # Sort tasks by a combination of HP demand (primary) and TW tightness (secondary)
    # Instance 18 characteristics suggest HP supply is the bottleneck
    unsolved_tasks.sort(key=lambda x: (
        -problem_state['task_min_horsepower'][x-1], 
        problem_state['task_time_window_lower'][x-1]
    ))

    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']

    for task_id in unsolved_tasks:
        min_hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_req = problem_state['task_max_tugs'][task_id-1]
        tw_start = problem_state['task_time_window_lower'][task_id-1]
        tw_end = problem_state['task_time_window_upper'][task_id-1]
        service_dist = problem_state['task_service_distance'][task_id-1]

        # Evaluate potential tugboats based on their current end-of-route status
        tug_candidates = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else 0
            
            # Use '1' (Medium) as default transit speed for estimation
            transit_key = f"{last_node}_{task_id}" if last_node != 0 else f"0_{task_id}"
            if transit_key not in dist_matrix: continue
            
            dist_to = dist_matrix[transit_key]
            # Calculate earliest arrival at medium speed
            arrival_time = 0
            if route:
                # Need to estimate finish time of last task
                prev_task = route[-1]
                prev_start = current_sol.task_start_times[prev_task]
                prev_speed_idx = current_sol.task_service_speeds[prev_task]
                prev_service_time = problem_state['task_service_distance'][prev_task-1] / speed_values[prev_speed_idx]
                arrival_time = prev_start + prev_service_time + (dist_to / speed_values[1])
            else:
                arrival_time = dist_to / speed_values[1]
            
            if arrival_time <= tw_end:
                tug_candidates.append({
                    'id': k,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'arrival': arrival_time
                })

        # Try to find a subset of tugboats that satisfy HP and MaxTug constraints
        # Sort candidates by HP per unit of arrival delay
        tug_candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0
        for cand in tug_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
                break
        
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
            # Determine synchronized start time (max of arrivals and TW start)
            actual_start = max(tw_start, max(t['arrival'] for t in selected_tugs))
            
            if actual_start <= tw_end:
                # Check if tugboats have fuel (simplified check for heuristic)
                # We use Medium speed (1) for service and transit
                tug_ids = [t['id'] for t in selected_tugs]
                
                # transit_speeds_to: using 1 (medium) for stability
                # transit_speeds_from: using 1 (medium) to return to depot
                try:
                    op = AppendTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        start_time=actual_start,
                        service_speed=1, 
                        transit_speeds_to=[1] * len(tug_ids),
                        transit_speeds_from=[1] * len(tug_ids)
                    )
                    return op, algorithm_data
                except:
                    continue

    return None, algorithm_data

class BaseOperator:
    pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time, service_speed, transit_speeds_to, transit_speeds_from=None):
        if isinstance(tugboat_ids, int):
            self.tugboat_ids = [tugboat_ids]
        else:
            self.tugboat_ids = sorted(tugboat_ids)
        self.task_id = task_id
        self.start_time = start_time
        self.service_speed = service_speed
        self.transit_speeds_to = transit_speeds_to if isinstance(transit_speeds_to, list) else [transit_speeds_to]*len(self.tugboat_ids)
        self.transit_speeds_from = transit_speeds_from if isinstance(transit_speeds_from, list) else [1]*len(self.tugboat_ids)

    def run(self, solution):
        new_routes = [route[:] for route in solution.routes]
        new_task_tugboats = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items()}
        new_task_start_times = solution.task_start_times.copy()
        new_task_service_speeds = solution.task_service_speeds.copy()
        new_transit_speeds = solution.transit_speeds.copy()
        
        for i, tugboat_id in enumerate(self.tugboat_ids):
            if len(new_routes[tugboat_id]) == 0:
                from_node = -1
            else:
                from_node = new_routes[tugboat_id][-1]
                old_arc = (tugboat_id, from_node, solution.num_tasks)
                if old_arc in new_transit_speeds:
                    del new_transit_speeds[old_arc]
            
            new_routes[tugboat_id].append(self.task_id)
            new_transit_speeds[tugboat_id, from_node, self.task_id] = self.transit_speeds_to[i]
            new_transit_speeds[tugboat_id, self.task_id, solution.num_tasks] = self.transit_speeds_from[i]
            
        new_task_tugboats[self.task_id] = sorted(self.tugboat_ids)
        new_task_start_times[self.task_id] = self.start_time
        new_task_service_speeds[self.task_id] = self.service_speed
        
        from collections import namedtuple
        Solution = namedtuple('Solution', ['routes', 'task_tugboats', 'task_start_times', 'task_service_speeds', 'transit_speeds', 'num_tasks'])
        return Solution(new_routes, new_task_tugboats, new_task_start_times, new_task_service_speeds, new_transit_speeds, solution.num_tasks)