import math
import random
from typing import List, Dict, Union, Tuple, Optional

def bottleneck_aware_greedy_c8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Instance #26 characteristics.
    Focuses on:
    1. High HP Demand Bottlenecks: Identifying tasks that require multiple tugs or high-power tugs.
    2. Spatial-Temporal Tightness: Prioritizing tasks with narrow time windows and long transit distances.
    3. Power-Efficient Assignment: Matching tugboat HP to task demand to minimize fuel waste while 
       ensuring capacity for future high-demand tasks.
    """
    
    # Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    current_sol = problem_state['current_solution']
    
    # Identify solved and unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # Calculate current tugboat status (end time and end location)
    tugboat_end_times = [0.0] * num_tugs
    tugboat_locations = [-1] * num_tugs # -1 represents depot 0
    tugboat_fuel_left = [f for f in problem_state['tugboat_fuel_capacity']]
    
    # Pre-calculate current state from solution routes
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            # Estimate end time for the tugboat
            start_t = current_sol.task_start_times[last_task]
            speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][speed_idx]
            tugboat_end_times[k] = start_t + service_time
            tugboat_locations[k] = last_task
            # Fuel calculation (simplified for heuristic decision)
            # In a real run, we'd be more precise, but here we prioritize the next move.

    # Heuristic Logic: Find the "best" task to insert next
    best_op = None
    max_score = -float('inf')

    # Target tasks with higher HP demand first (Bottleneck strategy)
    unsolved_tasks.sort(key=lambda x: problem_state['task_min_horsepower'][x-1], reverse=True)

    for task_id in unsolved_tasks:
        hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        tw_low = problem_state['task_time_window_lower'][task_id-1]
        tw_high = problem_state['task_time_window_upper'][task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugs):
            loc = tugboat_locations[k]
            dist_key = f'0_{task_id}' if loc == -1 else f'{loc}_{task_id}'
            dist = problem_state['distance_matrix'].get(dist_key, 100.0)
            
            # Try medium speed (level 1) for transit
            transit_speed = 1
            transit_time = dist / problem_state['speed_values'][transit_speed]
            arrival_time = tugboat_end_times[k] + transit_time
            
            if arrival_time <= tw_high:
                # Calculate "slack" and "efficiency"
                wait_time = max(0, tw_low - arrival_time)
                hp_val = problem_state['tugboat_horsepower'][k]
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': hp_val,
                    'dist': dist
                })
        
        # Sort candidates by HP (descending) to satisfy high-demand tasks
        candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        # Check if we can satisfy HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= hp_req and len(selected_tugs) <= max_tugs:
                # Feasible combination found
                start_time = max(tw_low, latest_arrival)
                
                # Scoring: favor tasks that are hard to fit (high HP, tight TW)
                # and use efficient tugboat combinations
                hp_waste = current_hp - hp_req
                tw_tightness = 1.0 / (tw_high - tw_low + 0.1)
                score = (hp_req * 0.5) + (tw_tightness * 10.0) - (hp_waste * 0.01) - (latest_arrival * 0.1)
                
                if score > max_score:
                    max_score = score
                    # Create Append Operator
                    # Use medium speed (1) for service and transit to depot
                    best_op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=1,
                        transit_speeds_to=[1] * len(selected_tugs),
                        transit_speeds_from=[1] * len(selected_tugs)
                    )
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # If we found a good candidate task, stop and return to keep the heuristic focused
        if best_op:
            break

    return best_op, algorithm_data

class AppendTaskOperator:
    def __init__(self, tugboat_ids, task_id, start_time, service_speed, transit_speeds_to, transit_speeds_from):
        self.tugboat_ids = sorted(tugboat_ids)
        self.task_id = task_id
        self.start_time = start_time
        self.service_speed = service_speed
        self.transit_speeds_to = transit_speeds_to
        self.transit_speeds_from = transit_speeds_from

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
            
        new_task_tugboats[self.task_id] = self.tugboat_ids
        new_task_start_times[self.task_id] = self.start_time
        new_task_service_speeds[self.task_id] = self.service_speed
        
        # In a real environment, we'd import the Solution class, here we assume it's available
        from copy import deepcopy
        # Creating a mockup of the Solution return to match signature
        return type(solution)(
            routes=new_routes,
            task_tugboats=new_task_tugboats,
            task_start_times=new_task_start_times,
            task_service_speeds=new_task_service_speeds,
            transit_speeds=new_transit_speeds,
            num_tasks=solution.num_tasks
        )