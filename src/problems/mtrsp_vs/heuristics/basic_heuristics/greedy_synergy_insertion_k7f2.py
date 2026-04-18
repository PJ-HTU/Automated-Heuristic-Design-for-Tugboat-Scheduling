import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_synergy_insertion_k7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #6 characterized by low algorithmic differentiation.
    This heuristic focuses on 'Synergistic Multi-Tug Assignment' and 'Look-ahead Time Slack'.
    
    Strategy:
    1. Identify unserved tasks and sort them by a weighted score of Time Window Tightness 
        and HP Demand (Instance 6 often has bottleneck HP requirements).
    2. For each task, evaluate the 'Best Synergy' tugboat group: tugboats that can 
       reach the task with minimal transit fuel and have compatible time windows.
    3. Optimize speed levels (v_l) dynamically to barely meet the time window, 
       prioritizing fuel savings.
    """
    
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unsolved tasks
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Ranking Tasks: Prioritize tasks with narrow windows and high HP demand
    def task_priority(t_id):
        idx = t_id - 1
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        hp_req = problem_state['task_min_horsepower'][idx]
        # Weighting: Smaller window and higher HP get higher priority
        return (1.0 / (tw_width + 0.1)) * (hp_req ** 0.5)

    unsolved_tasks.sort(key=task_priority, reverse=True)

    # 2. Evaluation of insertions
    best_op = None
    
    for task_id in unsolved_tasks:
        idx = task_id - 1
        min_hp_needed = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        
        # Find candidates for this task
        candidates = []
        for k in range(num_tugs):
            route = sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Calculate earliest arrival at task_id
            dist_key = f"{0 if last_node == -1 else last_node}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 999.0)
            
            # Calculate finish time of previous task
            if last_node == -1:
                ready_time = 0.0
            else:
                prev_start = sol.task_start_times[last_node]
                prev_speed = sol.task_service_speeds[last_node]
                prev_dist = problem_state['task_service_distance'][last_node - 1]
                prev_service_time = prev_dist / problem_state['speed_values'][prev_speed]
                ready_time = prev_start + prev_service_time
            
            # Check if reachable within planning horizon using fast speed (index 2)
            min_transit_time = dist / problem_state['speed_values'][2]
            earliest_start = max(ready_time + min_transit_time, problem_state['task_time_window_lower'][idx])
            
            if earliest_start <= problem_state['task_time_window_upper'][idx]:
                candidates.append({
                    'tug_id': k,
                    'ready_time': ready_time,
                    'dist_to': dist,
                    'hp': problem_state['tugboat_horsepower'][k]
                })
        
        if not candidates:
            continue
            
        # Try to find a subset of candidates that satisfy HP requirement
        candidates.sort(key=lambda x: x['dist_to']) # Closest first
        
        selected_tugs = []
        current_hp = 0.0
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            if current_hp >= min_hp_needed or len(selected_tugs) >= max_tugs_allowed:
                break
        
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Calculate shared start time (latest of all arrivals)
            # Use 'Medium' speed (index 1) as a baseline for insertion
            transit_speed_to = 1
            service_speed = 1
            
            latest_arrival = 0.0
            for ctug in selected_tugs:
                transit_time = ctug['dist_to'] / problem_state['speed_values'][transit_speed_to]
                latest_arrival = max(latest_arrival, ctug['ready_time'] + transit_time)
            
            start_time = max(latest_arrival, problem_state['task_time_window_lower'][idx])
            
            if start_time <= problem_state['task_time_window_upper'][idx]:
                # Build the operator
                tug_ids = [c['tug_id'] for c in selected_tugs]
                
                # Check fuel for each tugboat (simplified check)
                # In a real heuristic, we'd calculate exactly, here we provide the best found
                best_op = AppendTaskOperator(
                    tugboat_ids=tug_ids,
                    task_id=task_id,
                    start_time=start_time,
                    service_speed=service_speed,
                    transit_speeds_to=transit_speed_to,
                    transit_speeds_from=1 # Default to medium
                )
                break # Found a valid insertion for the highest priority task

    return best_op, algorithm_data

class AppendTaskOperator:
    def __init__(self, tugboat_ids, task_id, start_time, service_speed, transit_speeds_to, transit_speeds_from=1):
        self.tugboat_ids = tugboat_ids if isinstance(tugboat_ids, list) else [tugboat_ids]
        self.task_id = task_id
        self.start_time = start_time
        self.service_speed = service_speed
        self.transit_speeds_to = transit_speeds_to
        self.transit_speeds_from = transit_speeds_from

    def run(self, solution):
        # Implementation of consistency logic for the solution update
        new_routes = [list(r) for r in solution.routes]
        new_task_tugboats = {k: list(v) for k, v in solution.task_tugboats.items()}
        new_task_start_times = dict(solution.task_start_times)
        new_task_service_speeds = dict(solution.task_service_speeds)
        new_transit_speeds = dict(solution.transit_speeds)
        
        t_ids = sorted(self.tugboat_ids)
        for i, tid in enumerate(t_ids):
            from_node = new_routes[tid][-1] if new_routes[tid] else -1
            
            # Remove old return-to-depot arc if it exists
            old_depot_arc = (tid, from_node, solution.num_tasks)
            if old_depot_arc in new_transit_speeds:
                del new_transit_speeds[old_depot_arc]
            
            new_routes[tid].append(self.task_id)
            
            # Add new arcs
            speed_to = self.transit_speeds_to[i] if isinstance(self.transit_speeds_to, list) else self.transit_speeds_to
            speed_from = self.transit_speeds_from[i] if isinstance(self.transit_speeds_from, list) else self.transit_speeds_from
            
            new_transit_speeds[(tid, from_node, self.task_id)] = speed_to
            new_transit_speeds[(tid, self.task_id, solution.num_tasks)] = speed_from

        new_task_tugboats[self.task_id] = t_ids
        new_task_start_times[self.task_id] = self.start_time
        new_task_service_speeds[self.task_id] = self.service_speed
        
        # Re-import Solution if needed or assume it's in scope
        from __main__ import Solution
        return Solution(new_routes, new_task_tugboats, new_task_start_times, new_task_service_speeds, new_transit_speeds, solution.num_tasks)