import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_dynamic_hp_matching_x7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26 characteristics.
    Focuses on precise Horsepower (HP) matching to minimize fuel waste while 
    using a 'look-ahead' slack evaluation for time windows.
    
    Strategy:
    1. Identify unsolved tasks and sort them by a weighted score of 
       (Earliest Start Time + Service Distance / 2).
    2. For each task, find the smallest subset of tugboats that satisfies 
       the HP requirement H^min_s and count Γ_s.
    3. Use 'Medium' speed as a baseline for transit to preserve fuel, 
       but 'Slow' speed for service if the time window allows, as service 
       fuel coefficients (alpha) are high.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values'] # [6.0, 10.0, 15.0]
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify Candidates
    unsolved = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # Sort tasks by a mix of urgency (TW) and location (Distance from start)
    # Instance 26 benefits from clearing early-window tasks with high HP demand first
    unsolved.sort(key=lambda t: (task_tw_l[t-1] * 0.7 + (task_dist[t-1] / speed_vals[1]) * 0.3))

    for task_id in unsolved:
        req_hp = task_min_hp[task_id - 1]
        max_k = task_max_tugs[task_id - 1]
        
        # Get available tugboats and their current status
        tug_options = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Estimate arrival time at task_id
            curr_time = 0
            if last_node != -1:
                # Approximate end time of last task in route
                # In a real scenario, we'd use current_sol.task_start_times
                last_task_start = current_sol.task_start_times[last_node]
                last_speed_idx = current_sol.task_service_speeds[last_node]
                service_time = task_dist[last_node-1] / speed_vals[last_speed_idx]
                curr_time = last_task_start + service_time
            
            # Calc transit distance
            node_key = f"{last_node}_{task_id}" if last_node != -1 else f"0_{task_id}"
            if node_key not in dist_matrix: continue
            
            d_transit = dist_matrix[node_key]
            # Try Medium speed (1) for transit
            t_transit = d_transit / speed_vals[1]
            arrival_time = curr_time + t_transit
            
            if arrival_time <= task_tw_u[task_id - 1]:
                # Tugboat k is a candidate
                tug_options.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'arrival': arrival_time,
                    'dist': d_transit
                })
        
        # Sort tugs by HP (ascending) to minimize waste, then by arrival
        tug_options.sort(key=lambda x: (x['hp'], x['arrival']))
        
        # Greedy HP matching
        selected_tugs = []
        current_hp_sum = 0.0
        for opt in tug_options:
            selected_tugs.append(opt['id'])
            current_hp_sum += opt['hp']
            if current_hp_sum >= req_hp:
                break
            if len(selected_tugs) >= max_k:
                break
        
        if current_hp_sum >= req_hp and len(selected_tugs) <= max_k:
            # Determine start time: max of all arrivals and task_tw_l
            actual_start = max(task_tw_l[task_id - 1], max(opt['arrival'] for opt in tug_options if opt['id'] in selected_tugs))
            
            # Check if start time is still valid
            if actual_start <= task_tw_u[task_id - 1]:
                # Choose service speed: 0 (slow) if time permits, else 1 (medium)
                # This is a fuel-saving strategy for Instance 26
                service_speed = 0
                service_time = task_dist[task_id-1] / speed_vals[service_speed]
                if actual_start + service_time > problem_state['planning_horizon']:
                    service_speed = 1
                
                # Create Operator
                # For transit_speeds_to, use Level 1 (Medium)
                # For transit_speeds_from, use Level 1 (Medium)
                try:
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=float(actual_start),
                        service_speed=service_speed,
                        transit_speeds_to=[1] * len(selected_tugs),
                        transit_speeds_from=[1] * len(selected_tugs)
                    )
                    return op, algorithm_data
                except:
                    continue

    return None, algorithm_data

class BaseOperator:
    def run(self, solution):
        pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time, service_speed, transit_speeds_to, transit_speeds_from=None):
        self.tugboat_ids = sorted(tugboat_ids) if isinstance(tugboat_ids, list) else [tugboat_ids]
        self.task_id = task_id
        self.start_time = start_time
        self.service_speed = service_speed
        self.transit_speeds_to = transit_speeds_to if isinstance(transit_speeds_to, list) else [transit_speeds_to] * len(self.tugboat_ids)
        self.transit_speeds_from = transit_speeds_from if isinstance(transit_speeds_from, list) else [1] * len(self.tugboat_ids)

    def run(self, solution):
        # Implementation provided in problem description logic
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

        new_task_tugboats[self.task_id] = sorted(set(new_task_tugboats.get(self.task_id, [])).union(self.tugboat_ids))
        new_task_start_times[self.task_id] = self.start_time
        new_task_service_speeds[self.task_id] = self.service_speed
        
        from solution_file import Solution # Assuming Solution class is available
        return Solution(new_routes, new_task_tugboats, new_task_start_times, new_task_service_speeds, new_transit_speeds, solution.num_tasks)