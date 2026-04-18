from src.problems.mtrsp.components import *
import math

def temporal_bottleneck_synergy_r4w8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal Bottleneck & Minimum-Regret Synergy Heuristic.
    
    Strategy:
    1. Bottleneck Identification: Calculates 'Temporal Density' for each unassigned task,
       identifying tasks that require high horsepower relative to their remaining feasible window.
    2. Regret-Based Selection: For the most critical tasks, evaluates tugboat combinations
       not just on fuel, but on the 'Opportunity Cost' of using that tugboat (Time + Fuel consumption ratio).
    3. Tight-Fit HP Matching: Specifically targets combinations that exceed min_hp by the smallest 
       possible margin to preserve high-capacity tugboats for future high-HP tasks.
    """
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 1. Identify Bottleneck Tasks using Temporal Density
    task_bottleneck_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_size = task_tw_upper[idx] - task_tw_lower[idx]
        # Density = HP requirement / (Window * Duration)
        # Higher density means the task is harder to fit into the schedule
        density = task_min_hp[idx] / (max(window_size, 0.5) * task_service_time[idx])
        
        # Calculate how many tugboats can physically reach this task in time
        reachable_count = 0
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            travel_time = time_matrix.get(f"{state['current_location']}_{tid}", 999.0)
            if state['current_time'] + travel_time <= task_tw_upper[idx]:
                reachable_count += 1
        
        # Scarcity factor: tasks with fewer reaching tugboats are prioritized
        scarcity = 1.0 / (reachable_count + 0.1)
        task_bottleneck_scores.append((tid, density * scarcity))

    # Sort tasks by bottleneck score descending
    task_bottleneck_scores.sort(key=lambda x: x[1], reverse=True)

    # 2. Evaluate Tugboats for the most critical tasks
    for tid, _ in task_bottleneck_scores:
        idx = tid - 1
        req_hp = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        candidate_tugs = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Basic feasibility
            key_to_task = f"{curr_loc}_{tid}"
            if key_to_task not in time_matrix: continue
            
            t_to_task = time_matrix[key_to_task]
            arrival_time = curr_time + t_to_task
            start_time = max(arrival_time, task_tw_lower[idx])
            end_time = start_time + task_service_time[idx]
            
            key_to_depot = f"{tid}_{num_tasks + 1}"
            t_to_depot = time_matrix.get(key_to_depot, 0.0)
            
            if start_time > task_tw_upper[idx] or (end_time + t_to_depot) > planning_horizon:
                continue
                
            fuel_to_task = t_to_task * tug_beta[k] * tugboat_hp[k]
            fuel_service = task_service_time[idx] * tug_alpha[k] * tugboat_hp[k]
            fuel_to_depot = t_to_depot * tug_beta[k] * tugboat_hp[k]
            total_fuel = curr_fuel + fuel_to_task + fuel_service + fuel_to_depot
            
            if total_fuel > tug_fuel_cap[k]:
                continue
            
            # Opportunity Cost Metric: 
            # How much of the tugboat's remaining 'life' (fuel + time) this task consumes
            fuel_ratio = (fuel_to_task + fuel_service) / tug_fuel_cap[k]
            time_ratio = (end_time - curr_time) / (planning_horizon - curr_time + 0.1)
            opp_cost = fuel_ratio + time_ratio
            
            candidate_tugs.append({
                'id': k,
                'hp': tugboat_hp[k],
                'arrival': start_time,
                'opp_cost': opp_cost
            })

        if not candidate_tugs:
            continue

        # 3. Synergy Grouping - Multi-objective: Minimize (Total HP - Req HP) and Total Opp Cost
        candidate_tugs.sort(key=lambda x: x['opp_cost'])
        
        best_group = None
        best_group_score = float('inf')
        
        # Try finding a combination (greedy approach with refinement)
        # We look for a group that satisfies HP with minimum "Waste"
        for i in range(len(candidate_tugs)):
            current_group = []
            current_hp = 0
            
            for j in range(i, len(candidate_tugs)):
                tug = candidate_tugs[j]
                if len(current_group) < max_tugs_allowed:
                    current_group.append(tug)
                    current_hp += tug['hp']
                    
                    if current_hp >= req_hp:
                        # Calculate group score: excess HP is penalized, Opp Cost is penalized
                        excess_hp_ratio = (current_hp - req_hp) / req_hp
                        total_opp_cost = sum(t['opp_cost'] for t in current_group)
                        max_arrival = max(t['arrival'] for t in current_group)
                        
                        # Time penalty for arriving late in window
                        time_penalty = (max_arrival - task_tw_lower[idx]) / (task_tw_upper[idx] - task_tw_lower[idx] + 0.1)
                        
                        group_score = (excess_hp_ratio * 2.0) + (total_opp_cost * 1.5) + (time_penalty * 0.5)
                        
                        if group_score < best_group_score:
                            best_group_score = group_score
                            best_group = ([t['id'] for t in current_group], max_arrival)
                        break
            
        if best_group:
            g_ids, g_start = best_group
            return AppendTaskOperator(
                tugboat_ids=g_ids if len(g_ids) > 1 else g_ids[0],
                task_id=tid,
                start_time=g_start
            ), algorithm_data

    return None, algorithm_data