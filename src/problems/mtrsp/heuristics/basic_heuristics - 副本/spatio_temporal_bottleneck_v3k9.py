from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_v3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Heuristic with Resource Competition Indexing.
    
    Strategy:
    1. Identify 'Bottleneck Tasks': Tasks with high horsepower requirements relative to 
       available tugboats or narrow feasible time-slots.
    2. Virtual Slot Windowing: Evaluate assignments based on how much 'temporal space' 
       they consume in the planning horizon.
    3. Tugboat Synergy: Select tugboat groups that minimize the 'waste' of horsepower 
       (Total HP - Required HP) to preserve heavy-lifters for future bottleneck tasks.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # 1. Get unassigned tasks
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data
    
    # Extract Parameters
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Tugboat Current Status
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'time': state['current_time'],
            'loc': state['current_location'],
            'fuel_rem': tugboat_fuel_cap[k] - fuel_used,
            'hp': tugboat_hp[k]
        })

    # 3. Calculate Bottleneck Index for each unassigned task
    task_bottleneck_scores = []
    for t_id in unassigned:
        idx = t_id - 1
        req_hp = task_min_hp[idx]
        
        # Count tugboats that could potentially serve this task (HP and Fuel-wise)
        capable_tugs = 0
        for ts in tug_states:
            # Quick check: Can this tugboat ever provide enough HP or be part of a team?
            # We assume a task is a bottleneck if very few tugboats have the HP to contribute significantly.
            if ts['hp'] >= req_hp * 0.4: # Significant contributor
                capable_tugs += 1
        
        # Tightness of time window
        tw_width = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        
        # Competition Index: Inverse of capable tugs and narrowness of window
        # High score means the task is a bottleneck.
        competition_idx = (1.0 / (capable_tugs + 0.1)) * (1.0 / tw_width)
        task_bottleneck_scores.append((t_id, competition_idx))
    
    # Sort tasks: highest bottleneck score first
    task_bottleneck_scores.sort(key=lambda x: x[1], reverse=True)

    # 4. Evaluate Assignments for Top Bottleneck Tasks
    for t_id, _ in task_bottleneck_scores:
        idx = t_id - 1
        req_hp = task_min_hp[idx]
        max_t = task_max_tugs[idx]
        dur = task_service_time[idx]
        
        # Find all feasible tugboats for this specific task
        feasible_candidates = []
        for ts in tug_states:
            k = ts['id']
            # Arrival and Timing
            arr_time = problem_state['compute_arrival_time'](k, t_id)
            start_t = max(arr_time, task_tw_lower[idx])
            
            if start_t > task_tw_upper[idx]:
                continue
                
            # Finish and Return check
            finish_t = start_t + dur
            ret_key = f"{t_id}_{num_tasks + 1}"
            ret_time = time_matrix.get(ret_key, 0)
            if finish_t + ret_time > planning_horizon:
                continue
            
            # Fuel Check
            in_key = f"{ts['loc']}_{t_id}"
            in_time = time_matrix.get(in_key, 0)
            fuel_req = (problem_state['tugboat_beta'][k] * ts['hp'] * (in_time + ret_time) +
                        problem_state['tugboat_alpha'][k] * ts['hp'] * dur)
            
            if fuel_req > ts['fuel_rem']:
                continue
            
            feasible_candidates.append({
                'id': k,
                'hp': ts['hp'],
                'arrival': arr_time,
                'start_t': start_t,
                'fuel_cost': fuel_req
            })
            
        if not feasible_candidates:
            continue
            
        # 5. Grouping Strategy: Synergy Scoring
        # We want to satisfy HP req while:
        # A. Minimizing wasted HP (Total - Required)
        # B. Minimizing the start time (to stay early)
        # C. Minimizing the number of tugboats used (to keep others free)
        
        # Sort candidates by HP descending to find combinations
        feasible_candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        best_group = None
        best_synergy = -float('inf')
        
        # Try to find a valid subset (Greedy search for group)
        # We use a simple greedy approach: pick tugboats that minimize (HP_excess + Time_Slack)
        for i in range(len(feasible_candidates)):
            current_group = []
            current_hp = 0
            latest_arrival = 0
            
            for j in range(i, len(feasible_candidates)):
                cand = feasible_candidates[j]
                current_group.append(cand)
                current_hp += cand['hp']
                latest_arrival = max(latest_arrival, cand['arrival'])
                
                if current_hp >= req_hp:
                    if len(current_group) <= max_t:
                        # Calculate Synergy Score
                        start_time = max(latest_arrival, task_tw_lower[idx])
                        hp_waste = current_hp - req_hp
                        time_slack = start_time - task_tw_lower[idx]
                        
                        # Score: lower waste and lower slack is better
                        # Weighting: HP waste is penalized more to save heavy tugs
                        synergy = -(hp_waste * 0.5 + time_slack * 10.0 + len(current_group) * 5.0)
                        
                        if synergy > best_synergy:
                            best_synergy = synergy
                            best_group = (current_group, start_time)
                    break # Found a set starting with i
        
        if best_group:
            selected_tugs, final_start = best_group
            t_ids = [c['id'] for c in selected_tugs]
            
            # Final Safety Check: Synchronized start still valid for all?
            # (Already checked via latest_arrival, but just in case of precision)
            if final_start <= task_tw_upper[idx]:
                return AppendTaskOperator(
                    tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
                    task_id=t_id,
                    start_time=final_start
                ), algorithm_data

    return None, algorithm_data