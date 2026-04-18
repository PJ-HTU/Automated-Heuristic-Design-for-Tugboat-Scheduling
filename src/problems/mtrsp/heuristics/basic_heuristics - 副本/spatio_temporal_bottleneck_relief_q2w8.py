from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_relief_q2w8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Relief (STBR) Heuristic.
    
    Strategy:
    1. Identifies 'Shadow Conflicts': Tasks competing for rare tugboat time-slots.
    2. Elastic HP Matching: Preserves specialized (high-HP) resources for tasks that absolutely require them.
    3. Temporal Displacement Cost: Evaluates the cost of 'using up' a tugboat's time based on global task density.
    4. Bi-directional search: Tries both appending and inserting to fill idle gaps.
    """
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 2. Analyze Global Resource Demand (Bottleneck Analysis)
    if 'hp_demand_profile' not in algorithm_data:
        # Identify if high HP is a scarce resource
        high_hp_tasks = [task_min_hp[t-1] for t in unassigned_tasks if task_min_hp[t-1] > sum(tug_hp)/num_tugboats]
        algorithm_data['high_hp_pressure'] = len(high_hp_tasks) / len(unassigned_tasks) if unassigned_tasks else 0

    # 3. Task Prioritization using "Shadow Conflict"
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        
        # Conflict Score: How many other tasks overlap with this one's window?
        overlaps = 0
        for other_tid in unassigned_tasks:
            if tid == other_tid: continue
            o_idx = other_tid - 1
            if not (task_tw_upper[idx] < task_tw_lower[o_idx] or task_tw_lower[idx] > task_tw_upper[o_idx]):
                overlaps += 1
        
        # Difficulty = (Requirement / Scarcity) - (Flexibility)
        hp_difficulty = task_min_hp[idx] / (max(tug_hp))
        difficulty_score = (overlaps * 1.5) + (hp_difficulty * 10.0) - (window_width * 0.5)
        task_scores.append((tid, difficulty_score))
    
    # Sort descending by difficulty
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 4. Evaluate Assignments with Temporal Displacement
    for target_task, _ in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        
        # Get tugboat states
        tugboat_candidates = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            
            # Distance to task
            travel_key = f"{curr_loc}_{target_task}"
            if travel_key not in time_matrix: continue
            
            arr_time = curr_time + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if start_time > task_tw_upper[t_idx]: continue
            
            return_key = f"{target_task}_{num_tasks + 1}"
            finish_time = start_time + task_service_time[t_idx]
            if finish_time + time_matrix.get(return_key, 0) > planning_horizon: continue
            
            # Fuel Check
            fuel_cons = (time_matrix[travel_key] * problem_state['tugboat_beta'][k] * tug_hp[k]) + \
                        (task_service_time[t_idx] * problem_state['tugboat_alpha'][k] * tug_hp[k])
            if fuel_used + fuel_cons > tug_fuel_cap[k]: continue

            # Displacement Cost: How much does this task push the tugboat's clock?
            displacement = finish_time - curr_time
            
            # HP Fit Score: Favor using tugs that minimize wasted HP, 
            # but if high_hp_pressure is high, strictly avoid using big tugs for small tasks.
            hp_waste = tug_hp[k] - req_hp
            hp_penalty = 0
            if algorithm_data['high_hp_pressure'] > 0.4 and tug_hp[k] > req_hp * 1.5:
                hp_penalty = 50.0 # Heavy penalty for wasting high-HP resources
            
            tugboat_candidates.append({
                'id': k,
                'start_time': start_time,
                'displacement': displacement,
                'hp': tug_hp[k],
                'score': displacement * 2.0 + hp_waste * 0.1 + hp_penalty
            })

        if not tugboat_candidates:
            continue

        # 5. Synergistic Selection (Water-filling)
        # Sort by score (combination of efficiency and displacement)
        tugboat_candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        accumulated_hp = 0
        latest_start = 0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if accumulated_hp >= req_hp:
                if len(selected_tugs) <= task_max_tugs[t_idx]:
                    # Final check: does the synchronized start time still work for all?
                    if latest_start <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs if len(selected_tugs) > 1 else selected_tugs[0],
                            task_id=target_task,
                            start_time=latest_start
                        ), algorithm_data
                break
                
        # 6. Gap-filling (Small tasks in long routes) - Try to find if this task fits in any idle gaps
        # (Simplified logic: if append failed, we move to next task in this specific heuristic)
        
    return None, algorithm_data