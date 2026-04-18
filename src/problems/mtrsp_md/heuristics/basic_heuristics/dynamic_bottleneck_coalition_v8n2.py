from src.problems.mtrsp_md.components import *
import math

def dynamic_bottleneck_coalition_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Bottleneck Coalition Heuristic (DBCH).
    
    Strategy:
    1. Opportunity Cost: Estimates how many other uncompleted tasks a tugboat could 
       potentially serve, penalizing the use of 'versatile' tugboats for easy tasks.
    2. Competition Index: Identifies tasks with high temporal overlap but low 
       available horsepower in their specific time window.
    3. Spatial-Temporal Clustering: Groups tugboats based on their arrival synchronicity.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    sol = problem_state['current_solution']
    
    EPS = 1e-5

    # 2. Track Tugboat States and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in set(tug_bases)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if sol.routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in sol.routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = sol.task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id})

    # 3. Analyze Demand Density (Competition)
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not uncompleted:
        return None, {}

    # Calculate "Task Scarcity": How many tugs can reach each task?
    task_reachability = {}
    tug_potential_tasks = [0] * num_tugboats
    
    task_feasibility_map = {} # tid -> list of feasible tugboat info
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        for k in range(num_tugboats):
            state = tug_states[k]
            # Base capacity check for idle tugboats
            if not sol.routes[k] and base_usage[state['b_id']] >= base_caps[abs(state['b_id'])-1]:
                continue
            
            # Basic reachability
            tk = f"{state['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[tk]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + EPS: continue
            
            # Return path and Fuel
            dest_node = num_tasks + abs(state['b_id'])
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            
            f_needed = (time_matrix[tk] * tug_betas[k] * tug_hp[k] + 
                        task_durations[t_idx] * tug_alphas[k] * tug_hp[k] + 
                        time_matrix[rk] * tug_betas[k] * tug_hp[k])
            
            if state['fuel'] + f_needed <= tug_fuel_cap[k] + EPS:
                if start_time + task_durations[t_idx] + time_matrix[rk] <= horizon + EPS:
                    feasible_tugs.append({'id': k, 'arr': arr_time, 'start': start_time, 'fuel_inc': f_needed})
                    tug_potential_tasks[k] += 1
        
        task_feasibility_map[tid] = feasible_tugs
        task_reachability[tid] = len(feasible_tugs)

    # 4. Score and Select Operator
    best_op = None
    highest_priority = -1.0

    for tid in uncompleted:
        t_idx = tid - 1
        feasible = task_feasibility_map[tid]
        if not feasible: continue

        # Sort tugboats by "Opportunity Cost" (how many other tasks they could do) 
        # and then by arrival time
        feasible.sort(key=lambda x: (tug_potential_tasks[x['id']], x['arr']))
        
        # Build coalition
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for f_tug in feasible:
            selected_tugs.append(f_tug['id'])
            current_hp += tug_hp[f_tug['id']]
            max_arr = max(max_arr, f_tug['arr'])
            
            if current_hp >= task_hp_req[t_idx] - EPS:
                break
        
        # Check validity of the built group
        if current_hp < task_hp_req[t_idx] - EPS or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        actual_start = max(max_arr, task_tw_lower[t_idx])
        if actual_start > task_tw_upper[t_idx] + EPS:
            continue

        # Final check: can all return to base?
        valid_group = True
        total_fuel_inc = 0.0
        for k_id in selected_tugs:
            dest_node = num_tasks + abs(tug_bases[k_id])
            if actual_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon + EPS:
                valid_group = False
                break
        
        if valid_group:
            # Scoring:
            # 1. Scarcity: Tasks reachable by fewer tugboats get priority
            scarcity_score = 1.0 / (task_reachability[tid] + 1)
            
            # 2. Urgency: Time window tightness
            tw_tightness = 1.0 - ((task_tw_upper[t_idx] - task_tw_lower[t_idx]) / horizon)
            
            # 3. Opportunity Cost: Sum of how 'useful' the selected tugs are elsewhere
            opp_cost = sum(tug_potential_tasks[k] for k in selected_tugs) / (len(selected_tugs) * num_tasks)
            
            # 4. Productivity: HP per tug ratio (efficiency)
            hp_efficiency = (task_hp_req[t_idx] / current_hp) if current_hp > 0 else 0
            
            # Combined Score (High scarcity and high urgency, low opportunity cost)
            score = (scarcity_score * 10.0) + (tw_tightness * 5.0) + (hp_efficiency * 2.0) - (opp_cost * 3.0)
            
            if score > highest_priority:
                highest_priority = score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=tid,
                    start_time=actual_start
                )

    return best_op, {}