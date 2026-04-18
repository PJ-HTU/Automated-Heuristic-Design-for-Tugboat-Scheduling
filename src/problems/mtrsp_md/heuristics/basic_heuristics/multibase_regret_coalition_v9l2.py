from src.problems.mtrsp_md.components import *
import math

def multibase_regret_coalition_v9l2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Base Regret-based Coalition Heuristic (MRCH).
    
    Strategy:
    1. Calculates 'Regret' scores for tasks (difference between best and second-best coalition costs).
    2. Incorporates 'Base Load Balancing' to preserve resources at high-demand bases.
    3. Uses a 'Global Efficiency' metric that considers the return-to-base fuel impact.
    """
    
    # 1. Extract environment parameters
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_k = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    EPS = 1e-5

    # 2. Monitor Base Usage and Tugboat States
    base_usage = {-(b+1): 0 for b in range(num_bases)}
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        total_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                total_fuel += t_travel * tug_beta[k] * tug_hp[k]
                start_t = sol.task_start_times[tid]
                duration = task_durations[tid-1]
                total_fuel += duration * tug_alpha[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'node': curr_node,
            'time': curr_time,
            'fuel': total_fuel,
            'is_active': len(sol.routes[k]) > 0
        })

    # 3. Find Candidate Coalitions for all uncompleted tasks
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    
    if not uncompleted:
        return None, {}

    task_options = [] # Stores potential (task, operator, cost_score)

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            home_base = tug_base_map[k]
            
            # Check base capacity for new tugboats
            if not state['is_active'] and base_usage[home_base] >= base_caps[abs(home_base)-1]:
                continue
                
            # Basic reachability and time window
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # Return path check
            dest_node = num_tasks + abs(home_base)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            # Duration and fuel check
            start_t = max(arr_time, task_tw_lower[t_idx])
            finish_t = start_t + task_durations[t_idx]
            if finish_t + time_matrix[return_key] > horizon + EPS: continue
            
            fuel_req = (time_matrix[travel_key] * tug_beta[k] * tug_hp[k] + 
                        task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                        time_matrix[return_key] * tug_beta[k] * tug_hp[k])
            
            if state['fuel'] + fuel_req > tug_fuel_cap[k] + EPS: continue
            
            # Marginal cost score: combination of travel time and fuel efficiency
            marginal_cost = (time_matrix[travel_key] * 50.0) + (fuel_req / 10.0)
            feasible_tugs.append({'id': k, 'start': start_t, 'hp': tug_hp[k], 'cost': marginal_cost})
            
        if not feasible_tugs: continue
        
        # Sort by cost to find the best coalition greedily
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        # Try to build at least two distinct coalitions to calculate regret
        coalitions = []
        temp_tugs = list(feasible_tugs)
        
        while len(coalitions) < 2 and len(temp_tugs) > 0:
            current_group = []
            group_hp = 0.0
            max_start = 0.0
            total_c = 0.0
            
            used_indices = []
            for i, tug in enumerate(temp_tugs):
                current_group.append(tug['id'])
                group_hp += tug['hp']
                max_start = max(max_start, tug['start'])
                total_c += tug['cost']
                used_indices.append(i)
                
                if group_hp >= task_min_hp[t_idx] - EPS:
                    if len(current_group) <= task_max_k[t_idx]:
                        coalitions.append({'ids': current_group, 'start': max_start, 'cost': total_c})
                    break
            
            if not used_indices: break
            # Remove the first tug of the best group to find a "second best" alternative
            temp_tugs.pop(0)

        if coalitions:
            best = coalitions[0]
            # Regret is the cost difference to the next best option (or a penalty if no other option)
            regret = (coalitions[1]['cost'] - best['cost']) if len(coalitions) > 1 else 500.0
            
            # Base Load Balancing: penalize tasks that use tugs from bases near capacity
            base_penalty = 0.0
            for kid in best['ids']:
                hb = tug_base_map[kid]
                usage_ratio = base_usage[hb] / base_caps[abs(hb)-1]
                base_penalty += usage_ratio * 100.0
            
            # Final priority: High regret (must do now), Low base penalty, Low cost
            priority = regret - (best['cost'] * 0.1) - base_penalty
            
            task_options.append({
                'op': AppendTaskOperator(best['ids'], tid, best['start']),
                'priority': priority
            })

    if not task_options:
        return None, {}

    # 4. Execute the highest priority task
    task_options.sort(key=lambda x: x['priority'], reverse=True)
    return task_options[0]['op'], {}