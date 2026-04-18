from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def bottleneck_relief_coalition_x7v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Bottleneck-Relief Coalition (BRC) Heuristic.
    Focuses on identifying temporal bottlenecks and preserving high-HP resources
    for demanding tasks while maintaining base equilibrium.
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
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Global Statistics for Normalization
    avg_task_hp = sum(task_hp_req) / num_tasks if num_tasks > 0 else 1.0
    
    # Calculate Tugboat Current States
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_load[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': b_id})

    # 4. Temporal Bottleneck Analysis
    # Count how many uncompleted tasks overlap with each task's window
    bottleneck_scores = {}
    for t1 in uncompleted:
        overlaps = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check if time windows overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                overlaps += 1
        bottleneck_scores[t1] = overlaps

    # 5. Evaluate Candidate Assignments
    proposals = []
    for tid in uncompleted:
        t_idx = tid - 1
        hp_req = task_hp_req[t_idx]
        
        # Filter Feasible Tugboats
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base Departure Capacity
            if not routes[k] and base_load[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability
            tk_in = f"{tug['node']}_{tid}"
            if tk_in not in time_matrix: continue
            
            arrival = tug['time'] + time_matrix[tk_in]
            if arrival > task_tw_upper[t_idx]: continue
            
            # Return-to-base
            ret_node = num_tasks + abs(tug['base'])
            tk_out = f"{tid}_{ret_node}"
            if tk_out not in time_matrix: continue
            
            # Fuel check (with 5% safety margin for the return leg)
            total_fuel = (time_matrix[tk_in] * tug_betas[k] * tug['hp']) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                         (time_matrix[tk_out] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + total_fuel <= tug_fuel_cap[k]:
                feasible_tugs.append({
                    'id': k, 'arrival': arrival, 'hp': tug['hp'], 
                    'fuel': total_fuel, 'base': tug['base']
                })
        
        if not feasible_tugs: continue
        
        # Sort tugs: prioritize those that finish earliest and minimize HP waste
        # We penalize using high-HP tugs for low-HP tasks
        feasible_tugs.sort(key=lambda x: (x['arrival'], abs(x['hp'] - hp_req)))

        # Find Best Coalition
        best_coalition = None
        best_coalition_score = float('inf')
        
        max_v = min(len(feasible_tugs), task_max_vessels[t_idx])
        # Search constrained combinations to keep it efficient
        for r in range(1, max_v + 1):
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 10)], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_req: continue
                
                start_time = max(max(c['arrival'] for c in combo), task_tw_lower[t_idx])
                if start_time > task_tw_upper[t_idx]: continue
                
                # Verify return feasibility for all
                if any(start_time + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                # Scoring the coalition
                fuel_cost = sum(c['fuel'] for c in combo)
                hp_waste = total_hp - hp_req
                idle_penalty = sum(start_time - c['arrival'] for c in combo)
                
                # Base imbalance penalty: penalize using tugs from bases already heavily used
                base_penalty = sum(base_load[c['base']] / base_caps[abs(c['base'])-1] for c in combo)
                
                score = (fuel_cost * 0.1) + (hp_waste * 0.5) + (idle_penalty * 5.0) + (base_penalty * 20.0)
                
                if score < best_coalition_score:
                    best_coalition_score = score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': start_time}

        if best_coalition:
            # Task Priority: High bottleneck, low window slack, high HP requirement
            window_flex = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            bottleneck_factor = bottleneck_scores[tid] / (len(uncompleted) + 1)
            
            final_priority = (bottleneck_factor * 25.0) + (urgency * 15.0) + (hp_req / avg_task_hp * 5.0) - (best_coalition_score * 0.005)
            
            proposals.append({
                'op': AppendTaskOperator(best_coalition['tugs'], tid, best_coalition['start']),
                'priority': final_priority
            })

    # 6. Return best proposal
    if not proposals:
        return None, {}
    
    proposals.sort(key=lambda x: x['priority'], reverse=True)
    return proposals[0]['op'], {}