"""
Rank-Based Complementary Portfolio Selection using Gurobi MILP
Implements Average Ranking Objective for Cross-Scale Robustness

Model:
    min (1/m) * Σ z_i
    s.t. Σ x_h = n
         Σ y_ih = 1, ∀i
         y_ih ≤ x_h, ∀i,h
         z_i = Σ r_ih * y_ih, ∀i  (r_ih = rank of h on instance i)
         x_h, y_ih ∈ {0,1}, z_i ≥ 1
"""
import gurobipy as gp
from gurobipy import GRB
import numpy as np
from typing import List, Dict, Literal
from scipy.stats import rankdata
import os


def extract_heuristic_name(heuristic_dict: Dict) -> str:
    """
    Extract a clean, display-friendly name from a heuristic dictionary.
    
    Handles both file paths and regular names:
    - File paths: Extract filename without extension
    - Regular names: Use as-is
    
    Args:
        heuristic_dict: Dictionary containing 'name' key
        
    Returns:
        Clean heuristic name for display
    """
    raw_name = heuristic_dict.get('name', 'unknown')
    
    # Check if it's a file path (contains / or \)
    if '/' in raw_name or '\\' in raw_name:
        # Extract filename from path
        basename = os.path.basename(raw_name)
        # Remove extension if present
        name_without_ext = os.path.splitext(basename)[0]
        return name_without_ext
    else:
        # Already a clean name
        return raw_name


def complementary_selection_milp(
    pool: List[Dict],
    n: int,
    time_limit: float = 600.0,
    verbose: bool = True,
    optimization_direction: Literal['minimize', 'maximize'] = 'minimize'
) -> List[Dict]:
    """
    Solve rank-based complementary portfolio selection using Gurobi MILP.
    
    Core Innovation:
        - Objective: Minimize average optimal rank across all instances
        - Scale-free: Ranks in [1, H] regardless of objective value magnitudes
        - Forces complementarity: Every instance contributes equally to the objective
    
    Mathematical Model:
        min  (1/m) * Σ_{i=1}^m z_i
        
        s.t. Σ_{h∈D} x_h = n                      (select exactly n heuristics)
             Σ_{h∈D} y_{ih} = 1,         ∀i       (assign each instance to one heuristic)
             y_{ih} ≤ x_h,               ∀i,h     (can only assign to selected heuristics)
             z_i = Σ_{h∈D} r_{ih} * y_{ih}, ∀i    (z_i = rank of assigned heuristic)
             x_h ∈ {0,1}, y_{ih} ∈ {0,1}, z_i ≥ 1
    
    Where:
        - r_{ih} = rank of heuristic h on instance i (1=best, H=worst)
        - z_i = optimal rank achieved by portfolio on instance i
    
    Args:
        pool: Candidate heuristic pool 
              [{'name': ..., 'performance_vector': [...], 'avg_performance': ...}, ...]
        n: Number of heuristics to select
        time_limit: Time limit (seconds)
        verbose: Whether to print detailed information
        optimization_direction: 'minimize' or 'maximize' - determines ranking direction
    
    Returns:
        selected: Selected n heuristics
    """
    if len(pool) <= n:
        return pool
    
    # ==================== Step 1: Normalize Performance Vectors ====================
    instance_counts = [len(h['performance_vector']) for h in pool]
    m = max(instance_counts)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"🏆 Rank-Based Complementary Selection (Average Ranking Objective)")
        print(f"{'='*80}")
        print(f"Candidates (H): {len(pool)}")
        print(f"Instances (m): {m}")
        print(f"Selecting (n): {n}")
        print(f"Optimization: {optimization_direction.upper()}")
    
    # Check for inconsistencies
    inconsistent_heuristics = []
    for idx, h in enumerate(pool):
        if len(h['performance_vector']) != m:
            inconsistent_heuristics.append((idx, extract_heuristic_name(h), len(h['performance_vector'])))
    
    if inconsistent_heuristics and verbose:
        print(f"\n⚠️  WARNING: {len(inconsistent_heuristics)} heuristics with inconsistent vector lengths:")
        for idx, name, length in inconsistent_heuristics[:3]:  # Show at most 3
            print(f"  [{idx}] {name}: length={length} (expected {m})")
        if len(inconsistent_heuristics) > 3:
            print(f"  ... and {len(inconsistent_heuristics) - 3} more")
    
    # Normalize all vectors to length m with penalty values
    if optimization_direction == 'minimize':
        PENALTY_VALUE = 1e10
    else:
        PENALTY_VALUE = -1e10
    
    normalized_pool = []
    for h in pool:
        current_length = len(h['performance_vector'])
        
        if current_length < m:
            padded_vector = h['performance_vector'] + [PENALTY_VALUE] * (m - current_length)
        elif current_length > m:
            padded_vector = h['performance_vector'][:m]
        else:
            padded_vector = h['performance_vector']
        
        normalized_h = h.copy()
        normalized_h['performance_vector'] = padded_vector
        normalized_pool.append(normalized_h)
    
    pool = normalized_pool
    H = len(pool)
    
    # ==================== Step 2: Build Performance Matrix ====================
    f = np.zeros((m, H))
    for h_idx, h in enumerate(pool):
        for i in range(m):
            f[i][h_idx] = h['performance_vector'][i]
    
    # ==================== Step 3: Convert to Rank Matrix ====================
    r = np.zeros((m, H), dtype=int)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"📊 Building Rank Matrix (1=best, {H}=worst)")
        print(f"{'='*80}")
    
    for i in range(m):
        instance_performances = f[i, :]
        
        if optimization_direction == 'minimize':
            ranks = rankdata(instance_performances, method='min')
        else:
            ranks = rankdata(-instance_performances, method='min')
        
        r[i, :] = ranks.astype(int)
        
        # Only show details for small datasets (m <= 5)
        if verbose and m <= 5 and i < m:
            print(f"\nInstance {i}:")
            if optimization_direction == 'minimize':
                sorted_indices = np.argsort(instance_performances)
            else:
                sorted_indices = np.argsort(-instance_performances)
            
            for rank_pos, h_idx in enumerate(sorted_indices[:min(5, H)], 1):
                h_name = extract_heuristic_name(pool[h_idx])
                print(f"  Rank {rank_pos}: {h_name[:35]:35s} "
                      f"(f={instance_performances[h_idx]:8.2f}, rank={r[i, h_idx]})")
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"📈 Rank Statistics (Top 10 Heuristics):")
        print(f"{'='*80}")
        
        # Calculate average ranks and show top 10
        avg_ranks = [(h_idx, extract_heuristic_name(pool[h_idx]), np.mean(r[:, h_idx])) 
                     for h_idx in range(H)]
        avg_ranks.sort(key=lambda x: x[2])  # Sort by average rank
        
        for h_idx, h_name, avg_rank in avg_ranks[:min(10, H)]:
            ranks_for_h = r[:, h_idx]
            min_rank = np.min(ranks_for_h)
            max_rank = np.max(ranks_for_h)
            print(f"  {h_name[:40]:40s}: avg={avg_rank:5.2f}, best={min_rank}, worst={max_rank}")
        
        if H > 10:
            print(f"  ... and {H - 10} more heuristics")
    
    # ==================== Step 4: Build MILP Model ====================
    if verbose:
        print(f"\n{'='*80}")
        print(f"🔧 Building Gurobi MILP Model")
        print(f"{'='*80}")
    
    model = gp.Model("RankBasedComplementarySelection")
    model.setParam('OutputFlag', 1 if verbose else 0)
    model.setParam('TimeLimit', time_limit)
    model.setParam('MIPGap', 1e-4)
    
    # Decision Variables
    x = model.addVars(H, vtype=GRB.BINARY, name="x")
    y = model.addVars(m, H, vtype=GRB.BINARY, name="y")
    z = model.addVars(m, vtype=GRB.CONTINUOUS, lb=1, name="z")
    
    # Objective: Minimize average optimal rank
    model.setObjective((1.0 / m) * gp.quicksum(z[i] for i in range(m)), GRB.MINIMIZE)
    
    # ==================== Step 5: Add Constraints ====================
    model.addConstr(
        gp.quicksum(x[h] for h in range(H)) == n, 
        name="select_n_heuristics"
    )
    
    for i in range(m):
        model.addConstr(
            gp.quicksum(y[i, h] for h in range(H)) == 1, 
            name=f"assign_instance_{i}"
        )
        
        for h in range(H):
            model.addConstr(
                y[i, h] <= x[h], 
                name=f"link_assignment_{i}_{h}"
            )
        
        model.addConstr(
            z[i] == gp.quicksum(r[i][h] * y[i, h] for h in range(H)), 
            name=f"define_optimal_rank_{i}"
        )
    
    # ==================== Step 6: Solve ====================
    if verbose:
        print(f"Variables: {H} binary x + {m*H} binary y + {m} continuous z")
        print(f"Constraints: {1 + m + m*H + m}")
        print("\n🚀 Starting optimization...\n")
    
    model.optimize()
    
    # ==================== Step 7: Extract and Report Solution ====================
    if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
        obj_value = model.objVal
        
        if verbose:
            print(f"\n{'='*80}")
            if model.status == GRB.OPTIMAL:
                print(f"✅ OPTIMAL SOLUTION FOUND")
            else:
                print(f"⚠️  TIME LIMIT REACHED")
            print(f"{'='*80}")
            print(f"Average Optimal Rank: {obj_value:.4f}")
            print(f"Optimization Time: {model.Runtime:.2f}s")
            if model.status == GRB.TIME_LIMIT:
                print(f"MIP Gap: {model.MIPGap*100:.2f}%")
        
        # Extract selected heuristics
        selected_indices = [h for h in range(H) if x[h].X > 0.5]
        selected = [pool[h] for h in selected_indices]
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"📋 Selected Portfolio ({len(selected)} heuristics):")
            print(f"{'='*80}")
            
            for i, h_idx in enumerate(selected_indices, 1):
                h = pool[h_idx]
                h_name = extract_heuristic_name(h)
                avg_rank = np.mean(r[:, h_idx])
                best_rank = np.min(r[:, h_idx])
                worst_rank = np.max(r[:, h_idx])
                
                print(f"{i}. {h_name[:45]:45s} | avg_rank={avg_rank:5.2f} [best={best_rank}, worst={worst_rank}]")
            
            # Show instance-level assignments (limited output)
            print(f"\n{'='*80}")
            print(f"🎯 Instance-Level Assignments:")
            print(f"{'='*80}")
            
            # Determine how many instances to show
            instances_to_show = min(m, 10) if m > 20 else m
            
            for i in range(instances_to_show):
                assigned_h = None
                for h in range(H):
                    if y[i, h].X > 0.5:
                        assigned_h = h
                        break
                
                if assigned_h is not None:
                    h_name = extract_heuristic_name(pool[assigned_h])
                    assigned_rank = r[i, assigned_h]
                    assigned_value = f[i, assigned_h]
                    print(f"  i={i:4d}: {h_name[:35]:35s} | rank={assigned_rank:2d}, value={assigned_value:10.2f}")
            
            if m > instances_to_show:
                print(f"  ... ({m - instances_to_show} more instances not shown)")
            
            # Summary statistics
            print(f"\n{'='*80}")
            print(f"📊 Performance Summary:")
            print(f"{'='*80}")
            
            achieved_ranks = [z[i].X for i in range(m)]
            print(f"  Average Optimal Rank: {np.mean(achieved_ranks):.4f}")
            print(f"  Best Instance Rank:   {np.min(achieved_ranks):.0f}")
            print(f"  Worst Instance Rank:  {np.max(achieved_ranks):.0f}")
            print(f"  Std Dev:              {np.std(achieved_ranks):.4f}")
            
            # Rank distribution (only show if reasonable)
            if H <= 20:
                rank_counts = {}
                for rank_val in achieved_ranks:
                    rank_int = int(round(rank_val))
                    rank_counts[rank_int] = rank_counts.get(rank_int, 0) + 1
                
                print(f"\n  Rank Distribution:")
                for rank in sorted(rank_counts.keys())[:5]:
                    count = rank_counts[rank]
                    percentage = 100 * count / m
                    print(f"    Rank {rank:2d}: {count:5d} instances ({percentage:5.1f}%)")
                
                if len(rank_counts) > 5:
                    print(f"    ... ({len(rank_counts) - 5} more ranks)")
            
            print(f"{'='*80}\n")
        
        return selected
    
    else:
        error_msg = f"MILP solving failed with status = {model.status}"
        print(f"\n❌ {error_msg}")
        
        status_names = {
            GRB.LOADED: "LOADED",
            GRB.OPTIMAL: "OPTIMAL",
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.INF_OR_UNBD: "INF_OR_UNBD",
            GRB.UNBOUNDED: "UNBOUNDED",
            GRB.CUTOFF: "CUTOFF",
            GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
            GRB.NODE_LIMIT: "NODE_LIMIT",
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
            GRB.INTERRUPTED: "INTERRUPTED",
            GRB.NUMERIC: "NUMERIC",
            GRB.SUBOPTIMAL: "SUBOPTIMAL",
        }
        status_name = status_names.get(model.status, "UNKNOWN")
        print(f"Status name: {status_name}")
        
        raise RuntimeError(error_msg)
