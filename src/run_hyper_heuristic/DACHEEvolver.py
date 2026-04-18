"""
DACHE Stage Two: Time-Constrained Complementary Evolution
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Set
import os
import random
from src.run_hyper_heuristic.run_hyper_heuristic import run_hyper_heuristic
from src.run_hyper_heuristic.smoke_test import standalone_smoke_test
from src.run_hyper_heuristic.complementary_selection_simple import complementary_selection_milp


class DACHEEvolver:
    """
    DACHE Stage Two: Time-Constrained Complementary Evolution

    Implements Stage Two of Algorithm 1 from the paper:
    - Generate new heuristics through 5 evolution operators (O1-O5) plus O6 repair
    - Use Complementary Portfolio Selection to choose optimal combinations
    - Support multiple time budget settings

    Evolution operator implementation status:
    - O1 (Weighted Mutation)           ✅ Implemented
    - O2 (Reflective Redesign)         ✅ Implemented
    - O3 (Selective Crossover)         ✅ Implemented
    - O4 (Random Restart)              ✅ Implemented
    - O5 (Diversity Injection)         ✅ Implemented
    - O6 (Error-Driven Repair)         ✅ Implemented (repair fallback)
    """
    
    def __init__(
        self,
        problem: str,
        api_key: str,
        heuristic_dir: str,
        task_description_file: str,
        output_dir: str,
        model: str,
        portfolio_size: int = 5,
        max_evaluations: int = 100,
        time_limit: float = 600,
        llm_config_file: str = None,
        iterations_scale_factor: float = 1.0,
        result_dir: str = "result",
        milp_time_limit: float = 600.0
    ):
        """
        Initialize DACHE Evolver.
        
        Args:
            problem: Problem type (tsp, jssp, cvrp, psp)
            api_key: LLM API key
            heuristic_dir: Heuristic directory
            task_description_file: Task description file
            output_dir: Output directory
            model: LLM model name
            portfolio_size: Portfolio size n (default=10 in paper)
            max_evaluations: Maximum evaluations I_iter (default=100 in paper)
            time_limit: Time budget Tmax (seconds)
            llm_config_file: LLM configuration file
            iterations_scale_factor: Iteration scaling factor
            result_dir: Result directory
            milp_time_limit: MILP solver time limit (seconds, default=600)
        """
        self.problem = problem
        self.api_key = api_key
        self.heuristic_dir = heuristic_dir
        self.task_description_file = task_description_file
        self.output_dir = output_dir
        self.model = model
        self.N = portfolio_size
        self.I_iter = max_evaluations
        self.time_limit = time_limit
        self.llm_config_file = llm_config_file
        self.iterations_scale_factor = iterations_scale_factor
        self.result_dir = result_dir
        self.milp_time_limit = milp_time_limit
        
        self.evaluations = 0
        
        from src.run_hyper_heuristic.o1_weighted_mutation import WeightedMutationOperator
        from src.run_hyper_heuristic.o2_reflective_redesign import ReflectiveRedesignOperator
        from src.run_hyper_heuristic.o3_selective_crossover import SelectiveCrossoverOperator
        from src.run_hyper_heuristic.o4_random_restart import RandomRestartOperator
        from src.run_hyper_heuristic.o5_diversity_injection import DiversityInjectionOperator
        from src.run_hyper_heuristic.o6_error_driven_repair import ErrorDrivenRepairOperator
        
        self.weighted_mutation_operator = WeightedMutationOperator(
            problem=problem,
            heuristic_dir=heuristic_dir,
            task_description_file=task_description_file,
            output_dir=output_dir,
            api_key=api_key,
            model=model
        )

        self.reflective_redesign_operator = ReflectiveRedesignOperator(
            problem=problem,
            heuristic_dir=heuristic_dir,
            task_description_file=task_description_file,
            output_dir=output_dir,
            test_data_dir="output/test_data",
            api_key=api_key,
            model=model
        )

        self.selective_crossover_operator = SelectiveCrossoverOperator(
            problem=problem,
            heuristic_dir=heuristic_dir,
            task_description_file=task_description_file,
            output_dir=output_dir,
            api_key=api_key,
            model=model
        )

        self.random_restart_operator = RandomRestartOperator(
            problem=problem,
            heuristic_dir=heuristic_dir,
            task_description_file=task_description_file,
            output_dir=output_dir,
            api_key=api_key,
            model=model
        )

        self.diversity_injection_operator = DiversityInjectionOperator(
            problem=problem,
            heuristic_dir=heuristic_dir,
            task_description_file=task_description_file,
            output_dir=output_dir,
            api_key=api_key,
            model=model
        )

        self.error_driven_repair_operator = ErrorDrivenRepairOperator(
            problem=problem,
            heuristic_dir=heuristic_dir,
            task_description_file=task_description_file,
            output_dir=output_dir,
            api_key=api_key,
            model=model
        )
        
        print(f"\n{'='*80}")
        print(f"🚀 DACHE Evolver Initialization Complete")
        print(f"{'='*80}")
        print(f"Problem type: {problem}")
        print(f"Portfolio size: {portfolio_size}")
        print(f"Max evaluations: {max_evaluations}")
        print(f"Time budget: {time_limit}s")
        print(f"Complementary selection: Gurobi MILP")
        print(f"MILP time limit: {milp_time_limit}s")
        print(f"{'='*80}\n")
    
    def initialize_portfolio(self, results_dict: Dict) -> List[Dict]:
        """
        Initialize portfolio Π0 (Algorithm 1, line 7).

        Args:
            results_dict: Evaluation results of initial heuristics
                Format: {heuristic_name: [score_1, score_2, ...]}

        Returns:
            portfolio: Initial portfolio list
        """
        portfolio = []
        for heuristic_name, heuristic_scores in results_dict.items():
            heuristic_info = {
                'name': heuristic_name,
                'performance_vector': heuristic_scores,
                'avg_performance': np.mean(heuristic_scores)
            }
            portfolio.append(heuristic_info)
        return portfolio
    
    def generate_new_candidates(
        self,
        portfolio: List[Dict],
        results_dict: Dict,
        time_limit: float
    ) -> List[Dict]:
        """
        Generate New Candidates - Generate n new heuristics (Algorithm 1, lines 10-15).

        Operators applied:
        - O1: Weighted Mutation
        - O2: Reflective Redesign
        - O3: Selective Crossover
        - O4: Random Restart
        - O5: Diversity Injection

        Args:
            portfolio: Current portfolio
            results_dict: Performance evaluation results
            time_limit: Time limit

        Returns:
            new_candidates: List of newly generated candidates
        """
        new_candidates = []
        attempts = 0
        max_attempts = self.N * 5

        print(f"\n{'='*80}")
        print(f"🔄 Starting Generate New Candidates, target: {self.N} new candidates")
        print(f"{'='*80}")

        while len(new_candidates) < self.N and attempts < max_attempts:
            attempts += 1

            operator = random.choice(['O1', 'O2', 'O3', 'O4', 'O5'])
            try:
                if operator == 'O1':
                    print(f"\n  🔧 [{operator}] Attempt #{len(new_candidates)+1}/{self.N} (Total {attempts}/{max_attempts})")
                    file_path, code = self.weighted_mutation_operator.generate(portfolio)

                elif operator == 'O2':
                    print(f"\n  🔍 [{operator}] Attempt #{len(new_candidates)+1}/{self.N} (Total {attempts}/{max_attempts})")
                    file_path, code = self.reflective_redesign_operator.generate(portfolio)

                elif operator == 'O3':
                    print(f"\n  🔗 [{operator}] Attempt #{len(new_candidates)+1}/{self.N} (Total {attempts}/{max_attempts})")
                    results_dict = {
                        h['name']: h['performance_vector']
                        for h in portfolio
                    }
                    file_path, code = self.selective_crossover_operator.generate(results_dict)

                elif operator == 'O4':
                    print(f"\n  🔀 [{operator}] Attempt #{len(new_candidates)+1}/{self.N} (Total {attempts}/{max_attempts})")
                    file_path, code = self.random_restart_operator.generate(portfolio)

                elif operator == 'O5':
                    print(f"\n  🌈 [{operator}] Attempt #{len(new_candidates)+1}/{self.N} (Total {attempts}/{max_attempts})")
                    file_path, code = self.diversity_injection_operator.generate(portfolio)

                if file_path and standalone_smoke_test(file_path, problem=self.problem, api_key=self.api_key):
                    perf_vector, avg_perf = self.evaluate_heuristic(file_path, time_limit)
                    feasible = self._check_feasibility(perf_vector)

                    if feasible:
                        print(f"  ✅ [{operator}] Success: {os.path.basename(file_path)}")
                        new_candidates.append({
                            'name': file_path,
                            'performance_vector': perf_vector,
                            'avg_performance': avg_perf
                        })
                        self.evaluations += 1
                    else:
                        print(f"  ⚠️  [{operator}] Timeout, applying O6 operator")
                        file_path, code = self.error_driven_repair_operator.generate(file_path)

                        if file_path and standalone_smoke_test(file_path, problem=self.problem, api_key=self.api_key):
                            perf_vector, avg_perf = self.evaluate_heuristic(file_path, time_limit)
                            feasible = self._check_feasibility(perf_vector)

                            if feasible:
                                print(f"  ✅ [{operator}+O6] Success: {os.path.basename(file_path)}")
                                new_candidates.append({
                                    'name': file_path,
                                    'performance_vector': perf_vector,
                                    'avg_performance': avg_perf
                                })
                                self.evaluations += 1
                            else:
                                print(f"  ❌ [{operator}+O6] Still timeout, abandoned")
                        else:
                            print(f"  ❌ [{operator}+O6] Smoke test failed")
                else:
                    print(f"  ❌ [{operator}] Smoke test failed")

            except Exception as e:
                print(f"  ❌ [{operator}] Failed: {e}")

        print(f"\n{'='*80}")
        print(f"✓ Generate New Candidates completed: {len(new_candidates)}/{self.N} new candidates generated")
        print(f"{'='*80}\n")

        return new_candidates
    
    def _check_feasibility(self, performance_vector: List[float]) -> bool:
        """Check if heuristic is feasible (no timeout)."""
        penalty_value = 1e10 - 1
        for score in performance_vector:
            if score > penalty_value:
                return False
        return True
    
    def evaluate_heuristic(
        self,
        heuristic_path: str,
        time_limit: float
    ) -> Tuple[List[float], float]:
        """Evaluate performance of a single heuristic."""
        results = run_hyper_heuristic(
            problem=self.problem,
            heuristic=heuristic_path,
            test_data="test_data",
            llm_config_file=self.llm_config_file,
            heuristic_dir=self.heuristic_dir,
            iterations_scale_factor=self.iterations_scale_factor,
            result_dir=self.result_dir,
            time_limit=time_limit
        )
        
        performance_vector = results
        avg_performance = np.mean(performance_vector)
        
        return performance_vector, avg_performance
    
    def complementary_portfolio_selection(
        self,
        current_pop: List[Dict],
        new_pop: List[Dict]
    ) -> List[Dict]:
        """
        Complementary portfolio selection - Exact solution using Gurobi MILP.
        
        Paper Equation (9): MILP model
        min η s.t. select n heuristics, minimize worst-case performance
        """
        pool = current_pop + new_pop
        
        if len(pool) <= self.N:
            return pool
        
        selected = complementary_selection_milp(
            pool=pool,
            n=self.N,
            time_limit=self.milp_time_limit,
            verbose=True
        )
        
        return selected
    
    def compute_mean_rank(self, portfolio: List[Dict]) -> float:
        """
        Compute Complementary Performance Index (CPI).

        Paper Equation (2): CPI = (1/m) * sum_i min_{h in H} f_i(h)

        FIXED: Now handles inconsistent performance_vector lengths safely

        Args:
            portfolio: List of heuristics with performance_vector

        Returns:
            CPI value (lower is better)
        """
        if not portfolio:
            return float('inf')

        # ==================== FIX START ====================
        # Step 1: Find the maximum vector length (number of instances)
        vector_lengths = [len(h['performance_vector']) for h in portfolio]
        m = max(vector_lengths)

        # Step 2: Check for inconsistencies
        min_length = min(vector_lengths)
        if min_length != m:
            print(f"⚠️  compute_mean_rank: Inconsistent vector lengths detected (min={min_length}, max={m})")

        # Step 3: Compute CPI safely, handling missing values
        total = 0.0
        PENALTY_VALUE = 1e10  # Large penalty for missing evaluations

        for j in range(m):
            # Collect performance values for instance j, using penalty for missing values
            instance_performances = []
            for h in portfolio:
                if j < len(h['performance_vector']):
                    # Value exists
                    instance_performances.append(h['performance_vector'][j])
                else:
                    # Value missing - use penalty
                    instance_performances.append(PENALTY_VALUE)

            # Find the best (minimum) performance for this instance
            f_star = min(instance_performances)
            total += f_star
        # ==================== FIX END ====================

        return total / m
        
    def run(self, initial_results_dict: Dict, time_limit: float) -> List[Dict]:
        """
        Main evolution loop (Algorithm 1, lines 7-21).

        Args:
            initial_results_dict: Evaluation results of initial heuristics
            time_limit: Time limit

        Returns:
            portfolio: Final evolved heuristic portfolio
        """
        print("\n" + "=" * 80)
        print("🚀 DACHE Stage Two Evolution Started")
        print("=" * 80)
        print(f"Configuration: Portfolio size={self.N}, Max evaluations={self.I_iter}")

        portfolio = self.initialize_portfolio(initial_results_dict)
        print(f"\n✓ Portfolio initialized: {len(portfolio)} heuristics")
        initial_cpi = self.compute_mean_rank(portfolio)
        print(f"✓ Initial CPI: {initial_cpi:.4f}")

        iteration = 0
        while self.evaluations < self.I_iter:
            iteration += 1
            print(f"\n{'='*80}")
            print(f"📈 Generation {iteration} (Evaluated: {self.evaluations}/{self.I_iter})")
            print(f"{'='*80}")

            new_candidates = self.generate_new_candidates(portfolio, initial_results_dict, time_limit)

            if not new_candidates:
                print("\n⚠️  No new candidates generated, evolution terminated")
                break

            portfolio = self.complementary_portfolio_selection(portfolio, new_candidates)

            current_cpi = self.compute_mean_rank(portfolio)
            print(f"\n📊 Current CPI: {current_cpi:.4f}")
            print(f"📈 Improvement vs initial: {((initial_cpi - current_cpi) / initial_cpi * 100):.2f}%")

            if self.evaluations >= self.I_iter:
                print(f"\n✅ Reached max evaluations {self.I_iter}, evolution completed")
                break

        print("\n" + "=" * 80)
        print("🎉 DACHE Stage Two Evolution Completed!")
        print("=" * 80)

        return portfolio