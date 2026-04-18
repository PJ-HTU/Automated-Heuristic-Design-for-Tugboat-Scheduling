"""
O3 Selective Crossover Operator
DACHE paper, Section 4.3.2, Operator 3.

Selection: two distinct heuristics h_a and h_b are sampled from the current
           portfolio with probability proportional to 1 / r̄_h  (better-ranked
           heuristics are more likely to be chosen as recombination parents).

Crossover: both code implementations are passed to the LLM, which analyses the
           decision-making strengths of each parent and synthesises a new
           heuristic that integrates the advantages of both.

Purpose:   code-level recombination to yield a new member with broader
           competence than either parent alone.
"""

import os
import numpy as np
from typing import Dict, List, Tuple
from scipy.stats import rankdata
from openai import OpenAI


class SelectiveCrossoverOperator:
    """
    O3 (Selective Crossover) Operator

    Samples two distinct parents proportional to 1/r̄_h and asks the LLM to
    synthesise a new heuristic that integrates the strengths of both.
    """

    def __init__(
        self,
        problem: str,
        heuristic_dir: str,
        task_description_file: str,
        output_dir: str,
        api_key: str,
        model: str
    ):
        self.problem = problem
        self.heuristic_dir = heuristic_dir
        self.task_description_file = task_description_file
        self.output_dir = output_dir
        self.api_key = api_key
        self.model = model
        self.task_description = self._load_task_description()

    def _load_task_description(self) -> str:
        if self.task_description_file and os.path.exists(self.task_description_file):
            with open(self.task_description_file, 'r', encoding='utf-8') as f:
                return f.read()
        return ""

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(self, results_dict: Dict) -> Tuple[str, str]:
        """
        Execute O3 Selective Crossover.

        Args:
            results_dict: {heuristic_name: [score_1, score_2, ...]}
                          (passed from DACHEEvolver for backward compatibility)

        Returns:
            (file_path, code): Generated heuristic file path and code.
        """
        print("\n" + "=" * 80)
        print("🔗 [O3 Selective Crossover] Started")
        print("=" * 80)

        # Build portfolio list from results_dict
        portfolio = [
            {'name': name, 'performance_vector': scores}
            for name, scores in results_dict.items()
        ]

        h_a, h_b, rank_a, rank_b = self._sample_two_by_inverse_rank(portfolio)
        print(f"✓ Parent A: {h_a['name']}  (mean rank r̄ = {rank_a:.4f})")
        print(f"✓ Parent B: {h_b['name']}  (mean rank r̄ = {rank_b:.4f})")

        code_a = self._load_heuristic_code(h_a['name'])
        code_b = self._load_heuristic_code(h_b['name'])

        prompt = self._create_prompt(h_a['name'], code_a, rank_a,
                                     h_b['name'], code_b, rank_b)
        llm_response = self._call_llm(prompt)
        extracted_code = self._extract_code_from_response(llm_response)

        if not extracted_code:
            print("✗ Failed to extract code from response")
            return None, None

        try:
            file_path = self._save_generated_heuristic(extracted_code)
            self._save_log(file_path, prompt, llm_response)
            print(f"✓ Code saved to: {file_path}")
        except Exception as e:
            print(f"✗ Save failed: {e}")
            return None, extracted_code

        print("=" * 80)
        print("✅ [O3 Selective Crossover] Completed!")
        print("=" * 80 + "\n")
        return file_path, extracted_code

    # ------------------------------------------------------------------
    # Selection: two distinct parents proportional to 1 / r̄_h
    # ------------------------------------------------------------------

    def _compute_mean_ranks(self, portfolio: List[Dict]) -> np.ndarray:
        """
        Compute mean rank r̄_h for every heuristic in the portfolio.

        Returns:
            mean_ranks: array of shape (H,), rank 1 = best.
        """
        H = len(portfolio)
        m = max(len(h['performance_vector']) for h in portfolio)

        f = np.full((m, H), fill_value=1e10)
        for h_idx, h in enumerate(portfolio):
            pv = h['performance_vector']
            for i in range(len(pv)):
                f[i, h_idx] = pv[i]

        mean_ranks = np.zeros(H)
        for i in range(m):
            ranks = rankdata(f[i, :], method='min').astype(float)  # 1=best
            mean_ranks += ranks
        mean_ranks /= m
        return mean_ranks

    def _sample_two_by_inverse_rank(
        self, portfolio: List[Dict]
    ) -> Tuple[Dict, Dict, float, float]:
        """
        Sample two DISTINCT heuristics with probability proportional to 1/r̄_h.
        Better heuristics (lower mean rank) are more likely to be chosen.
        Falls back to random selection when portfolio has fewer than 2 members.
        """
        if len(portfolio) < 2:
            raise ValueError(
                f"O3 Selective Crossover requires at least 2 heuristics in the portfolio, "
                f"got {len(portfolio)}."
            )

        mean_ranks = self._compute_mean_ranks(portfolio)
        weights = 1.0 / mean_ranks
        probs = weights / weights.sum()

        # First parent
        idx_a = int(np.random.choice(len(portfolio), p=probs))

        # Second parent: zero out idx_a and renormalise
        probs_b = probs.copy()
        probs_b[idx_a] = 0.0
        total = probs_b.sum()
        if total == 0.0:
            # Uniform fallback over remaining candidates
            probs_b = np.ones(len(portfolio)) / len(portfolio)
            probs_b[idx_a] = 0.0
            probs_b /= probs_b.sum()
        else:
            probs_b /= total
        idx_b = int(np.random.choice(len(portfolio), p=probs_b))

        return (portfolio[idx_a], portfolio[idx_b],
                float(mean_ranks[idx_a]), float(mean_ranks[idx_b]))

    # ------------------------------------------------------------------
    # Prompt: synthesise a new heuristic from two parents
    # ------------------------------------------------------------------

    def _create_prompt(
        self,
        h_a_name: str, code_a: str, rank_a: float,
        h_b_name: str, code_b: str, rank_b: float
    ) -> str:
        return f"""# Problem Context

{self.task_description}

# Task: Selective Crossover (O3)

You are an expert in combinatorial optimisation and algorithm engineering.

## Parent A: {h_a_name}
Mean rank across training instances: {rank_a:.4f}  (1 = best)

```python
{code_a}
```

## Parent B: {h_b_name}
Mean rank across training instances: {rank_b:.4f}  (1 = best)

```python
{code_b}
```

## Your Task

These two heuristics are both well-performing portfolio members.  Different
portfolio members often excel along different decision dimensions.

1. **Analyse the decision-making strengths of each parent.**
   - What does Parent A do particularly well?
   - What does Parent B do particularly well?
   - Along which decision dimensions do they differ?

2. **Synthesise a new heuristic** that:
   - Integrates the advantages of BOTH parents
   - Is DISTINCT from either parent alone
   - Achieves broader competence across heterogeneous instances than either parent

## Response Format

***python_code:
[Complete synthesised Python code]
***

**CRITICAL:**
- All code inside the *** delimiters, nothing else.
- The code must be complete and runnable.
- The function name must follow: `<strategy_name>_<random_4_chars>`
- Your analysis and reasoning are welcome OUTSIDE the *** delimiters.

Please provide your synthesised heuristic now:"""

    # ------------------------------------------------------------------
    # LLM / IO helpers
    # ------------------------------------------------------------------

    def _load_heuristic_code(self, heuristic_name: str) -> str:
        from src.run_hyper_heuristic.helper_function import load_heuristic_code
        return load_heuristic_code(self.problem, heuristic_name, self.heuristic_dir)

    def _call_llm(self, prompt: str) -> str:
        client = OpenAI(api_key=self.api_key, base_url="https://openrouter.ai/api/v1")
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system",
                     "content": "You are an expert algorithm engineer for combinatorial optimisation."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"✗ API call failed: {e}")
            raise

    def _extract_code_from_response(self, response: str) -> str:
        from src.run_hyper_heuristic.helper_function import extract_code_from_response
        return extract_code_from_response(response)

    def _save_generated_heuristic(self, code: str) -> str:
        from src.run_hyper_heuristic.helper_function import save_generated_heuristic
        return save_generated_heuristic(code, output_dir=self.output_dir)

    def _save_log(self, file_path: str, prompt: str, response: str) -> None:
        log_path = file_path.replace('.py', '_full_response.txt')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"Operator: O3 Selective Crossover\n\n")
            f.write(f"Prompt:\n{'-'*80}\n{prompt}\n\n")
            f.write(f"LLM Response:\n{'-'*80}\n{response}")
