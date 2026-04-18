"""
O2 Reflective Redesign Operator
DACHE paper, Section 4.3.2, Operator 2.

Selection: sample heuristic h from portfolio with probability proportional to
           r̄_h  (worse-ranked heuristics are more likely to be selected).

Redesign:  pass the code of h AND its mean rank r̄_h to the LLM, which is
           instructed to analyse the structural weaknesses of the current
           decision logic and produce a redesigned heuristic.  Unlike O1,
           this operator permits substantial logical restructuring.  The
           explicit rank information lets the LLM calibrate the degree of
           redesign: a bottom-ranked heuristic needs deeper reconstruction
           than one ranked in the middle.

Purpose:   improve weak portfolio members through reflective, rank-aware
           redesign.
"""

import os
import numpy as np
from typing import Dict, List, Tuple
from scipy.stats import rankdata
from openai import OpenAI


class ReflectiveRedesignOperator:
    """
    O2 (Reflective Redesign) Operator

    Samples the redesign target proportional to r̄_h so that worse-performing
    heuristics are selected with higher probability.  The LLM then analyses
    the structural weaknesses and produces a redesigned heuristic, with the
    degree of restructuring calibrated by the provided mean rank.
    """

    def __init__(
        self,
        problem: str,
        heuristic_dir: str,
        task_description_file: str,
        output_dir: str,
        test_data_dir: str,   # kept for interface compatibility
        api_key: str,
        model: str
    ):
        self.problem = problem
        self.heuristic_dir = heuristic_dir
        self.task_description_file = task_description_file
        self.output_dir = output_dir
        self.test_data_dir = test_data_dir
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

    def generate(self, portfolio: List[Dict]) -> Tuple[str, str]:
        """
        Execute O2 Reflective Redesign.

        Args:
            portfolio: Current portfolio.
                Format: [{'name': ..., 'performance_vector': [...], ...}, ...]

        Returns:
            (file_path, code): Generated heuristic file path and code.
        """
        print("\n" + "=" * 80)
        print("🔍 [O2 Reflective Redesign] Started")
        print("=" * 80)

        h, mean_rank, portfolio_size = self._sample_by_rank(portfolio)
        h_name = h['name']
        print(f"✓ Selected target heuristic: {h_name}")
        print(f"  Mean rank r̄ = {mean_rank:.4f}  (portfolio size = {portfolio_size})")

        h_code = self._load_heuristic_code(h_name)
        prompt = self._create_prompt(h_name, h_code, mean_rank, portfolio_size)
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
        print("✅ [O2 Reflective Redesign] Completed!")
        print("=" * 80 + "\n")
        return file_path, extracted_code

    # ------------------------------------------------------------------
    # Selection: proportional to r̄_h  (paper Section 4.3.2, O2)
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
            ranks = rankdata(f[i, :], method='min').astype(float)  # 1=best (min cost)
            mean_ranks += ranks
        mean_ranks /= m
        return mean_ranks

    def _sample_by_rank(self, portfolio: List[Dict]) -> Tuple[Dict, float, int]:
        """
        Sample one heuristic with probability proportional to r̄_h.
        Worse heuristics (higher mean rank) are selected with higher probability.
        """
        mean_ranks = self._compute_mean_ranks(portfolio)
        weights = mean_ranks  # higher rank = higher weight = more likely to be redesigned
        probs = weights / weights.sum()
        idx = int(np.random.choice(len(portfolio), p=probs))
        return portfolio[idx], float(mean_ranks[idx]), len(portfolio)

    # ------------------------------------------------------------------
    # Prompt: structural weakness analysis + rank-calibrated redesign
    # ------------------------------------------------------------------

    def _create_prompt(
        self,
        h_name: str,
        h_code: str,
        mean_rank: float,
        portfolio_size: int
    ) -> str:
        # Qualitative label to help LLM calibrate depth of redesign
        relative_pos = mean_rank / portfolio_size
        if relative_pos > 0.75:
            calibration = (
                f"This heuristic is ranked near the **bottom** of the portfolio "
                f"(mean rank {mean_rank:.2f} out of {portfolio_size}). "
                "This warrants **fundamental reconstruction** — the core decision logic should be rethought."
            )
        elif relative_pos > 0.5:
            calibration = (
                f"This heuristic is ranked in the **lower half** of the portfolio "
                f"(mean rank {mean_rank:.2f} out of {portfolio_size}). "
                "Significant structural changes are appropriate."
            )
        else:
            calibration = (
                f"This heuristic is ranked in the **middle** of the portfolio "
                f"(mean rank {mean_rank:.2f} out of {portfolio_size}). "
                "Moderate restructuring is appropriate; some components are worth keeping."
            )

        return f"""# Problem Context

{self.task_description}

# Task: Reflective Redesign (O2)

You are an expert in combinatorial optimisation and algorithm engineering.

## Target Heuristic: {h_name}
Mean rank across training instances: **{mean_rank:.4f}**  (1 = best, {portfolio_size} = worst)

{calibration}

```python
{h_code}
```

## Your Task

**Reflect** on the structural weaknesses of this heuristic and **redesign** it.

Step 1 — Analysis (think before you code):
- Why does this heuristic underperform?
- Which decision modules are structurally flawed?
- What alternative logic could address these weaknesses?

Step 2 — Redesign:
- Produce a redesigned heuristic that addresses the identified weaknesses.
- You may restructure, replace, or completely rewrite modules as needed.
- The degree of redesign should match the rank signal: a bottom-ranked heuristic
  may need near-complete rewriting; a mid-ranked one may need targeted surgery.
- The redesigned heuristic must be correct and feasible for all instances.

## Response Format

***python_code:
[Complete redesigned Python code]
***

**CRITICAL:**
- All code inside the *** delimiters, nothing else.
- The code must be complete and runnable.
- The function name must follow: `<strategy_name>_<random_4_chars>`
- Your analysis and reasoning are welcome OUTSIDE the *** delimiters.

Please provide your redesigned heuristic now:"""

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
            f.write(f"Operator: O2 Reflective Redesign\n\n")
            f.write(f"Prompt:\n{'-'*80}\n{prompt}\n\n")
            f.write(f"LLM Response:\n{'-'*80}\n{response}")
