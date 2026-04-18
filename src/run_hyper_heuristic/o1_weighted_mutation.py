"""
O1 Weighted Mutation Operator
DACHE paper, Section 4.3.2, Operator 1.

Selection: sample heuristic h from portfolio with probability proportional to
           1 / r̄_h  (better-ranked heuristics are more likely to be selected).

Mutation:  pass the code of h to the LLM and instruct it to identify ONE
           specific decision module (e.g. task-prioritisation scoring, tugboat
           assignment logic, or service-start-time computation) and apply a
           TARGETED modification to that module while STRICTLY PRESERVING all
           remaining code.

Purpose:   local exploration around high-quality heuristics.
"""

import os
import numpy as np
from typing import Dict, List, Tuple
from scipy.stats import rankdata
from openai import OpenAI


class WeightedMutationOperator:
    """
    O1 (Weighted Mutation) Operator

    Samples the mutation target proportional to 1/r̄_h so that better-
    performing heuristics are selected with higher probability.  The LLM then
    makes a targeted, module-level modification while leaving the rest of the
    code intact.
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

    def generate(self, portfolio: List[Dict]) -> Tuple[str, str]:
        """
        Execute O1 Weighted Mutation.

        Args:
            portfolio: Current portfolio.
                Format: [{'name': ..., 'performance_vector': [...], ...}, ...]

        Returns:
            (file_path, code): Generated heuristic file path and code.
        """
        print("\n" + "=" * 80)
        print("🔧 [O1 Weighted Mutation] Started")
        print("=" * 80)

        h, mean_rank = self._sample_by_inverse_rank(portfolio)
        h_name = h['name']
        print(f"✓ Selected parent heuristic: {h_name}  (mean rank r̄ = {mean_rank:.4f})")

        h_code = self._load_heuristic_code(h_name)
        prompt = self._create_prompt(h_name, h_code, mean_rank)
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
        print("✅ [O1 Weighted Mutation] Completed!")
        print("=" * 80 + "\n")
        return file_path, extracted_code

    # ------------------------------------------------------------------
    # Selection: proportional to 1 / r̄_h  (paper Section 4.3.2, O1)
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

    def _sample_by_inverse_rank(self, portfolio: List[Dict]) -> Tuple[Dict, float]:
        """
        Sample one heuristic with probability proportional to 1 / r̄_h.
        Better heuristics (lower mean rank) are selected with higher probability.
        """
        mean_ranks = self._compute_mean_ranks(portfolio)
        weights = 1.0 / mean_ranks
        probs = weights / weights.sum()
        idx = int(np.random.choice(len(portfolio), p=probs))
        return portfolio[idx], float(mean_ranks[idx])

    # ------------------------------------------------------------------
    # Prompt: targeted single-module mutation
    # ------------------------------------------------------------------

    def _create_prompt(self, h_name: str, h_code: str, mean_rank: float) -> str:
        return f"""# Problem Context

{self.task_description}

# Task: Targeted Module-Level Mutation (O1 Weighted Mutation)

You are an expert in combinatorial optimisation and algorithm engineering.

## Parent Heuristic: {h_name}
Mean rank across training instances: {mean_rank:.4f} (lower = better)

```python
{h_code}
```

## Your Task

This is a **targeted, local mutation**.  You must:

1. **Identify exactly ONE decision module** in the code above — for example:
   - The task-prioritisation scoring function
   - The tugboat assignment selection logic
   - The service-start-time computation
   - The tie-breaking rule

2. **Apply a focused improvement to that single module only.**
   Think carefully about why this module might limit performance and how to refine it.

3. **STRICTLY PRESERVE all other code** — do not restructure, rename, or alter
   any part of the code outside the chosen module.

The goal is local exploration: small, precise changes that improve the selected
module without disrupting the overall algorithm structure.

## Response Format

***python_code:
[Complete Python code — only the chosen module is changed, everything else is identical]
***

**CRITICAL:**
- All code inside the *** delimiters, nothing else.
- The code must be complete and runnable.
- Change exactly ONE module; leave the rest byte-for-byte identical.
- The function name must follow: `<strategy_name>_<random_4_chars>`

Please provide your mutated heuristic now:"""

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
            f.write(f"Operator: O1 Weighted Mutation\n\n")
            f.write(f"Prompt:\n{'-'*80}\n{prompt}\n\n")
            f.write(f"LLM Response:\n{'-'*80}\n{response}")
