"""
O4 Random Restart Operator

Corresponds to O4 in the DACHE paper.

Core idea:
- Ignore the current portfolio entirely
- Generate a brand-new heuristic from scratch using only the task description
- High LLM temperature to maximise creative diversity
- Escapes local optima in the heuristic design space
"""

import os
from typing import Dict, List, Tuple
from openai import OpenAI


class RandomRestartOperator:
    """
    O4 (Random Restart) Operator

    Unlike O1-O3 and O5 which refine or recombine existing heuristics,
    O4 completely ignores the current portfolio and asks the LLM to
    design a novel algorithm from first principles.  This prevents the
    portfolio from converging to a narrow family of strategies.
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
        """
        Args:
            problem: Problem type (e.g. mtrsp_md)
            heuristic_dir: Heuristic code directory (used for context only)
            task_description_file: Path to task description file
            output_dir: Output directory for generated files
            api_key: LLM API key
            model: LLM model name
        """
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

    def generate(self, portfolio: List[Dict] = None) -> Tuple[str, str]:
        """
        Execute O4 Random Restart: generate a heuristic from scratch.

        Args:
            portfolio: Current portfolio (accepted for interface compatibility,
                       but intentionally NOT used in prompt construction).

        Returns:
            (file_path, code): Path to the generated file and the code string.
        """
        print("\n" + "=" * 80)
        print("🔀 [O4 Random Restart] Generating heuristic from scratch")
        print("=" * 80)

        prompt = self._create_restart_prompt()
        llm_response = self._call_llm(prompt)
        extracted_code = self._extract_code_from_response(llm_response)

        if not extracted_code:
            print("✗ Failed to extract code from response")
            print("\nFull response:")
            print(llm_response)
            return None, None

        try:
            file_path = self._save_generated_heuristic(extracted_code)

            response_file = file_path.replace('.py', '_full_response.txt')
            with open(response_file, 'w', encoding='utf-8') as f:
                f.write(f"Operator: O4 Random Restart\n\n")
                f.write(f"Prompt used:\n{'-'*80}\n{prompt}\n\n")
                f.write(f"LLM Response:\n{'-'*80}\n{llm_response}")

            print(f"✓ Code saved to: {file_path}")

        except Exception as e:
            print(f"✗ Save failed: {str(e)}")
            return None, extracted_code

        print("\n" + "=" * 80)
        print("✅ [O4 Random Restart] Completed!")
        print("=" * 80 + "\n")

        return file_path, extracted_code

    def _create_restart_prompt(self) -> str:
        """
        Create a from-scratch design prompt.

        Deliberately does NOT reference any existing heuristic so that
        the LLM explores entirely new regions of the design space.
        """
        prompt = f"""# Problem Context

{self.task_description}

# Task: Design a Novel Heuristic Algorithm from Scratch

You are an expert in combinatorial optimisation and algorithm design.

## Objective

Design a **completely new** heuristic algorithm for the problem described above.
You are NOT given any existing algorithms to build upon — this is a fresh start.
Be creative and explore algorithmic strategies that are fundamentally different
from classical approaches (greedy, nearest-neighbour, insertion, etc.).

Consider (but do not limit yourself to):
- Population-based meta-heuristics adapted to a constructive setting
- Learning-based or adaptive priority rules
- Problem-structure-aware decomposition
- Constraint-guided construction with backtracking
- Hybrid strategies that combine multiple decision principles

## Requirements

1. The algorithm must be self-contained and executable.
2. The function name must follow the pattern: `<strategy_name>_<random_4_chars>`
   (e.g., `adaptive_cluster_k3p7`).
3. Follow the exact code format implied by the task description above.
4. Aim for correctness and generality across diverse instances.

## Response Format

***python_code:
[Your complete Python code here]
***

**CRITICAL:**
- Keep all code inside the *** delimiters.
- No truncation — the code must be complete and runnable.
- Explanations and reasoning are welcome outside the delimiters.

Please provide your novel heuristic algorithm now:"""

        return prompt

    def _call_llm(self, prompt: str) -> str:
        client = OpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1"
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a creative algorithm designer for combinatorial optimisation. "
                            "Generate novel, diverse heuristic algorithms that explore unexplored "
                            "algorithmic strategies."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.9  # Higher temperature for maximum creativity
            )
            return response.choices[0].message.content

        except Exception as e:
            print(f"✗ API call failed: {str(e)}")
            raise

    def _extract_code_from_response(self, response: str) -> str:
        from src.run_hyper_heuristic.helper_function import extract_code_from_response
        return extract_code_from_response(response)

    def _save_generated_heuristic(self, code: str) -> str:
        from src.run_hyper_heuristic.helper_function import save_generated_heuristic
        return save_generated_heuristic(code, output_dir=self.output_dir)
