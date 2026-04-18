# Automated Heuristic Design for Tugboat Scheduling: A Decomposition-Based LLM Evolution Framework

> \*\*Model-Aware Code Evolution: LLM-Driven Automated Heuristic Design for Tugboat Scheduling Problem Families\*\*

This repository contains the official implementation of the **DACHE** framework, a two-stage LLM-driven framework for automated heuristic design on novel combinatorial optimization problems.

\---

## Overview

Seaports handle over 80% of world trade by volume, and tugboat scheduling sits at the intersection of operational efficiency and carbon reduction. Existing work on tugboat scheduling suffers from a fundamental **one-model-one-algorithm** paradigm: every problem variant demands its own purpose-built algorithm with no reuse across variants. Manually crafting effective heuristics requires deep domain expertise, and any modification to the underlying model renders existing algorithms inapplicable.

To address these gaps, this paper makes two tightly coupled contributions:

1. **The MTRSP Family** — the first unified progressive modeling framework for tugboat scheduling, comprising three variants of increasing structural complexity.
2. **DACHE** — a unified LLM-driven framework that automatically designs high-quality heuristics for any MTRSP variant *without human-engineered operators*, completely decoupling algorithm design from problem modeling.

\---

## The MTRSP Family

The **Multi-Tugboat Routing and Scheduling Problem (MTRSP)** family comprises three progressively complex variants that together capture the full spectrum of real-world port operational requirements.

### Shared Problem Structure

A port operator manages a fleet of tugboats $\\mathcal{T} = {1, \\ldots, m}$ to serve a set of vessel tasks $\\mathcal{J} = {1, \\ldots, n}$ within a planning horizon $\[0, T\_{\\max}]$. Each task $s$ requires:

* One or more tugboats with combined horsepower $\\geq H\_s^{\\min}$
* At most $M\_s$ tugboats assigned simultaneously
* Service within time window $\[a\_s, b\_s]$

Tugboats are characterized by rated horsepower $P\_k$, fuel capacity $F\_k^{\\max}$, service fuel coefficient $\\alpha\_k$, and transit fuel coefficient $\\beta\_k$.

**Objective**: Minimize total fuel consumption plus a penalty for unserved tasks:

$$\\min\\ z = z\_{\\text{service}} + z\_{\\text{transit}} + z\_{\\text{penalty}}$$

### MTRSP (Baseline)

Single depot located at $\\mathrm{loc}\_b$, fixed speed $v = 10$ knots. The routing graph abstracts each task as a node with entry position $\\mathrm{loc}\_s^{\\text{start}}$ and exit position $\\mathrm{loc}\_s^{\\text{end}}$; transit arcs represent repositioning between consecutive tasks.

**Code**: `src/problems/mtrsp/`

### MTRSP-VS (Variable Speed)

Extends MTRSP by introducing discrete speed selection $\\mathcal{L} = {\\text{slow}, \\text{medium}, \\text{fast}}$ corresponding to ${8, 10, 12}$ knots. Power coefficients follow the cubic speed-power law $\\gamma\_\\ell = (v\_\\ell / v\_{\\text{medium}})^3$, creating a fundamental trade-off between fuel efficiency and time-window feasibility. Speed-dependent fuel coefficients $\\psi^{k\\ell}*s$ (service) and $\\phi^{k\\ell}*{ij}$ (transit) are pre-computed as constants before optimization. Adds $O(|\\mathcal{L}| \\cdot |\\mathcal{J}|)$ binary speed-selection variables.

**Code**: `src/problems/mtrsp\_vs/`

### MTRSP-MD (Multi-Depot)

Extends MTRSP to a multi-depot structure where each tugboat must both depart from and return to its designated home depot. Depot capacity constraints $\\delta\_b$ limit the number of tugboats per depot; depot membership $K\_b$ partitions the fleet across depots. The node set expands from $n+2$ to $n+2p$ nodes with depot-specific routing variables.

**Code**: `src/problems/mtrsp\_md/`

### Structural Comparison

|Feature|MTRSP|MTRSP-VS|MTRSP-MD|
|-|-|-|-|
|Depot structure|Single|Single|Multi|
|Speed|Fixed|Variable (3 levels)|Fixed|
|Additional variables|—|$O(\\vert\\mathcal{L}\\vert \\cdot \\vert\\mathcal{J}\\vert)$ more binary vars|$O(p \\cdot m)$ more nodes|
|Complexity increase|Baseline|Higher|Higher|

\---

## DACHE Framework

![DACHE Framework](figures/framework.png)

DACHE operates in two stages. For any CO problem, the solving process can be abstracted into four problem-agnostic steps: representing the solution state, defining executable operations, invoking domain-specific tools, and generating a decision strategy. DACHE decomposes algorithm design into four standardized modules forming the $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D}, \\mathcal{H})$ interface.

```
Input: Mathematical Model Description
          ↓
┌──────────────────────────────────────────────────────────┐
│  STAGE ONE: Decomposition \& Heuristic Initialization      │
│                                                            │
│  P Problem     O Operation    D Domain       H Heuristic  │
│  State Modeler Space Constr.  Primitive Lib  Designer     │
│                                                            │
│         Initial Portfolio Π₀ (N heuristics)               │
└──────────────────────────────────────────────────────────┘
          ↓
┌──────────────────────────────────────────────────────────┐
│  STAGE TWO: Automated Complementary Evolution             │
│                                                            │
│  O1 Weighted Mutation    O4 Random Restart                │
│  O2 Reflective Redesign  O5 Diversity Injection           │
│  O3 Selective Crossover  O6 Error-Driven Repair           │
│                                                            │
│  Complementary Portfolio Selection (MILP)                 │
│         ↓ (repeat I\_iter iterations)                      │
│  Output: Complementary Portfolio Π\* (N heuristics)        │
└──────────────────────────────────────────────────────────┘
```

### Stage One: The $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D}, \\mathcal{H})$ Interface

The key insight is that the first three modules pre-encode all domain-specific knowledge as callable, pre-verified functions, leaving the LLM to focus exclusively on generating lightweight decision rules in $\\mathcal{H}$.

#### $\\mathcal{P}$ — Problem State Modeler (`src/pipeline/problem\_state\_modeler.py`)

Prompts the LLM to define a structured state representation $\\mathcal{P} = (\\mathcal{P}*{\\text{static}},, \\mathcal{P}*{\\text{dynamic}})$:

* **Static component** $\\mathcal{P}\_{\\text{static}}$: time-invariant problem data — tugboat horsepower ratings $P\_k$, fuel capacities $F\_k^{\\max}$, task time windows $\[a\_s, b\_s]$, depot locations $\\mathrm{loc}\_b$; for MTRSP-VS additionally encodes speed-level parameters and fuel-speed coefficients $\\psi^{k\\ell}*s, \\phi^{k\\ell}*{ij}$; for MTRSP-MD encodes depot membership $K\_b$ and depot capacity $\\delta\_b$.
* **Dynamic component** $\\mathcal{P}\_{\\text{dynamic}}$: evolving solution state — current task-to-tugboat assignment, accumulated fuel consumption per tugboat, the set of unserved tasks, and the current scheduling time.

Generates three Python functions saved to `output/{problem}/generate\_problem\_state/problem\_state.py`:

* `get\_instance\_problem\_state(instance\_data)` — static features ($\\mathcal{P}\_{\\text{static}}$)
* `get\_solution\_problem\_state(instance\_data, solution)` — dynamic solution features ($\\mathcal{P}\_{\\text{dynamic}}$)
* `get\_observation\_problem\_state(instance\_data, solution)` — combined observation for heuristic decision-making

#### $\\mathcal{O}$ — Operation Space Constructor (`src/pipeline/operation\_space\_constructor.py`)

Prompts the LLM to define an action space $\\mathcal{O}$ comprising two categories of operations:

* **Constructive operations**: incrementally extend a partial solution by scheduling task $s$ — selecting which tugboats are assigned, determining service start time $\\tau\_s$, and inserting into each assigned tugboat's route at a feasible position.
* **Improvement operations**: modify a complete feasible solution — reassigning a task between tugboats, swapping the service order of two tasks, route segment reversal.

For MTRSP-VS, $\\mathcal{O}$ is augmented with speed-selection operations that assign a discrete speed level $\\ell \\in \\mathcal{L}$ to each service and transit leg. For MTRSP-MD, cross-depot coordination operations manage the home-depot return constraints.

Generates `output/{problem}/generate\_action\_space/action\_space.py` with operator classes inheriting from `BaseOperator`.

#### $\\mathcal{D}$ — Domain Primitive Library (`src/pipeline/domain\_primitive\_library.py`)

Prompts the LLM to construct a set of callable, pre-verified Python functions $\\mathcal{D} = {\\pi\_1, \\pi\_2, \\ldots, \\pi\_q}$, each encapsulating a specific piece of domain logic that the LLM cannot be expected to infer implicitly:

* **Feasibility validators**: horsepower requirement checks, fuel capacity checks, time window validators, tugboat limit checks.
* **Objective calculators**: service fuel consumption, transit fuel consumption, unserved task penalty.
* **Variant-specific utilities**: speed-level feasibility for MTRSP-VS; depot membership and capacity tracking for MTRSP-MD.

By encapsulating these subroutines as reusable helper functions, heuristics generated by $\\mathcal{H}$ remain lightweight decision rules rather than full solver constructions.

#### $\\mathcal{H}$ — Heuristic Designer (`src/pipeline/heuristic\_designer.py`)

Given the constructed $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D})$ interface, issues $N$ independent LLM calls to produce an initial portfolio $\\Pi\_0 = {h\_1, h\_2, \\ldots, h\_N}$. Each call generates a single heuristic $h: \\mathcal{P} \\rightarrow \\mathcal{O}$ as a Python function that maps the current state to a selected action by invoking primitives from $\\mathcal{D}$:

```python
def heuristic\_name(problem\_state: dict, algorithm\_data: dict, \*\*kwargs) -> tuple\[BaseOperator, dict]:
    ...
```

Each heuristic orchestrates solution construction through iterative state transitions:

$$\\mathcal{P}\_0 \\xrightarrow{o\_0 = h(\\mathcal{P}\_0;,\\mathcal{D})} \\mathcal{P}\_1 \\xrightarrow{o\_1 = h(\\mathcal{P}*1;,\\mathcal{D})} \\mathcal{P}2 ;\\cdots; \\xrightarrow{o{t-1} = h(\\mathcal{P}*{t-1};,\\mathcal{D})} \\mathcal{P}\_t$$

where $\\mathcal{P}\_0$ denotes an empty solution and $\\mathcal{P}\_t$ a complete feasible solution.

To promote diversity in $\\Pi\_0$, the generation prompt explicitly instructs the LLM to vary the underlying decision criteria: different state feature priorities, different tie-breaking rules, different weighting schemes for multi-objective components. Each generated heuristic undergoes executability validation (smoke testing) before admission to $\\Pi\_0$.

**Smoke Testing** (`smoke\_test` method): Tests each generated heuristic against a real problem instance; if it fails, passes the error traceback back to the LLM for targeted correction; retries up to `max\_try\_times=5` before abandoning.

### Stage Two: Evolutionary Operators

Given a set of $M$ training instances $\\mathcal{I} = {\\xi\_1, \\xi\_2, \\ldots, \\xi\_M}$, a complementary portfolio $\\Pi = {h\_1, \\ldots, h\_N}$ achieves collective performance:

$$F(\\Pi) = \\frac{1}{M}\\sum\_{\\xi \\in \\mathcal{I}} \\min\_{h \\in \\Pi} f\_\\xi(h)$$

which is provably no worse than any single heuristic, and substantially better when instances are heterogeneous. At each iteration, $N$ new candidates are generated by uniformly sampling from five operators (O1–O5). We denote by $r\_{\\xi h} \\in {1, \\ldots, 2N}$ the rank of $h$ on instance $\\xi$ within the current candidate pool, and $\\bar{r}*h = \\frac{1}{M}\\sum*{\\xi \\in \\mathcal{I}} r\_{\\xi h}$ the mean rank of $h$ across all training instances.

#### O1 — Weighted Mutation (`src/run\_hyper\_heuristic/o1\_weighted\_mutation.py`)

Samples heuristic $h$ from portfolio $\\Pi$ with probability proportional to $1/\\bar{r}\_h$, so better-performing heuristics (lower mean rank) are selected more frequently. Passes $h$'s code to the LLM with instructions to identify **one specific decision module** (e.g., task prioritization scoring, tugboat assignment selection, service start time computation) and apply a targeted modification while strictly preserving all remaining code. Performs local exploration around high-quality heuristics.

#### O2 — Reflective Redesign (`src/run\_hyper\_heuristic/o2\_reflective\_redesign.py`)

Samples heuristic $h$ with probability proportional to $\\bar{r}\_h$ (worse-performing heuristics selected more frequently). Passes $h$'s code together with its mean rank $\\bar{r}\_h$ to the LLM, instructing it to analyze structural weaknesses and produce a redesigned heuristic. Unlike O1, permits substantial logical restructuring. The explicit rank information allows the LLM to calibrate the degree of redesign: a heuristic ranked near the bottom calls for more fundamental reconstruction than one ranked near the middle.

#### O3 — Selective Crossover (`src/run\_hyper\_heuristic/o3\_selective\_crossover.py`)

Samples two distinct heuristics $h\_a, h\_b$ from $\\Pi$ with probability proportional to $1/\\bar{r}\_h$. Passes both code implementations to the LLM, instructing it to analyze the respective decision-making strengths of each parent and synthesize a new heuristic integrating the advantages of both. Different portfolio members often excel along different decision dimensions; code-level recombination yields broader competence than either parent alone.

#### O4 — Random Restart (`src/run\_hyper\_heuristic/o4\_random\_restart.py`)

Generates a new heuristic from scratch using the full $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D}, \\mathcal{H})$ interface with a fresh diversification instruction. No existing heuristic code is provided as context. Serves as an escape mechanism against portfolio homogenization when other operators repeatedly modify structurally similar code.

#### O5 — Diversity Injection (`src/run\_hyper\_heuristic/o5\_diversity\_injection.py`)

Passes the code of **all** heuristics in the current portfolio $\\Pi$ collectively to the LLM, instructing it to analyze the overall distribution of decision logic, identify patterns shared by all or most members, and generate a new heuristic whose core logic differs from every existing member along as many decision dimensions as possible. Unlike O4, diversification is informed by an explicit analysis of the current portfolio — actively targeting the logical blind spots of the existing ensemble.

#### O6 — Error-Driven Repair (`src/run\_hyper\_heuristic/o6\_error\_driven\_repair.py`)

Not sampled as an independent generation operator; triggered **reactively** whenever a candidate produced by O1–O5 fails executability validation. Passes the faulty code together with the complete error message or infeasibility record to the LLM, instructing targeted corrections without altering the core algorithmic logic. Repeats up to $I\_{\\text{rep}} = 3$ times; candidates remaining invalid are discarded. The objective is not performance improvement but maximizing the effective generation rate of the other five operators.

### Complementary Portfolio Selection (`src/run\_hyper\_heuristic/complementary\_selection\_simple.py`)

After generating $N$ new candidates via O1–O5, the current portfolio $\\Pi$ and new candidates are pooled into a combined set $\\mathcal{C}$ of size $2N$. The selection problem — choosing exactly $N$ heuristics from $\\mathcal{C}$ for maximum collective coverage — is formulated as a MILP using within-pool ranks $r\_{\\xi h} \\in {1, \\ldots, 2N}$ (replacing raw objective values to eliminate scale bias across instance sizes):

$$\\min\_{e\_h,, c\_{\\xi h}} \\quad \\frac{1}{M} \\sum\_{\\xi \\in \\mathcal{I}} \\sum\_{h \\in \\mathcal{C}} r\_{\\xi h} \\cdot c\_{\\xi h}$$

$$\\text{s.t.} \\quad \\sum\_{h \\in \\mathcal{C}} c\_{\\xi h} = 1, \\quad \\forall \\xi \\in \\mathcal{I}$$

$$c\_{\\xi h} \\leq e\_h, \\quad \\forall \\xi \\in \\mathcal{I},\\ h \\in \\mathcal{C}$$

$$\\sum\_{h \\in \\mathcal{C}} e\_h = N$$

$$e\_h \\in {0, 1},\\quad c\_{\\xi h} \\in {0, 1}$$

where $e\_h$ indicates whether heuristic $h$ is selected into the new portfolio, and $c\_{\\xi h}$ indicates whether instance $\\xi$ is covered by heuristic $h$. With candidate pool size $2N = 20$, this MILP involves at most $2N + 2NM$ binary variables and is solved to global optimality by Gurobi in seconds.

### Algorithm 1: DACHE Execution Procedure

```
Require: mathematical model description, training instances I, portfolio size N,
         maximum iterations I\_iter, maximum repair attempts I\_rep
Ensure:  Complementary heuristic portfolio Π\*

Stage One: (P, O, D, H) Decomposition
  (P): Invoke LLM to define state representation P = (P\_static, P\_dynamic)
  (O): Invoke LLM to define action space O
  (D): Invoke LLM to construct callable pre-verified primitives D = {π₁, π₂, ..., πq}
  (H): Issue N independent LLM calls → initial portfolio Π₀ = {h₁, ..., hN}

Stage Two: Evolutionary Refinement
  Π ← Π₀
  for iter = 1 to I\_iter do
    Π\_new ← ∅
    while |Π\_new| < N do
      Sample operator from {O1, O2, O3, O4, O5} uniformly at random
      Generate candidate h' via sampled operator
      if h' fails executability validation then
        h' ← O6-REPAIR(h', I\_rep)
      end if
      if h' ≠ NONE then
        Evaluate f\_ξ(h') for all ξ ∈ I
        Π\_new ← Π\_new ∪ {h'}
      end if
    end while
    Compute ranks r\_ξh for all h ∈ Π ∪ Π\_new, ξ ∈ I
    Π ← COMPLEMENTARYSELECT(Π ∪ Π\_new, I, N)
  end for
  return Π\* ← Π
```

\---

## Repository Structure

```
DACHE/
├── src/
│   ├── pipeline/                          # Stage One: (P, O, D, H) Interface
│   │   ├── problem\_state\_modeler.py       # P: Generates problem\_state.py
│   │   ├── operation\_space\_constructor.py # O: Generates action\_space.py
│   │   ├── domain\_primitive\_library.py    # D: Generates tool\_library.py
│   │   ├── heuristic\_designer.py          # H: Generates heuristic .py files
│   │   └── hyper\_heuristics/              # Runtime heuristic selection strategies
│   │       ├── single.py                  #   Single best heuristic
│   │       └── single\_construct\_single\_improve.py  # Two-phase construct+improve
│   │
│   ├── run\_hyper\_heuristic/               # Stage Two: Evolution Engine
│   │   ├── DACHEEvolver.py                # Main evolution controller (Algorithm 1)
│   │   ├── o1\_weighted\_mutation.py        # O1: Local exploration of top heuristics
│   │   ├── o2\_reflective\_redesign.py      # O2: Structural redesign of weak heuristics
│   │   ├── o3\_selective\_crossover.py      # O3: Recombination of complementary heuristics
│   │   ├── o4\_random\_restart.py           # O4: Fresh generation for diversity
│   │   ├── o5\_diversity\_injection.py      # O5: Portfolio-aware blind-spot targeting
│   │   ├── o6\_error\_driven\_repair.py      # O6: Reactive repair (not a main operator)
│   │   ├── complementary\_selection\_simple.py  # MILP-based portfolio selection
│   │   ├── run\_hyper\_heuristic.py         # Heuristic evaluation on instances
│   │   ├── helper\_function.py             # Utility functions
│   │   └── smoke\_test.py                  # Executability validation
│   │
│   ├── problems/
│   │   ├── base/                          # Abstract base classes
│   │   │   ├── components.py              # BaseSolution, BaseOperator
│   │   │   ├── env.py                     # BaseEnv
│   │   │   └── prompt/                    # 30+ LLM prompt templates
│   │   ├── mtrsp/                         # MTRSP: single depot, fixed speed
│   │   │   ├── components.py              # Solution, AppendTaskOperator, InsertTaskOperator
│   │   │   ├── env.py                     # Env (loads JSON, computes objective)
│   │   │   ├── task\_description.txt       # Complete mathematical formulation
│   │   │   ├── instance\_generation.ipynb  # Instance generation notebook
│   │   │   ├── heuristics/basic\_heuristics/   # Human-designed heuristics
│   │   │   └── heuristics/evovled\_heuristics/ # DACHE-generated heuristics
│   │   ├── mtrsp\_vs/                      # MTRSP-VS: variable speed
│   │   └── mtrsp\_md/                      # MTRSP-MD: multi-depot
│   │
│   └── util/
│       ├── util.py                        # Code parsing, LLM response extraction
│       └── llm\_client/                    # LLM backend adapters
│           ├── base\_llm\_client.py
│           ├── api\_model\_client.py        # Generic API client (Gemini, Claude, etc.)
│           ├── azure\_gpt\_client.py        # Azure OpenAI client
│           └── get\_llm\_client.py          # Client factory
│
├── output/
│   ├── llm\_config/                        # LLM configuration files (JSON)
│   ├── mtrsp/                             # MTRSP outputs
│   ├── mtrsp\_vs/                          # MTRSP-VS outputs
│   └── mtrsp\_mb/                          # MTRSP-MD outputs (multi-depot)
│       ├── data/
│       │   ├── test\_data/                 # Test instances (E\_10\_2\_v1.json, ...)
│       │   └── smoke\_data/               # Small instances for validation
│       ├── generate\_problem\_state/        # P outputs: problem\_state.py and logs
│       ├── generate\_heuristic/            # H outputs: generated heuristic .py files
│       └── result/                        # Evaluation results per instance
│
├── generate\_problem\_state.ipynb           # Step 1: Run P module
├── generate\_operation\_space.ipynb         # Step 2: Run O module
├── generate\_domain\_primitive\_library.ipynb # Step 3: Run D module
├── generate\_basic\_heuristic.ipynb         # Step 4: Run H module
├── evolve\_heuristic.ipynb                 # Step 5: Run Stage Two evolution
└── final\_result.ipynb                     # Step 6: Evaluate and summarize results
```

\---

## Environment Setup

### Requirements

```bash
pip install numpy pandas gurobipy
```

Key dependencies:

* **Gurobi** (≥ 10.0): Required for complementary portfolio selection MILP and baseline comparison. A free academic license is available at [gurobi.com](https://www.gurobi.com).
* **LLM API access**: Tested with Gemini 3.1 Flash Lite Preview (Google), Claude Sonnet 4.5 (Anthropic), DeepSeek-V3.2, and GPT-5.1.

### LLM Configuration

Configure your LLM in `output/llm\_config/`. Example configuration:

```json
{
    "type": "api\_model",
    "url": "https://openrouter.ai/api/v1/chat/completions",
    "api\_key": "YOUR\_API\_KEY",
    "model": "google/gemini-3-flash-preview",
    "temperature": 0.7,
    "top-p": 0.95,
    "max\_tokens": 3200,
    "max\_attempts": 50,
    "sleep\_time": 10
}
```

Supported model endpoints: OpenRouter, Anthropic (Claude), OpenAI, Azure OpenAI, DeepSeek. Set `"url"` to the corresponding API endpoint and `"model"` to the model identifier.

\---

## Quick Start

### Step 1–4: Stage One — $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D}, \\mathcal{H})$ Decomposition

Run the following notebooks in sequence for your target problem variant (`mtrsp`, `mtrsp\_vs`, or `mtrsp\_md`):

```bash
# Step 1: Generate problem state representation (P)
jupyter notebook generate\_problem\_state.ipynb

# Step 2: Generate action/operation space (O)
jupyter notebook generate\_operation\_space.ipynb

# Step 3: Generate domain primitive library (D)
jupyter notebook generate\_domain\_primitive\_library.ipynb

# Step 4: Generate initial heuristic portfolio (H)
jupyter notebook generate\_basic\_heuristic.ipynb
```

Each step calls the corresponding pipeline module, prompts the LLM, and saves generated code to `output/{problem}/`.

### Step 5: Stage Two — Evolutionary Refinement

```bash
jupyter notebook evolve\_heuristic.ipynb
```

This runs `DACHEEvolver` with the default configuration from the paper:

* Portfolio size $N = 10$
* Maximum iterations $I\_{\\text{iter}} = 100$
* Maximum repair attempts $I\_{\\text{rep}} = 3$
* Training set: 128 instances sampled uniformly across small/medium/large scales

### Step 6: Evaluate Results

```bash
jupyter notebook final\_result.ipynb
```

Reports optimality gap relative to Best Known Solution (BKS):

$$\\text{Gap} = \\frac{z\_{\\text{method}} - z\_{\\text{BKS}}}{z\_{\\text{BKS}}} \\times 100%$$

\---

## Problem Data Format

Instance files are JSON with the following structure:

```json
{
    "num\_tasks": 30,
    "num\_tugboats": 6,
    "tasks": {
        "1": {
            "max\_tugs": 3,
            "min\_horsepower": 8000,
            "time\_window": \[2.0, 4.5],
            "service\_time": 1.2
        }
    },
    "tugboats": {
        "1": {
            "horsepower": 5200,
            "fuel\_capacity": 100.0,
            "alpha": 0.16,
            "beta": 0.07
        }
    },
    "time\_matrix": {
        "0\_1": 0.35,
        "1\_2": 0.48
    },
    "big\_M": 1000,
    "planning\_horizon": 24,
    "penalty\_weight": 500
}
```

Instance generation notebooks are provided in `src/problems/{variant}/instance_generation.ipynb`. Instances are stored in `output/{variant}/data/test_data/` and named as `E_{tasks}_{tugboats}_v{version}.json` (e.g., `E_30_6_v1.json`, `E_150_30_v1.json`, `E_290_58_v1.json`).

\---

## Adding a New Problem

To apply DACHE to a new combinatorial optimization problem:

1. **Define problem components** by subclassing `BaseSolution` and `BaseOperator` in `src/problems/{your\_problem}/components.py`:

```python
from src.problems.base.components import BaseSolution, BaseOperator

class Solution(BaseSolution):
    def \_\_init\_\_(self, ...):
        ...

class YourOperator(BaseOperator):
    def run(self, solution: Solution) -> Solution:
        ...
```

2. **Define the environment** by subclassing `BaseEnv` in `src/problems/{your\_problem}/env.py`:

```python
from src.problems.base.env import BaseEnv

class Env(BaseEnv):
    def load\_data(self, data\_name): ...
    def init\_solution(self): ...
    def get\_key\_value(self): ...  # objective function
```

3. **Write a problem description** in `src/problems/{your\_problem}/task\_description.txt` with the mathematical formulation, constraints, and input/output specifications.
4. **Run the five notebooks** in order (Steps 1–6 above) with `problem = "your\_problem"`.

The $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D}, \\mathcal{H})$ interface and Stage Two evolution require no modification — only the problem-specific module contents are updated to reflect the new constraints.

\---

## Experimental Results

### Main Results

Experiments across 15 instance scales ($10\_2$ to $290\_58$) compare DACHE against:

* **Gurobi 10.0** (commercial MILP solver) with time limits of 5/10/20/30 minutes
* **Human-designed heuristics** (two-phase greedy, see `src/problems/{variant}/heuristics/basic\_heuristics/`)
* **HeurAgenix** (Yang et al., 2025) — representative existing LLM-AHD method

**DACHE is the only method achieving full feasibility across all three variants at all scales.**

#### MTRSP Results (selected)

|Scale|Gurobi (30min)|Human-designed|HeurAgenix|**DACHE**|
|-|-|-|-|-|
|90\_18|0.0%|9.4% (8.1s)|9.2% (6.5s)|**6.5% (5.9s)**|
|150\_30|24.4%|16.5% (251s)|15.4% (20.9s)|**0.0% (12.3s)**|
|210\_42|93.5%|20.1% (589s)|21.6% (47.6s)|**0.0% (38.5s)**|
|290\_58|—|22.6% (1153s)|26.5% (142.7s)|**0.0% (114.5s)**|

#### Feasibility of LLM-AHD Methods

|Method|MTRSP|MTRSP-VS|MTRSP-MD|
|-|-|-|-|
|FunSearch|✗ infeasible|✗ infeasible|✗ infeasible|
|EoH|✗ infeasible|✗ infeasible|✗ infeasible|
|ReEvo|✗ infeasible|✗ infeasible|✗ infeasible|
|EoH-S|✗ infeasible|✗ infeasible|✗ infeasible|
|HeurAgenix|✓|✗ infeasible|✗ infeasible|
|**DACHE**|✓|✓|✓|

### Ablation Studies

**Portfolio size**: Single heuristic ($N=1$) achieves \~8–11% gap; gap decreases monotonically as $N$ increases, converging to near zero by $N=10$, directly validating the complementary portfolio design.

**Operator contribution**: Removing any single operator consistently degrades performance across all three variants. O1 (Weighted Mutation) contributes most critically; O3 (Selective Crossover) second. O4 and O5 are indispensable against portfolio homogenization.

**Backbone LLM robustness**: All four tested LLMs (Gemini 3.1 Flash Lite Preview, Claude Sonnet 4.5, DeepSeek-V3.2, GPT-5.1) produce feasible solutions across all variants, demonstrating that the $(\\mathcal{P}, \\mathcal{O}, \\mathcal{D}, \\mathcal{H})$ interface effectively lowers the capability threshold required of the backbone model by pre-encoding all domain-specific knowledge as callable primitives.

\---

## Citation

If you use this code or the MTRSP benchmark in your research, please cite:

```bibtex
@article{dache2025,
  title={Model-Aware Code Evolution: LLM-Driven Automated Heuristic Design for Tugboat Scheduling Problem Families},
  year={2025}
}
```

\---

## Related Work

* **HeurAgenix** (Yang et al., 2025): Two-stage hyper-heuristic framework with contrastive evolution and LLM-guided selection. Applied here as a baseline — achieves feasibility only on MTRSP (the simplest variant).
* **EoH** (Liu et al., 2024): Evolutionary framework co-evolving thought descriptions and executable code. Fails to produce feasible solutions on the MTRSP family.
* **ReEvo** (Ye et al., 2024): Reflective evolution with verbal gradient signals. Fails on MTRSP family.
* **FunSearch** (Romera-Paredes et al., 2024): Program search with LLM + evolutionary evaluator. Fails on MTRSP family.
* **EoH-S** (Liu et al., 2026): Complementary set evolution. Fails on MTRSP family.
* **AlphaEvolve** (Novikov et al., 2025): Full codebase evolution. Requires existing high-quality algorithmic codebase as starting point — inapplicable to genuinely novel problems.

All existing LLM-AHD methods have been evaluated exclusively on classical benchmarks (TSP, CVRP, OBP) abundant in LLM pretraining corpora. The MTRSP family is formulated here for the first time, enabling genuine evaluation of reasoning from mathematical specifications rather than memorized solutions.

