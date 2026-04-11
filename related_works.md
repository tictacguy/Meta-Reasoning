# Related Work

## Overview

Recent years have seen a rapid proliferation of techniques aimed at improving LLM reasoning without retraining — primarily through prompting, orchestration, and agent-style control loops. Despite their differences, these methods share a common assumption: **the language model remains the primary cognitive subject**, responsible both for generating content and for determining how to reason.

This document maps the landscape and clarifies where Meta-Reasoning SDK departs from it.

---

## 1. Chain-of-Thought and Structural Extensions

Chain-of-Thought (CoT) prompting [1] introduced the idea that eliciting intermediate reasoning steps could significantly improve performance on complex tasks. Subsequent work explored branching, voting, and graph-based reasoning:

- **Self-Consistency** [2] — samples multiple CoT paths and selects the most frequent answer via majority voting.
- **Tree-of-Thoughts (ToT)** [3] — structures reasoning as a tree with explicit branching and backtracking, evaluated by the model itself.
- **Graph-of-Thoughts (GoT)** [4] — generalizes ToT to arbitrary graph structures, allowing merging and refinement of reasoning paths.

All of these operate within the same paradigm: the model generates, evaluates, and selects its own reasoning trajectories. The "structure" is topological (tree, graph) but the cognitive control remains internal.

## 2. Meta-Reasoning Prompting

Meta-Reasoning Prompting (MRP) [5] frames reasoning as a two-stage process: the model first selects an appropriate reasoning strategy based on task cues, then applies it. While effective across benchmarks, MRP remains firmly **internalist** — strategy selection, application, and evaluation are all carried out by the same model using the same statistical machinery. The "meta" component is an additional layer of prompting, not a separation of cognitive roles.

## 3. Self-Evaluation and Critic Loops

A family of approaches attempts to introduce higher-order control through recursive self-evaluation:

- **Reflexion** [6] — the model reflects on its own failures and generates verbal reinforcement signals to improve subsequent attempts.
- **Self-Refine** [7] — iteratively generates, critiques, and refines its own output.

These systems show gains in accuracy, but they rely on the model evaluating itself using the same representational space that produced the output. This makes it difficult to distinguish reasoning failures caused by task difficulty from those caused by rigid or biased cognitive patterns. Self-evaluation tends to **reinforce dominant reasoning modes** rather than systematically explore alternatives.

## 4. Agent Frameworks and Planning Loops

Work on agent frameworks (ReAct [8], Toolformer, planning–execution loops) emphasizes modularity and tool use. The model is embedded in an environment where it can plan, act, observe outcomes, and revise. However, even in these architectures the language model **retains control over strategic decisions**. The external system enforces execution constraints or provides feedback, but it does not govern the *form* of reasoning itself.

---

## Comparative Table

| Dimension | CoT / ToT / GoT | MRP [5] | Reflexion [6] / Self-Refine [7] | Agent Loops | **Meta-Reasoning SDK** |
|---|---|---|---|---|---|
| Who selects reasoning strategy? | Model | Model (two-stage) | Model | Model | **External controller** |
| Who evaluates reasoning quality? | Model (or voting) | Model | Model | Environment + Model | **Controller (form only)** |
| Semantic blindness | No | No | No | Partial | **Yes** |
| Mutation of reasoning | No | No | Verbal self-correction | Tool switching | **Formal operators (BAN, REQUIRE, COMPRESS...)** |
| Failure treatment | Error to fix | Error to fix | Signal for retry | Signal for re-plan | **First-class informative output** |
| Persistent cognitive memory | No | No | Short-term verbal | Task-level | **Epistemic Ledger (structural)** |
| Cognitive heteronomy | No | No | No | No | **Yes** |

---

## 5. Our Departure

The Meta-Reasoning SDK departs from the internalist assumption that reasoning strategy selection and regulation must occur within the language model. The key architectural differences:

**The model is a substrate, not an agent.** It does not select strategies, evaluate its own output, or decide when to stop. All meta-cognitive functions are externalized into a Cognitive Controller that is deliberately semantically blind — it observes the *form* of reasoning (entropy, repetition, stall, premature convergence), not its truth value.

**Reasoning is an object of manipulation, not optimization.** Existing meta-reasoning approaches aim to help models choose better tools or prompts to solve tasks more efficiently. We treat reasoning trajectories as objects to be explored, constrained, and transformed — independent of task success.

**Improvisation through constraint, not freedom.** Instead of asking the model to "think harder" or "reflect", the controller imposes formal mutation operators: banning dominant strategies, requiring unexplored moves, compressing conceptual space, forcing contradiction search. The model improvises because it *cannot do otherwise* — like a jazz musician playing within imposed harmonic constraints.

**Failure is informative, not terminal.** Dead ends, contradictions, and collapsed trajectories are recorded in the Epistemic Ledger as structural data. The system learns which cognitive spaces to avoid, not what answers to prefer.

From a broader perspective, this work aligns more closely with traditions in **distributed cognition** and **control theory** than with prompt engineering or agent design. To our knowledge, no prior work proposes a fully heteronomous reasoning architecture in which language models are systematically prevented from selecting their own reasoning strategies and are instead subjected to external governance aimed at inducing improvisation under constraint.

---

## References

[1] J. Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models," *NeurIPS*, 2022. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)

[2] X. Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models," *ICLR*, 2023. [arXiv:2203.11171](https://arxiv.org/abs/2203.11171)

[3] S. Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large Language Models," *NeurIPS*, 2023. [arXiv:2305.10601](https://arxiv.org/abs/2305.10601)

[4] M. Besta et al., "Graph of Thoughts: Solving Elaborate Problems with Large Language Models," *AAAI*, 2024. [arXiv:2308.09687](https://arxiv.org/abs/2308.09687)

[5] L. Sui et al., "Meta-Reasoning Prompting: Making Large Language Models Better at Complex Reasoning," 2024. [arXiv:2406.11698](https://arxiv.org/abs/2406.11698)

[6] N. Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning," *NeurIPS*, 2023. [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)

[7] A. Madaan et al., "Self-Refine: Iterative Refinement with Self-Feedback," *NeurIPS*, 2023. [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)

[8] S. Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models," *ICLR*, 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
