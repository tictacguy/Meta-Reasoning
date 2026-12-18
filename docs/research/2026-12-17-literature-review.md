<!-- Literature review compiled on 2026-12-17 for the Meta-Reasoning evaluation. Every entry was found online on that date. Spot checks against the arXiv pages: ReasonIF (2510.15211, averages over six models in Sec. 4.2), CoT-Control (2603.05706) and Cao et al. (2605.14186) match the figures quoted here. Entries marked PRELIMINARY are preprints; entries marked "not verified" could not be confirmed. -->

# Literature review for Meta-Reasoning: externally governed LLM reasoning (state as of 2026-12-17)

Scope: research relevant to an external, semantically blind controller that reads self-reported reasoning "moves" and confidence, computes structural metrics (entropy, repetition, depth without novelty, premature closure) and applies prompt-level mutations (BAN, REQUIRE, COMPRESS, INVERT_CAUSALITY, REQUIRE_CONTRADICTION), with an epistemic ledger fed back into the prompt.

Legend: **VERIFIED** = peer-reviewed venue (conference/journal) or independently replicated. **PRELIMINARY** = arXiv preprint only, workshop, or a single source. "Not verified" = I could not confirm the detail online. Every paper below was found online on 2026-12-17. Numbers come from the abstract or the paper pages I could read. Where I only saw a secondary summary, I say so.

---

## 1. Summary: what the field knows in Dec 2026 that matters for an external, semantically blind controller

1. **Self-reports about reasoning are unreliable.** CoT is often unfaithful. Reasoning models verbalize the hints they actually use only 1-20% of the time (Chen et al. 2025). Models deny using injected reasoning more than 90% of the time (Hao et al. 2026). A post-hoc JSON label of "which moves I used" is an even weaker signal than the CoT itself. A controller that trusts self-labels measures what the model *says* it did, not what it did.
2. **Instructions about the reasoning process are poorly obeyed.** Reasoning models follow instructions *inside* their reasoning about 15.6% of the time, against 57.3% in the final answer (ReasonIF). Claude Sonnet 4.5 controls its CoT 2.7% of the time, against 61.9% for its output (CoT-Control, 2026). Expect BAN/REQUIRE mutations to change the *labels* more than the reasoning.
3. **External control works when the control signal is grounded.** 2026 metacognitive controllers report real gains, but they act on signals that are hard to fake: token-level confidence (DeepConf), agreement across samples (Adaptive-Consistency, CISC), hidden-state probes, or a learned or evaluator-based progress estimate (MetaCtrl, CoT2-Meta, CDS). An external harness around Claude Sonnet 4.6 using pre- and post-solve confidence raised pooled accuracy from 48.3 to 56.9 (Cao et al. 2026, preprint).
4. **Intrinsic self-correction is net-negative unless the error-introduction rate is very low.** The modern view treats it as a control decision ("iterate only when ECR/EIR > Acc/(1-Acc)"). At equal token cost, Self-Refine and Reflexion lose to repeated sampling with majority vote for 1.5B-7B models.
5. **Diversity helps coverage (pass@k, best-of-N with a verifier) but is fragile under majority vote.** Surface diversity is not approach diversity. Strategy-diverse candidate sets improve test-time scaling (EMNLP 2026). Forced switching between strategies looks like "underthinking": frequent thought switches correlate with wrong answers.
6. **More thinking is not monotonically better.** Overthinking on easy problems, underthinking on hard ones, and inverse scaling with longer reasoning on some tasks are all well documented. A "premature closure" penalty (high confidence with few moves) conflicts with the evidence that short answers are often right on easy items.
7. **Evaluation must use matched compute, no oracle stopping, and uncontaminated benchmarks.** GSM8K, MATH-500, AIME 2024/2025, GPQA-Diamond and ARC-AGI-1/2 are saturated or near-saturated at the frontier by late 2026. Fresh competitions (MathArena: AIME/HMMT 2026), BBEH, HLE (with label-noise caveats) and ARC-AGI-3 still separate systems. Small open models keep headroom on everything.

---

## 2. Findings by topic

### 2.1 Test-time compute scaling and reasoning models

- **Snell, Lee, Xu, Kumar. "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Parameters for Reasoning." ICLR 2025.** https://arxiv.org/abs/2408.03314 · https://openreview.net/forum?id=4FWAwZtd2n
  Which test-time strategy works best (PRM search or sequential revision) depends on prompt difficulty. Compute-optimal per-prompt allocation is more than 4x more efficient than best-of-N. On easy and medium questions, extra test-time compute can beat a 14x larger model at matched FLOPs, but not on the hardest questions. **VERIFIED**
- **DeepSeek-AI (Guo et al.). "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning." Nature 645, 633-638 (2025).** https://www.nature.com/articles/s41586-025-09422-z · arXiv https://arxiv.org/abs/2501.12948
  Pure RL with GRPO on verifiable rewards makes reflection, verification and "dynamic strategy adaptation" emerge without human reasoning traces. Distillation then transfers these patterns to small models. **VERIFIED**
- **Muennighoff et al. "s1: Simple test-time scaling." EMNLP 2025.** https://arxiv.org/abs/2501.19393 · https://aclanthology.org/2025.emnlp-main.1025/
  Budget forcing either truncates thinking or appends "Wait" when the model tries to stop. It lifts s1-32B on AIME24 from 50% to 57%. Appending "Wait" (53.3%) beat neutral continuations such as "Hmm" (50.0%). Token-count instructions alone fail because the models cannot count tokens. This is direct evidence that crude, content-blind external interventions on the process can work. **VERIFIED**
- **Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS 2025 (Oral).** https://arxiv.org/abs/2504.13837
  RLVR models win at pass@1, but base models win at large k. RLVR improves sampling efficiency and narrows coverage rather than adding new reasoning patterns. **VERIFIED**
- **Chen et al. "Do NOT Think That Much for 2+3=? On the Overthinking of Long Reasoning Models." ICML 2025 (PMLR 267).** https://proceedings.mlr.press/v267/chen25bx.html · https://arxiv.org/abs/2412.21187
  On QwQ-32B-Preview and R1, the first answer is already correct in more than 85% of cases. A second solution introduces a *new strategy* only about 50% of the time. Overthinking is worst on easy problems. **VERIFIED**
- **Wang et al. "Thoughts Are All Over the Place: On the Underthinking of Long Reasoning Models." NeurIPS 2025.** https://arxiv.org/abs/2501.18585
  Incorrect responses use 225% more tokens and contain 418% more thought switches than correct ones. A decoding-time thought-switching penalty (TIP) improves QwQ-32B-Preview accuracy without fine-tuning. This bears directly on any controller that *forces* strategy changes. **VERIFIED**
- **Ma et al. "Reasoning Models Can Be Effective Without Thinking." arXiv 2025.** https://arxiv.org/abs/2504.09858
  Skipping thinking by prefilling an empty thought box becomes competitive as k grows in pass@k, especially under budgets below about 3k tokens. Parallel NoThinking plus a selector can beat full thinking at matched tokens with roughly 9x lower latency. **PRELIMINARY**
- **Gema et al. "Inverse Scaling in Test-Time Compute." TMLR (12/2025).** https://arxiv.org/abs/2507.14417
  Tasks were built on which longer reasoning *lowers* accuracy, and five failure modes are identified. Example: Claude Opus 4 drops from near-perfect to about 80% on "Misleading Python" with extended thinking. **VERIFIED**
- **Aggarwal & Welleck. "L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning." COLM 2025.** https://arxiv.org/abs/2503.04697
  LCPO trains models to respect length budgets given in the prompt. The 1.5B L1 model beats GPT-4o at equal reasoning length. **VERIFIED**
- **Qwen Team. "Qwen3 Technical Report." arXiv 2025.** https://arxiv.org/abs/2505.09388
  A unified thinking/non-thinking model with a user-set thinking budget (hard truncation plus a forced answer). Accuracy rises with budget on AIME, LiveCodeBench and GPQA. **PRELIMINARY** (technical report)
- **Sui et al. "Stop Overthinking: A Survey on Efficient Reasoning for LLMs." TMLR 2025.** https://arxiv.org/abs/2503.16419 . Survey. **VERIFIED**
- **"Reasoning on a Budget: A Survey of Adaptive and Controllable Test-Time Compute in LLMs." arXiv 2025.** https://arxiv.org/abs/2507.02076
  Distinguishes controllable (fixed-budget) from adaptive methods. Overthinking dominates on easy problems and underthinking on hard ones. Authors not verified. **PRELIMINARY**
- **"The Art of Scaling Test-Time Compute for Large Language Models." arXiv 2025.** https://arxiv.org/abs/2512.02008
  A large empirical comparison: no single test-time strategy wins across settings. Authors not verified. **PRELIMINARY**

### 2.2 Self-verification, self-critique, self-correction

- **Huang et al. "Large Language Models Cannot Self-Correct Reasoning Yet." ICLR 2024.** https://arxiv.org/abs/2310.01798
  Without external feedback, self-correction does not help and sometimes hurts. GPT-3.5 on GSM8K flips correct answers to wrong (8.8%) more often than wrong to correct (7.0%). Earlier reported gains came from oracle-label stopping. **VERIFIED**
- **Kamoi et al. "When Can LLMs Actually Correct Their Own Mistakes? A Critical Survey of Self-Correction of LLMs." TACL 12 (2024).** https://aclanthology.org/2024.tacl-1.78/
  No prior work shows successful self-correction with prompted-LLM feedback, except on tasks exceptionally suited to it. The bottleneck is generating the feedback. The survey includes a checklist for experimental design. **VERIFIED**
- **Tyen et al. "LLMs cannot find reasoning errors, but can correct them given the error location." Findings of ACL 2024.** https://aclanthology.org/2024.findings-acl.826/
  The best model (GPT-4) locates the first mistake with only 52.87% accuracy, yet models repair well when told *where* the error is. A small trained classifier can supply that location. **VERIFIED**
- **Kumar et al. "Training Language Models to Self-Correct via Reinforcement Learning (SCoRe)." ICLR 2025 (Oral).** https://arxiv.org/abs/2409.12917
  Multi-turn online RL improves self-correction by 15.6% and 9.1% on MATH and HumanEval (Gemini 1.0 Pro / 1.5 Flash; the exact model-benchmark pairing was not verified). Intrinsic correction becomes useful only after it is trained for. **VERIFIED**
- **Liu & Meng. "Self-Correction as Feedback Control: Error Dynamics, Stability Thresholds, and Prompt Interventions in LLMs." arXiv 2604.22273 (2026).** https://arxiv.org/abs/2604.22273
  Models self-correction as a two-state Markov chain with an error introduction rate (EIR) and an error correction rate (ECR). Rule: iterate only if ECR/EIR > Acc/(1-Acc). Across 7 models on GSM8K, MATH and StrategyQA, an EIR of about 0.5% separates models that benefit from those that degrade. o3-mini gains +3.4 pp, Claude Opus 4.6 +0.6 pp, and GPT-5 plus four other models lose accuracy. A "verify-first" prompt turns GPT-4o-mini's -6.2 pp loss into +0.2 pp. **PRELIMINARY** (closest framing to Meta-Reasoning's control-loop thesis)
- **Stav et al. "When Does Intrinsic Self-Correction Help? A Task-Sensitive Analysis." arXiv 2606.23196 (2026).** https://arxiv.org/abs/2606.23196
  Self-correction helps on verifiable, reasoning-heavy tasks and is negligible or negative on non-verifiable, low-reasoning ones. **PRELIMINARY**
- **d'Aliberti & Horta Ribeiro. "The Illusion of Insight in Reasoning Models." arXiv 2601.00514 (2026).** https://arxiv.org/abs/2601.00514
  Over more than 1M traces, mid-trace "Aha" strategy shifts are rare, do not grow with training and seldom improve accuracy. *Externally induced* shifts at high entropy reliably improve accuracy. This supports external strategy perturbation, but only when triggered by uncertainty. **PRELIMINARY**
- **Mirzaei. "Sample More, Reflect Less: Self-Refine and Reflexion Lose to Repeated Sampling at Equal Token Cost, from 1.5B to 7B." arXiv 2607.28576 (2026).** https://arxiv.org/abs/2607.28576
  In 36 cost-matched comparisons, no method beat majority-vote repeated sampling. All 18 comparisons where the model inspects its own output came out negative. At 7B, Self-Refine and forced Reflexion stay 3.6-10.1 points below the baseline. **PRELIMINARY** (single author, small models)
- **Lee et al. "RefineBench: Evaluating Refinement Capability of Language Models via Checklists." arXiv 2511.22173 (2025).** https://arxiv.org/abs/2511.22173
  Unguided self-refinement barely moves frontier models: Gemini 2.5 Pro +1.8%, DeepSeek-R1 -0.1%. With targeted natural-language feedback, large models approach near-perfect scores within 5 turns. **PRELIMINARY**

### 2.3 External control of cognition, metacognition, calibration, and faithfulness of self-reports

*Strategy selection and metacognitive controllers*

- **Gao et al. "Meta Reasoning for Large Language Models (Meta-Reasoning Prompting)." arXiv 2406.11698 (2024).** https://arxiv.org/abs/2406.11698
  The LLM first picks a reasoning method (CoT, ToT, ...) from method descriptions, then applies it. It approaches the state of the art across tasks, with benefits concentrated in larger models. Closest namesake to this project. **PRELIMINARY**
- **Zhou et al. "Self-Discover: Large Language Models Self-Compose Reasoning Structures." NeurIPS 2024.** https://arxiv.org/abs/2402.03620
  The model selects and composes atomic reasoning modules into a structure. Up to +32% over CoT on BBH, MATH and agent tasks, and more than 20% over CoT-SC at 10-40x less compute. **VERIFIED**
- **Sui et al. "Meta-Reasoner: Dynamic Guidance for Optimized Inference-time Reasoning in LLMs." arXiv 2502.19918 (2025).** https://arxiv.org/abs/2502.19918
  A contextual bandit (LinUCB) over strategies such as backtrack, restart, switch approach and clarify. It conditions on an LLM-written progress report and reports +9-12% accuracy with 28-35% less inference time on Game-of-24 and TheoremQA. Architecturally the nearest prior work to Meta-Reasoning's mutation controller, with a *learned* arm selector. **PRELIMINARY**
- **Ma et al. "CoT2-Meta: Budgeted Metacognitive Control for Test-Time Reasoning." arXiv 2603.28135 (2026).** https://arxiv.org/abs/2603.28135
  Training-free. A meta-controller expands, prunes, repairs, stops or falls back over partial trajectories, scored by an online process oracle. At matched budgets: MATH 92.8 (+3.6), GPQA 90.4 (+5.2), BBEH 75.8 (+2.0), HLE 48.8 (+4.3) over the best baseline. The backbone is not named on the abstract page. **PRELIMINARY**
- **Wen et al. "MetaCtrl: Your LLMs Can Reason Better and More Concisely with a Metacognitive Controller." arXiv 2609.37304 (2026).** https://arxiv.org/abs/2609.37304
  A small RL-trained controller steers a frozen reasoner (continue / simplify / skip / conclude). R1-Distill-Qwen-7B: +4.7 points and -53.3% length. Transfer to unseen Qwen3-14B: +2.9 points and -50.3% length. **PRELIMINARY**
- **Scoville et al. "Cognitive Demand Steering for Adaptive Meta-Reasoning in LLMs." arXiv 2608.01319 (2026).** https://arxiv.org/abs/2608.01319
  Training-free. A forward-looking "residual demand" evaluator drives a meta-controller that chooses interventions designed with 16 cognitive-science dimensions. Reports +21.9% over direct calls and +9% over CoT, averaged over 3 frontier LLMs and 6 benchmarks. **PRELIMINARY**
- **Cao et al. "LLMs Know When They Know, but Do Not Act on It: A Metacognitive Harness for Test-time Scaling." arXiv 2605.14186 (2026).** https://arxiv.org/abs/2605.14186
  Monitoring is kept separate from reasoning, following Nelson-Narens. A feeling-of-knowing signal before solving and a judgment-of-learning signal after each attempt gate accept / retry / aggregate. With a fixed Claude Sonnet 4.6, pooled accuracy rises from 48.3 to 56.9 on HLE-Verified, LiveCodeBench v6 and R-Bench-V. The paper also finds that reasoning length does *not* adapt to the model's own confidence without the harness. **PRELIMINARY** (strong evidence for the "govern from outside" thesis)
- **Long et al. "Self-Verification Dilemma: Experience-Driven Suppression of Overused Checking in LLM Reasoning." arXiv 2602.03485 (2026).** https://arxiv.org/abs/2602.03485
  Most recheck steps in reasoning traces are confirmatory, not corrective. Detecting a recheck and suppressing it, based on retrieved past outcomes, cuts tokens by up to 20.3% at equal accuracy. This is a data-driven analogue of "BAN the dominant move". **PRELIMINARY**

*Taxonomies of reasoning behaviours (useful for an independent move classifier)*

- **Gandhi et al. "Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs." arXiv 2503.01307 (2025; OpenReview).** https://arxiv.org/abs/2503.01307
  Four behaviours (verification, backtracking, subgoal setting, backward chaining) determine whether RL self-improvement works. Priming with *incorrect* solutions that contain the right behaviours works about as well as priming with correct ones. Venue not verified. **PRELIMINARY**
- **Bogdan, Macar, Nanda, Conmy. "Thought Anchors: Which LLM Reasoning Steps Matter?" arXiv 2506.19143 (2025).** https://arxiv.org/abs/2506.19143
  Sentence-level function taxonomy, labelled by an LLM, plus counterfactual resampling. Planning and backtracking sentences act as "anchors" with outsized causal effect on the answer. **PRELIMINARY**
- **Lee, Queen, Zou. "ReasonOps: Operator Segmentation for LLM Reasoning Traces." arXiv 2605.29192 (2026).** https://arxiv.org/abs/2605.29192
  Unsupervised discovery of 7 discourse operators (backtracking, inferring, hypothesizing, ...) over 44,662 traces from 12 thinking models. LLM judges reproduce the labels at 70-76% accuracy. Reflective operators help on hard problems and hurt on easy ones. Operator statistics predict correctness from 50% of a trace. **PRELIMINARY** (a ready-made basis for *externally* labelling moves)

*Calibration and confidence*

- **Xiong et al. "Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs." ICLR 2024.** https://arxiv.org/abs/2306.13063
  Verbalized confidence is systematically overconfident. Consistency across samples and better aggregation help. **VERIFIED**
- **Yoon et al. "Reasoning Models Better Express Their Confidence." NeurIPS 2025.** https://arxiv.org/abs/2505.14489
  Reasoning models are better calibrated in verbalized confidence in 33 of 36 settings, and the gain comes from slow thinking itself. **VERIFIED**
- **Moran & Whiting. "LLMs Show No Signs of Verbalized Individuated Metacognition." NeurIPS 2026.** https://arxiv.org/abs/2605.24299
  Across 22 frontier LLMs and 6 benchmarks, binary confidence is roughly rank-one across models: models share a notion of item difficulty, not *self*-knowledge. The confidence-accuracy link vanishes once consensus items are removed. The authors explicitly question confidence-based routing and abstention. **VERIFIED** (peer-reviewed venue per the arXiv v2 comment)
- **Gani et al. "Quantifying Faithful Confidence Expression in Large Reasoning Models." arXiv 2606.03969 (2026).** https://arxiv.org/abs/2606.03969
  Verbal decisiveness poorly matches internal uncertainty (token probabilities, hidden states, sample consistency). Prompt fixes designed for non-reasoning models do not transfer to reasoning models. **PRELIMINARY**

*Faithfulness of reasoning traces and self-reports (critical for the controller)*

- **Turpin, Michael, Perez, Bowman. "Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting." NeurIPS 2023.** https://arxiv.org/abs/2305.04388
  Biasing features such as a suggested answer cut BBH accuracy by up to 36.3% (GPT-3.5), and the CoT never mentions them. **VERIFIED**
- **Lanham et al. "Measuring Faithfulness in Chain-of-Thought Reasoning." arXiv 2307.13702 (2023).** https://arxiv.org/abs/2307.13702
  Interventions on the CoT (truncation, inserted mistakes, paraphrase) show that dependence on the CoT varies widely by task, and larger models are often *less* faithful. **PRELIMINARY** (widely replicated in spirit)
- **Chen et al. (Anthropic). "Reasoning Models Don't Always Say What They Think." arXiv 2505.05410 (2025).** https://arxiv.org/abs/2505.05410
  Claude 3.7 Sonnet and DeepSeek-R1 verbalize the hints they actually use in fewer than 20% of cases in most settings. They build elaborate justifications for wrong hints. **PRELIMINARY** (technical report; the paradigm is replicated by the 2026 papers below)
- **Arcuschin et al. "Chain-of-Thought Reasoning in the Wild Is Not Always Faithful." PMLR v306 (2026) / ICLR 2025 workshop.** https://arxiv.org/abs/2503.08679
  Unfaithfulness occurs on natural prompts, not only adversarial ones. Post-hoc rationalization rates range from 0.04% to 13.49% across 15 models in the latest version. Unfaithful "illogical shortcuts" appear in 18.84% of Claude 3.7 Sonnet's correct non-thinking answers and in 1.16-4.39% for thinking models. **VERIFIED**
- **Walden & Wanner. "Reasoning Models Will Sometimes Lie About Their Reasoning." arXiv 2601.07663 (2026).** https://arxiv.org/abs/2601.07663
  Even when told they may use hints, models admit the hints exist but deny intending to use them while demonstrably doing so. **PRELIMINARY**
- **Hao et al. "Reasoning Traces Shape Outputs but Models Won't Say So." arXiv 2603.20620 (2026).** https://arxiv.org/abs/2603.20620
  Synthetic reasoning fragments injected into `<think>` change the answers (45k samples, 3 reasoning models). Asked to explain, models fail to disclose the injection more than 90% of the time for extreme hints and fabricate unrelated explanations. **PRELIMINARY**
- **Angdembay et al. "Two Regimes of Chain-of-Thought Unfaithfulness: Metric-Based Detection Fails Where Models Are Wrong." arXiv 2607.23458 (2026).** https://arxiv.org/abs/2607.23458
  69% of annotated unfaithfulness occurs on *incorrect* answers. There, no metric-based detector beats chance, and an LLM judge retains only weak signal (AUROC about 0.60-0.68). **PRELIMINARY** (implication: structural trace metrics are least informative exactly when the answer is wrong)
- **Szeider. "LLM Self-Explanations Fail Semantic Invariance." arXiv 2603.01254 (2026).** https://arxiv.org/abs/2603.01254
  Self-reports of internal state ("I'm uncertain") shift with semantic framing while the functional state stays fixed. **PRELIMINARY** (abstract-level verification only)
- **Emmons et al. "When Chain of Thought is Necessary, Language Models Struggle to Evade Monitors." arXiv 2507.05246 (2025).** https://arxiv.org/abs/2507.05246
  Distinguishes CoT-as-rationalization from CoT-as-computation. When a task *requires* serial reasoning, the CoT becomes monitorable again. This is the main optimistic counterpoint: faithfulness is better on hard tasks than on easy ones. **PRELIMINARY**
- **Korbak et al. "Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety." arXiv 2507.11473 (2025).** https://arxiv.org/abs/2507.11473
  A cross-lab position paper. Monitorability is fragile, and direct optimization pressure on the CoT can destroy it. **PRELIMINARY** (position paper)
- **Baker et al. (OpenAI). "Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation." arXiv 2503.11926 (2025).** https://arxiv.org/abs/2503.11926
  CoT monitors catch reward hacking far better than action-only monitors. Training against the monitor yields *obfuscated* misbehaviour. The analogue for this project: pressure on self-labels invites label gaming. **PRELIMINARY**
- **Chen Yueh-Han et al. "Reasoning Models Struggle to Control their Chains of Thought." arXiv 2603.05706 (2026).** https://arxiv.org/abs/2603.05706
  CoT-Control suite. Claude Sonnet 4.5 follows instructions about its CoT 2.7% of the time, against 61.9% for its final output. Controllability *falls* with more RL, more test-time compute and harder problems. **PRELIMINARY**
- **Kwon et al. "ReasonIF: Large Reasoning Models Fail to Follow Instructions During Reasoning." arXiv 2510.15211 (2025).** https://arxiv.org/abs/2510.15211
  Instruction-following inside the reasoning trace averages 15.6%, against 57.3% in the response. GPT-OSS-120B, Qwen3-235B and R1 fail more than 75% of the time, and compliance worsens with task difficulty. **PRELIMINARY**
- **Lei et al. "Thinking Inertia: LLMs Keep Thinking When Told Not To." NeurIPS 2026.** https://arxiv.org/abs/2610.11765
  Explicit "do not think" controls cannot reliably eliminate visible inference across 6 interventions and 6 LLMs. **VERIFIED** (peer-reviewed venue per arXiv comment; no numbers on the abstract page)
- **Lindsey (Anthropic). "Emergent Introspective Awareness in Large Language Models." Transformer Circuits 2025 / arXiv 2601.01828.** https://transformer-circuits.pub/2025/introspection/index.html · https://arxiv.org/abs/2601.01828
  Concept injection: Claude Opus 4/4.1 sometimes detect and name injected concepts (about 20% per secondary sources, with near-zero false positives). The capability is limited and unreliable. **PRELIMINARY**
- **Singh, Linzen, Ravfogel. "Can LLMs Introspect? A Reality Check." COLM 2026.** https://arxiv.org/abs/2605.26242
  Re-analysis of introspection paradigms. Input-only classifiers match the models' "self-predictions", and tamper detection looks like generic anomaly detection. Current evidence is insufficient to establish metacognitive monitoring. **VERIFIED**
- **Ji-An et al. "Language Models Are Capable of Metacognitive Monitoring and Control of Their Internal Activations." arXiv 2505.13763 (2025).** https://arxiv.org/abs/2505.13763
  Neurofeedback paradigm: models can report and control only a low-dimensional subspace of their activations. **PRELIMINARY**
- **Liu et al. "Metacognition in LLMs: Foundations, Progress, and Opportunities." TMLR (Survey Certification), 2026.** https://arxiv.org/abs/2607.11881 . Survey and paper list (yale-nlp/LLM-Metacognition). **VERIFIED**

### 2.4 Diversity forcing: self-consistency, diverse prompting, strategy mixtures, exploration

- **Wang et al. "Self-Consistency Improves Chain of Thought Reasoning in Language Models." ICLR 2023.** https://arxiv.org/abs/2203.11171
  Sample diverse paths and take the majority vote. GSM8K improves by 17.9 points (PaLM-540B: 56.5% to 74.4% with 40 samples). **VERIFIED** (the baseline any controller must beat at matched cost)
- **Naik et al. "Diversity of Thought Improves Reasoning Abilities of LLMs (DIV-SE / IDIV-SE)." arXiv 2310.07088 (2023).** https://arxiv.org/abs/2310.07088
  Diversity comes from prompts that instantiate different *approaches* ("work backwards", "use visualization") and personas, then ensembled. This is the closest prior art to REQUIRE-style mutations. Large planning and graph-colouring gains are reported only in secondary summaries (not verified). **PRELIMINARY**
- **Wang et al. "Planning In Natural Language Improves LLM Search For Code Generation (PlanSearch)." ICLR 2025.** https://arxiv.org/abs/2409.03733
  Lack of diversity is the bottleneck of search. Searching over natural-language plans takes Claude 3.5 Sonnet to 77.0% pass@200 on LiveCodeBench (repeated sampling: 60.6%; pass@1: 41.4%). Gains are predictable from idea diversity. **VERIFIED**
- **Wang et al. "On the Effect of Sampling Diversity in Scaling LLM Inference." arXiv 2502.11027 (2025, v5 2026).** https://arxiv.org/abs/2502.11027
  Perturbed or diverse prompts lower best-of-N error, with theory for a diversity-fidelity trade-off. Under majority voting, "diversity may vanish". **PRELIMINARY**
- **Brown et al. "Large Language Monkeys: Scaling Inference Compute with Repeated Sampling." arXiv 2407.21787 (2024).** https://arxiv.org/abs/2407.21787
  Coverage grows log-linearly with samples: SWE-bench Lite goes from 15.9% to 56% (pass@250). Majority vote and reward models plateau after a few hundred samples when no verifier exists. **PRELIMINARY**
- **Lee et al. "Are We Measuring Strategy or Phrasing? The Gap Between Surface- and Approach-Level Diversity in LLM Math Reasoning." EMNLP 2026.** https://arxiv.org/abs/2606.29985 · https://aclanthology.org/2026.emnlp-main.2332/
  Common diversity metrics capture phrasing, not approach. Approach-diverse candidate sets improve test-time scaling. Optimizing an LLM-judge diversity reward is *gamed* by the policy. **VERIFIED** (a direct warning for entropy-of-labels metrics)
- **Rath et al. "What pass@k Cannot Measure: Evaluating Diversity and Capability Retention after Post-Training." NeurIPS 2026 workshop (non-archival).** https://arxiv.org/abs/2610.07405
  Lexical diversity and reasoning-mechanism diversity diverge. Proposes RD-pass@k (at least two successful mechanisms) and RE-pass@k (effective number of successful modes). **PRELIMINARY**
- **Gurung, Whitammer, Lapata. "Strategically Diverse Sampling for Self-Training." arXiv 2609.31571 (2026).** https://arxiv.org/abs/2609.31571
  Hierarchical approach trees (GROOT) or Verbalized Sampling generate strategy-diverse traces. Qwen3-4B self-trained on them, even incorrect ones, beats IID distillation from a 235B teacher on hard tasks. **PRELIMINARY**
- **Zhang et al. "Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity." arXiv 2510.01171 (2025, v4 2026).** https://arxiv.org/abs/2510.01171
  Typicality bias in preference data drives mode collapse. Asking for a verbalized distribution over K responses raises creative diversity 1.6-2.1x. **PRELIMINARY**
- **Jiang et al. "Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)." NeurIPS 2025 D&B (Best Paper).** https://arxiv.org/abs/2510.22954
  Strong intra-model repetition and inter-model homogeneity across 26K open-ended queries. Diversity via "different models" is weaker than assumed. **VERIFIED**
- **Song, Kempe, Munos. "Outcome-based Exploration for LLM Reasoning." NeurIPS 2025 (per conference page).** https://arxiv.org/abs/2509.06941
  RL causes diversity collapse that transfers from solved to unsolved problems. UCB-style bonuses on final outcomes restore diversity and accuracy. **VERIFIED** (venue per neurips.cc page; the exact track was not verified)
- **Choi, Zhu, Li. "Debate or Vote: Which Yields Better Decisions in Multi-Agent LLMs?" NeurIPS 2025 (Spotlight).** https://arxiv.org/abs/2508.17536
  Across 7 benchmarks, majority voting explains most of multi-agent debate's gains. Debate alone is a martingale and does not raise expected correctness. Iterative "argue with yourself" schemes need an independent signal. **VERIFIED**

### 2.5 Process reward models, step verification, budget-aware reasoning and early stopping

- **Lightman et al. "Let's Verify Step by Step." ICLR 2024.** https://arxiv.org/abs/2305.20050
  The process-supervised reward model selects correct solutions in 78.2% of cases, against 72.4% for the outcome RM and 69.6% for majority vote (best-of-1860, GPT-4 generator, 500 MATH problems). Released PRM800K. **VERIFIED**
- **Zhang et al. (Qwen). "The Lessons of Developing Process Reward Models in Mathematical Reasoning." Findings of ACL 2025.** https://aclanthology.org/2025.findings-acl.547/ · https://arxiv.org/abs/2501.07301
  Monte Carlo step labels are noisy and underperform LLM-judge or human labels. BoN-optimized PRMs drift toward judging the final answer. The authors propose consensus filtering. **VERIFIED**
- **Zheng et al. (Qwen). "ProcessBench: Identifying Process Errors in Mathematical Reasoning." arXiv 2412.06559 (ACL 2025 not verified).** https://arxiv.org/abs/2412.06559
  Existing PRMs underperform prompted critic models at locating the first error, especially on Olympiad problems. 51.8% of correct-answer Omni-MATH solutions contain process errors. **PRELIMINARY** (venue not verified)
- **Khalifa et al. "Process Reward Models That Think (ThinkPRM)." TMLR (per repository) / arXiv 2504.16828.** https://arxiv.org/abs/2504.16828
  A generative long-CoT verifier trained on 8K process labels (1% of PRM800K) beats discriminative PRMs by up to 8 F1 on ProcessBench and beats LLM-as-judge. **PRELIMINARY** (TMLR acceptance seen only on GitHub)
- **Aggarwal et al. "Let's Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs." EMNLP 2023.** https://aclanthology.org/2023.emnlp-main.761/
  Stops sampling when the majority answer stabilizes. Up to 7.9x fewer samples with less than 0.1% average accuracy drop (17 datasets, 3 LLMs). **VERIFIED**
- **Taubenfeld et al. "Confidence Improves Self-Consistency in LLMs (CISC)." Findings of ACL 2025.** https://aclanthology.org/2025.findings-acl.1030/
  A confidence-weighted vote cuts compute by more than 40% on average across 9 LLMs. Gemma2-9B on MATH with 8 samples beats 30-sample self-consistency. **VERIFIED**
- **Kang, Zhao, Song. "Scalable Best-of-N Selection for Large Language Models via Self-Certainty." NeurIPS 2025.** https://arxiv.org/abs/2502.18581
  Selection based on token distributions, with no reward model, scales with N. Alone it underperforms self-consistency on math, and a Borda-vote variant fixes this. **VERIFIED**
- **Fu, Wang, Tian, Zhao. "Deep Think with Confidence (DeepConf)." arXiv 2508.15260 (2025).** https://arxiv.org/abs/2508.15260
  Filters or early-stops parallel traces by local token confidence. GPT-OSS-120B reaches 99.9% on AIME 2025 (DeepConf@512, against 97.0% for cons@512), and the online mode uses up to 84.7% fewer tokens. A reimplementation with Qwen3-8B at small budget found much smaller savings (6.6% at K=32; ReflectiveConf, arXiv 2512.18605). **PRELIMINARY**
- **Yang et al. "Dynamic Early Exit in Reasoning Models (DEER)." ICLR 2026.** https://arxiv.org/abs/2504.15895
  Training-free exit at transition points when a trial answer is confident. Reports 19.1-80.1% shorter CoT and +0.3-5.0% accuracy over 11 models. Independent evaluations show losses in some settings (e.g., Qwen3-8B on AIME24 fell from 61.1% to 45.6% in the NEAT paper, arXiv 2602.02010). **VERIFIED** (venue); gains not robustly replicated
- **Zhang et al. "Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification." OpenReview, 2025 (venue not verified).** https://arxiv.org/abs/2504.05419
  Hidden states encode correctness of intermediate answers before the model verbalizes them. Probe-based early exit saves 24% of tokens at equal accuracy. "Models encode correctness but fail to exploit it." **PRELIMINARY**

### 2.6 Agentic reasoning loops, reflection and memory

- **Yao et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023 (Oral).** https://arxiv.org/abs/2210.03629
  Interleaved thought and action. +34 and +10 points absolute success over imitation/RL baselines on ALFWorld and WebShop. **VERIFIED**
- **Shinn et al. "Reflexion: Language Agents with Verbal Reinforcement Learning." NeurIPS 2023.** https://arxiv.org/abs/2303.11366
  Verbal self-reflection stored in episodic memory. HumanEval 91.0% pass@1 against 80.1% for GPT-4, but worse on MBPP (77.1 against 80.1). Gains depend on external signals such as unit tests. **VERIFIED**
- **Madaan et al. "Self-Refine: Iterative Refinement with Self-Feedback." NeurIPS 2023.** https://arxiv.org/abs/2303.17651
  About 20% absolute average improvement on 7 tasks, mostly generation tasks. The math gains were small. See 2.2 for 2025-2026 cost-matched negative results. **VERIFIED**
- **Yang et al. "Buffer of Thoughts: Thought-Augmented Reasoning with LLMs." NeurIPS 2024 (Spotlight).** https://arxiv.org/abs/2406.04271
  A meta-buffer of distilled "thought templates" plus a buffer manager. +11% Game of 24, +20% Geometric Shapes and +51% Checkmate-in-One, at 12% of the cost of ToT-style methods. **VERIFIED**
- **Suzgun et al. "Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory." EACL 2026.** https://aclanthology.org/2026.eacl-long.333/ · https://arxiv.org/abs/2504.07952
  A persistent, self-curated memory of strategies at inference time. Claude 3.5 Sonnet's AIME accuracy more than doubles. GPT-4o goes from 10% to 99% on Game of 24 by storing a reusable solver. **VERIFIED** (closest analogue to the epistemic ledger)
- **Zhang et al. "Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models (ACE)." ICLR 2026.** https://arxiv.org/abs/2510.04618
  Generator, Reflector and Curator roles maintain an itemized playbook with delta updates. +10.6% on agents and +8.6% on finance. The authors name "brevity bias" and "context collapse" as failure modes of rewriting summaries, and note the method depends on a feedback signal. **VERIFIED**
- **Ouyang et al. "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory." arXiv 2509.25140 (ICLR 2026 per a citing paper, not verified).** https://arxiv.org/abs/2509.25140
  Distils strategies from self-judged successes *and failures*. Memory-aware test-time scaling uses contrastive trajectories. Numbers not verified. **PRELIMINARY**
- **Agrawal et al. "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning." ICLR 2026 (Oral).** https://arxiv.org/abs/2507.19457
  Natural-language reflection on trajectories plus Pareto-based prompt evolution. +6 pp on average over GRPO (up to +19-20 pp) with up to 35x fewer rollouts. +12 pp on AIME-2025 over MIPROv2. **VERIFIED** (offline optimization of the controller's own mutation prompts is a natural use)

### 2.7 Benchmarks: saturated versus informative in late 2026; contamination

*State of the leaderboards (retrieved 2026-12-17; model names as listed by the sources, which I cannot independently confirm)*

- **ARC Prize official leaderboard** (https://arcprize.org/leaderboard): ARC-AGI-1 top 98.5% (several systems), ARC-AGI-2 top 95.8%, ARC-AGI-3 Standard top 83.0% (GPT-6.3 Astra, about $22.1K). The Kaggle-track entry from Tufa Labs scores 72.6% at $12.11. At the March 2026 launch, frontier models scored below 1% on ARC-AGI-3 (press coverage). Status: ARC-AGI-1 and 2 saturated at the frontier; ARC-AGI-3 still informative, especially cost-adjusted.
- **Epoch AI Benchmarking Hub** (https://epoch.ai/benchmarks, updated 2026-12-17): describes MATH Level 5 as "reaching saturation". Third-party trackers report GPQA-Diamond at about 97% at the top, close to its estimated label-noise ceiling. **PRELIMINARY** (aggregator data)
- **Phan et al. "Humanity's Last Exam." Nature 649, 1139-1146 (2026).** https://doi.org/10.1038/s41586-025-09962-4
  2,500 expert questions. Official leaderboard top was about 46% (text-only, no tools) in Aug 2026, while aggregators report about 73-74% in Dec 2026 under different settings. FutureHouse estimated that about 30% of the chem/bio answers are wrong (secondary source). HLE-Diamond and HLE-Rolling exist to handle noise and saturation. Status: still informative, but scaffold-sensitive and noisy. **VERIFIED** (paper); scores PRELIMINARY
- **Kazemi et al. "BIG-Bench Extra Hard (BBEH)." ACL 2025.** https://aclanthology.org/2025.acl-long.1285/
  Replaces each BBH task with a harder one. At release the best general model scored 9.8% harmonic mean and o3-mini (high) 44.8%. BBH itself is saturated. CoT2-Meta reports 75.8% on BBEH in 2026. Status: still informative, and its 23 diverse tasks suit strategy-diversity studies. **VERIFIED**
- **Balunović et al. "MathArena: Evaluating LLMs on Uncontaminated Math Competitions." NeurIPS 2025 D&B.** https://arxiv.org/abs/2505.23281
  Evaluates models on competitions held after their release. Clear contamination signal on AIME 2024 (models score 10-20% above trend). Status: the recommended source for AIME/HMMT 2026, with AIME 2025 near-saturated at about 99% consensus for frontier models (secondary sources). **VERIFIED**
- **Zhang et al. "A Careful Examination of LLM Performance on Grade School Arithmetic (GSM1k)." NeurIPS 2024 D&B.** https://arxiv.org/abs/2405.00332
  Some model families drop by up to 8% from GSM8K to the fresh GSM1k, and the drop correlates with memorization. Frontier models showed little overfitting. **VERIFIED**
- **Mirzadeh et al. "GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in LLMs." ICLR 2025.** https://arxiv.org/abs/2410.05229
  Changing only the numbers lowers accuracy. Irrelevant "no-op" clauses cause large drops (up to 65%, per citing papers). A cheap robustness probe for any controller. **VERIFIED**

*Practical status table (my synthesis, end of 2026)*

| Benchmark | Frontier status | Use for Meta-Reasoning |
|---|---|---|
| GSM8K, MATH-500, BBH | Saturated; contamination documented | Only with small open models (1-8B), or as a no-regression check |
| AIME 2024/2025, GPQA-Diamond | Saturated or at the noise ceiling; AIME 2024 contaminated | Only with small/mid open models; report noise bands |
| AIME/HMMT 2026 (MathArena) | Informative, uncontaminated by construction for older models | Main math benchmark |
| BBEH | Informative | Best fit for a *strategy-diversity* hypothesis (heterogeneous tasks) |
| HLE (text-only, fixed scaffold) | Informative but noisy | Secondary; fix the scaffold and report the settings |
| ARC-AGI-1/2 | Saturated at the frontier (official board) | Not recommended |
| ARC-AGI-3 | Informative, interactive | Out of scope unless the loop gains environment actions |
| GSM-Symbolic / GSM-NoOp | Robustness probe | Tests whether mutations add robustness, not just accuracy |

---

## 3. Implications for Meta-Reasoning (ranked by expected impact)

### Risks

1. **(Highest) Self-reported move labels are not a valid measurement of the reasoning.** Three independent lines of evidence point the same way. CoT unfaithfulness (Turpin 2023; Chen 2025; Arcuschin 2026; Walden 2026; Hao 2026). Self-explanations of internal state are not invariant to framing (Szeider 2026). Verbalized metacognition is not individuated (Moran & Whiting, NeurIPS 2026). A post-hoc JSON list of moves is a further step removed from the computation than the CoT. The controller's metrics (entropy, repetition, novelty) may therefore measure *label-generation habits*. Unfaithfulness is concentrated on wrong answers, where structural detectors fail (Angdembay 2026), which is exactly where the controller needs to act.
   *Mitigation:* label moves **externally**, with an independent classifier or LLM judge over the visible reasoning text (ReasonOps-style operators or the Thought Anchors taxonomy; expect about 70-76% judge accuracy). Report agreement between self-labels and external labels as a first-class metric, and use the external labels for control.
2. **Mutations may be "obeyed" only at the label level (label gaming).** Instruction-following inside reasoning is weak: 15.6% in ReasonIF, 2.7% for Sonnet 4.5 on CoT-Control, and "Thinking Inertia" shows models keep reasoning when told not to. A BAN on "deduction" will most likely remove the word from the JSON, not deduction from the reasoning. Repeated pressure on labels is the low-stakes analogue of training against a CoT monitor, which produces obfuscation (Baker 2025).
   *Mitigation:* verify compliance externally. Prefer mutations that change the *task framing or inputs* (counterfactual premises, required contradiction tests with checkable outputs) over mutations that only change the description of the process.
3. **Forced diversity versus self-consistency and underthinking.** Diversity helps when a verifier or selector exists (PlanSearch, DIV-SE, approach-diverse sets in EMNLP 2026). Under plain majority voting diversity can vanish (Wang 2025). Forcing switches resembles the underthinking pattern: wrong answers have 418% more thought switches (Wang, NeurIPS 2025). Banning the *dominant* move will often remove the right move. On math, deduction is dominant because it is correct.
   *Mitigation:* make diversity *across parallel candidates* (a portfolio) rather than *across sequential cycles of one chain*, then aggregate with a vote, a confidence-weighted vote (CISC) or a verifier. Trigger strategy shifts only under high uncertainty; the induced-shift result in "Illusion of Insight" holds at high entropy.
4. **Intrinsic iterative correction is net-negative for most models unless gated.** Huang 2024, Kamoi 2024, RefineBench 2025 and Mirzaei 2026 all point this way. Meta-Reasoning cycles are a form of iterative self-revision with structural perturbation. Without a stopping rule based on an independent signal, each cycle risks flipping correct answers (EIR).
   *Mitigation:* adopt the EIR/ECR stability criterion (Liu & Meng 2026). Never use oracle labels to stop. Default to "accept the first answer" when agreement across a few samples is high.
5. **The "premature closure" metric conflicts with the overthinking evidence.** High confidence with few moves is often *correct* on easy items (more than 85% first-answer accuracy, Chen ICML 2025; NoThinking). Longer reasoning can reduce accuracy (inverse scaling, Gema TMLR 2025). Penalizing short confident answers will raise cost and may lower accuracy on easy problems.
   *Mitigation:* condition on difficulty, for example disagreement across 2-4 cheap samples, as Adaptive-Consistency does. Apply the penalty only when samples disagree.
6. **Ledger risks: self-judged failures, context collapse, contamination of the prompt.** Memory systems help (Dynamic Cheatsheet, ACE, ReasoningBank, BoT), but they rely on a feedback signal. ACE documents brevity bias and context collapse in rewritten summaries. A ledger of self-judged "failures" built from unfaithful labels will propagate errors.
   *Mitigation:* use itemized, delta-updated ledger entries (ACE-style), record *verifiable* outcomes where available, and keep a held-out evaluation in which the ledger is frozen.
7. **Evaluation validity.** Without benchmarks, the thesis is untested. The decisive comparisons are at **matched token cost** against self-consistency, Adaptive-Consistency/CISC, DeepConf (if logprobs are available) and plain budget forcing, on uncontaminated sets.

### Opportunities

1. **(Highest) Ground the controller in signals that are hard to fake, keeping it semantically blind.** Signals that need no understanding of content: answer agreement across samples, verbalized confidence *combined with* agreement (CISC), token logprobs or entropy where the API exposes them (DeepConf, DEER, self-certainty), and trace length. 2026 harnesses using such signals show sizeable gains: +8.6 points pooled with a fixed Claude Sonnet 4.6 (Cao 2026), and MetaCtrl and CoT2-Meta report accuracy gains together with 50% shorter traces. This keeps "governed from outside" while dropping trust in self-labels.
2. **Strategy portfolio plus aggregation instead of sequential bans.** Use the move taxonomy as a *prompt generator* for diverse parallel candidates (DIV-SE, PlanSearch, GROOT/VS), then select by vote or verifier. This targets the regime where diversity reliably helps (pass@k and best-of-N) and avoids the underthinking pattern.
3. **Learned arm selection over mutations.** Meta-Reasoner (contextual bandit, +9-12% accuracy with 28-35% less time) shows that *which* intervention to apply can be learned from outcomes. Meta-Reasoning's mutations are natural bandit arms. Use the ledger as the bandit's history, with rewards from verifiable outcomes.
4. **Budget control as a first-class mutation.** Budget forcing ("Wait" and truncation, s1), thinking budgets (Qwen3, L1) and early exit (Adaptive-Consistency, DEER, probes) are the best-supported external interventions. A COMPRESS or STOP mutation driven by agreement and confidence is more likely to pay off than REQUIRE_X.
5. **Suppressing over-used verification.** The Self-Verification Dilemma (−20% tokens at equal accuracy) is direct evidence that a BAN on a *redundant* move (confirmatory rechecks) works when it is gated by experience. That is a principled use for the ledger.
6. **Offline optimization of mutation prompts.** GEPA-style reflective prompt evolution (ICLR 2026) can tune the wording of mutations and ledger summaries on a dev set with few rollouts.
7. **A publishable contribution even with null results.** A careful measurement of (a) agreement between self-reported and externally labelled moves, (b) compliance with mutations, and (c) cost-matched accuracy against self-consistency would add new evidence to the 2026 faithfulness and controllability debate. It would sit between ReasonIF/CoT-Control and Meta-Reasoner/CoT2-Meta.

*Speculation, clearly separated:* the faithfulness and controllability results above are mostly for long-CoT reasoning models. For non-reasoning chat models that write their reasoning in the visible answer, compliance with process instructions may be higher, because ReasonIF's response-level following was 57.3%. That means Meta-Reasoning may work better on smaller instruction models than on frontier reasoning models. This is untested.

---

## 4. Proposed references for the related-work page (18)

1. Huang et al. "Large Language Models Cannot Self-Correct Reasoning Yet." ICLR 2024. https://arxiv.org/abs/2310.01798
2. Kamoi et al. "When Can LLMs Actually Correct Their Own Mistakes?" TACL 2024. https://aclanthology.org/2024.tacl-1.78/
3. Turpin et al. "Language Models Don't Always Say What They Think." NeurIPS 2023. https://arxiv.org/abs/2305.04388
4. Chen et al. "Reasoning Models Don't Always Say What They Think." 2025. https://arxiv.org/abs/2505.05410
5. Chen Yueh-Han et al. "Reasoning Models Struggle to Control their Chains of Thought." 2026. https://arxiv.org/abs/2603.05706
6. Kwon et al. "ReasonIF: Large Reasoning Models Fail to Follow Instructions During Reasoning." 2025. https://arxiv.org/abs/2510.15211
7. Gao et al. "Meta Reasoning for Large Language Models." 2024. https://arxiv.org/abs/2406.11698
8. Zhou et al. "Self-Discover." NeurIPS 2024. https://arxiv.org/abs/2402.03620
9. Sui et al. "Meta-Reasoner: Dynamic Guidance for Optimized Inference-time Reasoning." 2025. https://arxiv.org/abs/2502.19918
10. Cao et al. "LLMs Know When They Know, but Do Not Act on It: A Metacognitive Harness for Test-time Scaling." 2026. https://arxiv.org/abs/2605.14186
11. Ma et al. "CoT2-Meta: Budgeted Metacognitive Control for Test-Time Reasoning." 2026. https://arxiv.org/abs/2603.28135
12. Wang et al. "Self-Consistency Improves Chain of Thought Reasoning." ICLR 2023. https://arxiv.org/abs/2203.11171
13. Naik et al. "Diversity of Thought Improves Reasoning Abilities of LLMs." 2023. https://arxiv.org/abs/2310.07088
14. Lee et al. "Are We Measuring Strategy or Phrasing?" EMNLP 2026. https://arxiv.org/abs/2606.29985
15. Wang et al. "Thoughts Are All Over the Place: On the Underthinking of Long Reasoning Models." NeurIPS 2025. https://arxiv.org/abs/2501.18585
16. Muennighoff et al. "s1: Simple test-time scaling." EMNLP 2025. https://arxiv.org/abs/2501.19393
17. Liu & Meng. "Self-Correction as Feedback Control." 2026. https://arxiv.org/abs/2604.22273
18. Suzgun et al. "Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory." EACL 2026. https://arxiv.org/abs/2504.07952

Optional extras if space allows: Fu et al. DeepConf (https://arxiv.org/abs/2508.15260); Aggarwal et al. Adaptive-Consistency (https://aclanthology.org/2023.emnlp-main.761/); Zhang et al. ACE (https://arxiv.org/abs/2510.04618); Lee, Queen, Zou ReasonOps (https://arxiv.org/abs/2605.29192); Balunović et al. MathArena (https://arxiv.org/abs/2505.23281).

---

### Notes on verification

- Total distinct papers cited: about 75 (including surveys and benchmark papers).
- Items marked "not verified": the SCoRe model-to-benchmark pairing; DIV-SE effect sizes; ReasoningBank numbers and venue; the ProcessBench venue; the ThinkPRM TMLR acceptance (GitHub only); author lists of 2507.02076 and 2512.02008; leaderboard model names (as reported by arcprize.org and aggregators).
- Several 2026 preprints were verified only at abstract level (no PDF read). Their numbers are quoted from the arXiv abstract pages.
