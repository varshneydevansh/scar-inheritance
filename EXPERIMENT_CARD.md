# Paper 1 Experiment Card — Failure-Locus Inheritance (`cs.LG`)

**Umbrella Name:** Scar Inheritance · **Algorithm Name:** Failure-Locus Inheritance (FLI)

## 1. Falsifiable Thesis
On tasks with iterative training and a deterministic failure oracle, transferring a sparse, deterministically gated, fading map of lossy failure addresses ($\mathcal{C} = \mathcal{K} \times \mathcal{Z}$) across full plastic-subspace weight resets improves accuracy per cumulative FLOP over coarse domain reweighting (DoReMi), per-example selection/replay (JTT, OHEM, memory-matched replay), and weight-preserving plasticity resets (ReDo, Calibrated Partial Resets)—provided the failure distribution is stable and the address granularity in $\mathcal{K}$ sits between exact-example memorization and broad domain buckets.

## 2. Related Work Distinction (Prior "Scar" Papers)
Prior work introduces cross-generation failure memory under the "scar" framing for persistent LLM agents: *Lamarckian Scars* (Liu, Jun 2026, `doi:10.5281/zenodo.20842692`) and *Heterogeneous Agent Cohorts for Safe Open-Ended Exploration with Runtime Constraint Memory* (Liu, Jul 2026, `arXiv:2607.11226`) compile execution failures via MCTS into cryptographically signed runtime constraint patches ("Scars") inherited by future cohorts as execution-layer tool-call blockers. FLI transfers a different object: **lossy structural addresses** ($\mathcal{K} \times \mathcal{Z}$) passed to a freshly reset neural learner to govern training allocation, capacity, and inference escalation—never action rules, weights, raw samples, or factual answers.

## 3. Non-Negotiable Experimental & Accounting Rules
1. **Disjoint Scar-Formation Split:** Form scars strictly on a held-out scar-formation split disjoint from the test set. The successor receives only the serialized map.
2. **Lossy Address & Byte Accounting:** Keys in $\mathcal{K}$ must be lossy by design (e.g., `(script, structural_ngram, rule_class)`, never exact input hashes). Report exact bytes per entry and total map bytes vs. replay buffers at matched memory.
3. **Cumulative FLOP Accounting:** X-axis for every learning curve is **cumulative training FLOPs explicitly including discarded shed generations**, averaged over $\ge 5$ random seeds (mean $\pm$ 95% CI).
4. **Integer-Exact Gate & Decay:** Gate uses deterministic exogenous verifier checks (`fail_count >= 3`, `fail_rate >= 15%`), integer floor-division decay $s_{t+1} = \lfloor p \cdot s_t / q \rfloor$, hard cap $S_{\max}$, and deterministic eviction tie-breaking `(lowest_score, oldest_step, lex(k, z))`. Zero neural confidence in the gate.
5. **Anti-Subliminal Hygiene (`arXiv:2507.14805`, `2608.20442`, `2611.10397`):** On every shed, use **fresh weights + fresh random seed (`2511.01023`) + fresh optimizer state on the shed subspace (`2608.20442`)**, **never regrow from parent-generated synthetic outputs** (contrasting `2610.05378`), and gate only on deterministic non-LLM verifiers (avoiding same-model likelihood-judge leakage, `2610.41301`). This **narrows** (does not completely close) cross-generation hidden-trait leakage to the map's byte-bounded information content, since data selection alone can transmit weak traits (`2611.10397` LLS, `2610.27943`). *(Phase 2 / deployment only: if exporting to 4-bit quantization, re-audit at deployment precision per `2611.00665`.)*
6. **No Vanilla PAC-Bayes:** Because the inherited map depends on prior generations' data, do not apply vanilla PAC-Bayes bounds. Prove bounded registry size ($\le S_{\max}$), hysteresis non-oscillation, and finite-horizon decay liveness; test stationary-locus assumptions empirically via intentional shift violations.

## 4. Phase 1 Baseline Matrix (12 Focused Conditions)
Run on (a) a controlled **exact-verifier synthetic task** with known failure loci and (b) a **label-noise classification task** (0%, 10%, 20% noise; explicitly documented as noisy labels, not a deterministic oracle):

1. Standard continual training (plasticity-loss baseline)
2. Shed + regrow, no map
3. Shed + regrow, **true FLI map**
4. Shed + regrow, **shuffled map**
5. Shed + regrow, **random map**
6. Shed + regrow, true map with **gate disabled** (all errors written)
7. **JTT (Just Train Twice)** exact-example error upweighting + retrain (iso-FLOPs)
8. **DoReMi-style** coarse domain reweighting (iso-FLOPs)
9. **OHEM** hard-example mining (iso-FLOPs)
10. **Error-prioritized replay** (memory-matched to FLI map bytes)
11. **ReDo** dormant-neuron resetting (iso-FLOPs)
12. **Calibrated Partial Resets (`arXiv:2607.24996`)** utility-scaled reset toward init (iso-FLOPs)

*(Expand to Continual Backprop, Shrink-and-Perturb, Born-Again Networks, EL2N, and Iso-FLOPs Static Dense/Ensemble in Phase 2 once the 12-condition core passes. Note: cite `arXiv:2611.09382` in Related Work as empirical evidence that single-checkpoint weight-space edits are fragile and path-dependent.)*

## 5. Core Scientific Sweeps & Phase 2 Extensions
- **Address Granularity Sweep:** Exact input hash vs. 1-gram / 2-gram / 3-gram symbolic key vs. Domino-style discovered failure slice (`arXiv:2203.14960`) vs. coarse domain vs. pure frozen embedding.
- **Fading & Scar-Trap Stress Test (incl. Poisoned-Locus Condition):** (a) Abruptly shift the failure locus at generation $T$ and measure recovery speed with and without decay/cap; (b) inject a small triggered-poison slice that fails the deterministic verifier inside contrastive clean data (testing non-monotonic *Homeopathic Learning* amplification, `arXiv:2611.10110`) to verify whether per-batch caps and unimproved-locus decay/quarantine contain it.
- **Phase 2 Safety Experiment — Planted-Trait Leakage:** Plant a hidden behavioral trait in Gen $t$ (`arXiv:2507.14805`, `2609.25721`) and compare trait leakage vs. failure-locus recovery across (a) Born-Again distillation, (b) training on parent-generated filtered outputs, (c) JTT/OHEM example-level selection at matched bytes, and (d) FLI (fresh seed + fresh shed-subspace optimizer state + original data reweighted by lossy $\mathcal{K} \times \mathcal{Z}$ map). Test **both** full small-net resets and LoRA-over-frozen-base (checking whether low-rank/weight-decay regularization amplifies any pre-existing dataset bias per `arXiv:2611.10397`).
- **Phase 2 Architecture Extension — Input-Keyed Loop-Budget Control (Looped Transformers):** Keep scars strictly input-keyed in $\mathcal{K} \times \mathcal{Z}$ (zero weight/steering deltas, zero neural-surprise gating; distinct from single-run latent steering in `arXiv:2612.08401`) and use them purely to set the loop budget $R(x)$ across full resets. Benchmark against learned routing/halting (Mixture-of-Recursions `2507.10524`, SwiftLoop `2611.31481`) and early-layer tiny LoRA (`2609.36585`) under **strict iso-FLOPs**: count cumulative forward+backward block passes $\sum_i R(x_i)$ across all generations (zero-sum $R(x)$ or shortened steps), match inference $\bar{R}_{\text{eval}}$ + random-locus controls, and run a 2×2 ablation (fixed vs. scar-scheduled $R(x)$ $\times$ uniform vs. scar-weighted sampling).

## 6. Execution Order & Kill Conditions
1. **Step 1 (`01_minimal_pair_check.py`, hours):** Check whether frozen multilingual text and CLIP vision embedders collapse `दिन`/`दीन`, `कल`/`काल`, `पता`/`पत्ता`, `1,25,000`/`1,250`, and `10,000`/`1,00,000`. *(Swap motivating example if no collapse.)*
2. **Step 2 (`02_exact_verifier_ablation.py`, days):** Run the 12-condition matrix + granularity sweep + fading test.
3. **Hard Kill Conditions:** Stop if (a) random/shuffled map matches true FLI map, (b) JTT, DoReMi, OHEM/replay, or ReDo/CPR match FLI at matched FLOPs and memory, or (c) address granularity shows no optimum between exact hashes and coarse domains.
