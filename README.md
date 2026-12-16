# scar-inheritance

**Failure-Locus Inheritance (FLI):** a sparse, deterministically gated, fading map of failure addresses carried across full plastic-subspace weight resets—transferring zero weights, zero raw examples, zero answers, and zero runtime action rules.

> **Prior-art disambiguation:** The "scar" term has been used in LLM agent systems ([*Lamarckian Scars*](https://doi.org/10.5281/zenodo.20842692); [Liu, `arXiv:2607.11226`](https://arxiv.org/abs/2607.11226)) for MCTS-compiled, cryptographically signed **runtime action constraints** that block unsafe tool calls. **Failure-Locus Inheritance** is a different object: it transfers **lossy failure addresses** ($\mathcal{C} = \mathcal{K} \times \mathcal{Z}$) to a freshly reset neural learner to guide data sampling, capacity allocation, and inference routing.

## What This Improves in LLMs

Iterative SFT and RLVR eventually rot post-training weights into entropy collapse and primacy bias, but resetting the adapter back to the base checkpoint throws away everything you learned about where the model breaks. Scar Inheritance bridges the reset with zero weight transfer and zero data replay: it passes a tiny, decaying, verifier-gated map of failure coordinates to the fresh run so new weights spend compute on real failure boundaries instead of stepping on the same rakes.

**Where it helps:**
- **Iterative RLVR / GRPO (code, math, SQL, JSON/schema):** Shed collapsed LoRA/policy weights back to a high-entropy base while carrying forward only verified failure loci.
- **Fine-grained failure allocation vs. coarse domains:** Sits between coarse domain reweighting ([DoReMi](https://arxiv.org/abs/2305.10429)) and ephemeral per-prompt mining ([OHEM](https://arxiv.org/abs/1604.03540)), transferring pressure to *unseen* inputs in the same structural failure valley.
- **Continual adapter shedding under shift:** Replay-free, PII-free lineage memory when production adapters are periodically discarded and retrained from a frozen base.
- **Post-exploit recovery:** Once a verifier is hardened against a reward shortcut, shedding wipes the hacked weights while the map pins the fresh run onto the exact region where the exploit formed.

**Where it does NOT help (honest boundaries):**
- Single-shot pretraining of massive base models (you cannot periodically shed a 70B base).
- Subjective chat / creative writing with no deterministic failure oracle (noisy LLM-as-a-judge scores write phantom scars).
- Missing world knowledge or new facts (use RAG or external fact tables like [`wtable-lm`](https://weights-as-code.pages.dev/)).
- Unstructured stochastic noise, sampling variance, or floating-point rounding drift.

## The 4-Part Loop

Loosely inspired by periodic structural remodeling in biological regeneration ([Lobo et al., 2014](https://doi.org/10.1098/rsif.2013.0918)), the algorithm is purely mechanical:

```text
Deterministic Gate -> Hybrid Address Map (K x Z) -> Subspace Shed -> Weighted Regrowth + Integer Fade
```

1. **Gate:** Record a failure only when an exact, non-neural verifier flags a repeatable error via integer hysteresis (e.g., `fail_count >= 3` and `fail_rate >= 15%`). Never gate on neural logprobs, confidence, or same-model LLM-judge likelihood scores (which can transmit covert traits via [Subliminal RL](https://arxiv.org/abs/2610.41301)).
2. **Map ($\mathcal{C} = \mathcal{K} \times \mathcal{Z}$):** Store a lossy, fixed-budget ($\le S_{\max}$) table keyed by a deterministic symbolic address $k(x) \in \mathcal{K}$ (e.g., script, structural n-gram, rule class) paired with a coarse quantized context bucket $z(x) \in \mathcal{Z}$ (e.g., blur, noise, layout density). A pure frozen embedding suffers quotient-space collapse on minimal pairs; $\mathcal{K}$ separates them cleanly.
3. **Shed:** Discard the plastic subspace $\psi_t$ completely (full small network, or LoRA adapter over a frozen base $\theta_{\text{base}}$) and reinitialize fresh $\psi_{t+1}^{(0)}$ with a **fresh random seed** (`arXiv:2511.01023`) and **fresh optimizer state on the shed subspace** (AdamW/SGD momentum retains pre-cut perturbations; [`arXiv:2608.20442`](https://arxiv.org/abs/2608.20442)). Only the map survives—never parent weights and never parent-generated outputs—narrowing the [Subliminal Learning](https://arxiv.org/abs/2507.14805) channel to the map's byte-bounded information content (data selection alone can still transmit weak traits; [`arXiv:2611.10397`](https://arxiv.org/abs/2611.10397), [`arXiv:2610.27943`](https://arxiv.org/abs/2610.27943)).
4. **Regrow + Fade:** Weight the fresh run's data sampling (and optional small-net capacity) toward active loci, capped per batch. Decay scores via deterministic integer floor-division $s_{t+1} = \lfloor p \cdot s_t / q \rfloor$ so resolved or unimproved loci fade to zero and return capacity.

## What This Is Not

| Method | Unit of Action | Cross-Generation State | How FLI Differs |
| :--- | :--- | :--- | :--- |
| **[Lamarckian Scars](https://doi.org/10.5281/zenodo.20842692) / [`2607.11226`](https://arxiv.org/abs/2607.11226)** | Execution-layer tool-call blocker | Signed runtime constraint patches | FLI transfers training/routing *addresses* to a reset learner, not runtime action rules. |
| **[JTT](https://arxiv.org/abs/2107.09044)** | Per-example error upweighting | Exact training-example error set (1 retrain) | FLI runs multi-generation cyclic shedding with lossy $\mathcal{K} \times \mathcal{Z}$ addresses, deterministic hysteresis, and integer decay + cap. |
| **[DoReMi](https://arxiv.org/abs/2305.10429)** | Coarse domain mixture weights | Static domain weights | FLI tracks fine-grained $\mathcal{K} \times \mathcal{Z}$ failure valleys and decays resolved loci across resets. |
| **[OHEM](https://arxiv.org/abs/1604.03540) / [EL2N](https://arxiv.org/abs/2107.07075)** | Per-example loss / difficulty | Ephemeral or raw sample list | FLI uses lossy structural addresses (bytes, not raw replay) that generalize to unseen inputs. |
| **[ReDo](https://arxiv.org/abs/2302.12902) / [Continual Backprop](https://doi.org/10.1038/s41586-024-07711-7) / [CPR](https://arxiv.org/abs/2607.24996)** | Dormant / low-utility neurons | Living network weights | FLI sheds the entire plastic subspace (escaping high-activation shortcuts) while carrying failure addresses. |
| **[`wtable-lm`](https://weights-as-code.pages.dev/)** | External factual lookup table | Verbatim subject + hidden key -> answer | Fact table stores *answers*; FLI stores *weakness addresses* with zero answers. |

## Kill Conditions

If any of these hold, stop and log the negative result rather than tuning around it:
1. **Random/shuffled parity:** Random or shuffled maps match the real map at matched cumulative FLOPs (explicitly counting discarded shed generations).
2. **Baseline parity:** Coarse domain reweighting (DoReMi), per-example selection (JTT / OHEM / memory-matched replay), or partial resets (ReDo / CPR) match FLI at matched compute and memory.
3. **No granularity optimum:** Lossy address granularity in $\mathcal{K}$ shows no advantage over exact-hash replay or coarse domains.
4. **Motivating-example swap (Step 1):** If frozen text and vision embedders already separate our Devanagari and Indian-numeric minimal pairs cleanly, swap the motivating collapse pair before building Step 2.

## Step 1: Run It Now

Before writing any training loop, verify whether frozen multilingual text and CLIP vision embedders actually collapse high-consequence minimal pairs (`दिन`/`दीन`, `कल`/`काल`, `पता`/`पत्ता`, `1,25,000`/`1,250`, `10,000`/`1,00,000`) relative to matched same-script controls.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip freeze > requirements.lock
python 01_minimal_pair_check.py --skip-bge
```

Remove `--skip-bge` if you have RAM/VRAM for `BAAI/bge-m3`. Outputs per-pair cosine similarities, subword tokenizer overlap (`tok_jaccard`), rendered crops (`results/crops/`), and a PASS/KILL gate readout to `results/01_minimal_pair_check.json`.

See [`EXPERIMENT_CARD.md`](EXPERIMENT_CARD.md) for the full Phase 1 protocol, 12-condition baseline matrix, and accounting rules.

## Verified References

- **Prior "Scar" Systems:** Tengjiao Liu, [*Lamarckian Scars*](https://doi.org/10.5281/zenodo.20842692) (Jun 2026); Tengjiao Liu, [*Heterogeneous Agent Cohorts with Runtime Constraint Memory*](https://arxiv.org/abs/2607.11226) (`arXiv:2607.11226`, Jul 2026).
- **Data Mixture, Failure Slices & Selection:** Liu et al., [*Just Train Twice (JTT)*](https://arxiv.org/abs/2107.09044) (ICML 2021); Xie et al., [*DoReMi*](https://arxiv.org/abs/2305.10429) (NeurIPS 2023); Shrivastava et al., [*OHEM*](https://arxiv.org/abs/1604.03540) (CVPR 2016); Paul et al., [*EL2N / Data Diet*](https://arxiv.org/abs/2107.07075) (NeurIPS 2021); Eyuboglu et al., [*Domino Slice Discovery*](https://arxiv.org/abs/2203.14960) (ICLR 2022); Nam et al., [*Learning from Failure*](https://arxiv.org/abs/2007.02561) (NeurIPS 2020); Jiang et al., [*Prioritized Level Replay*](https://arxiv.org/abs/2010.03934) (ICML 2021).
- **Plasticity & Weight Resetting:** Dohare et al., [*Loss of plasticity in deep continual learning*](https://doi.org/10.1038/s41586-024-07711-7) (*Nature* 2024); Sokar et al., [*ReDo*](https://arxiv.org/abs/2302.12902) (ICML 2023); McCutcheon et al., [*Calibrated Partial Resets*](https://arxiv.org/abs/2607.24996) (`arXiv:2607.24996`, Jul 2026); Ash & Adams, [*Shrink-and-Perturb*](https://arxiv.org/abs/1910.08475) (NeurIPS 2020); Furlanello et al., [*Born-Again Neural Networks*](https://arxiv.org/abs/1805.04770) (ICML 2018).
- **Subliminal Transfer, Poisoning & Lineage Hygiene:** Cloud et al., [*Subliminal Learning*](https://arxiv.org/abs/2507.14805) (`arXiv:2507.14805`, Jul 2025); [*Seed-Induced Uniqueness*](https://arxiv.org/abs/2511.01023) (`arXiv:2511.01023`, Nov 2025); [*Subliminal Effects via Log-Linearity*](https://arxiv.org/abs/2602.04863) (`arXiv:2602.04863`, Feb 2026); Blank et al., [*Subliminal Learning Is Steering Vector Distillation*](https://arxiv.org/abs/2606.00995) (`arXiv:2606.00995`, May 2026); Xu, [*Stored in Optimizer State, Valued by Later Training*](https://arxiv.org/abs/2608.20442) (`arXiv:2608.20442`, Aug 2026); [*Iterated Subliminal Trait Transfer in Lineages*](https://arxiv.org/abs/2609.25721) (`arXiv:2609.25721`, Sep 2026); Fenoglio et al., [*Distributed Subliminal Learning*](https://arxiv.org/abs/2610.05378) (`arXiv:2610.05378`, Oct 2026); [*Near-Duplicate Image Selection*](https://arxiv.org/abs/2610.27943) (`arXiv:2610.27943`, Oct 2026); Kim & Choi, [*Subliminal Reinforcement Learning*](https://arxiv.org/abs/2610.41301) (`arXiv:2610.41301`, Dec 2026); Masud & Shefa, [*Audit at the Precision You Deploy*](https://arxiv.org/abs/2611.00665) (`arXiv:2611.00665`, Oct 2026); Kim & Choi, [*A Balloon Effect*](https://arxiv.org/abs/2611.02509) (`arXiv:2611.02509`, Nov 2026); Clarke et al., [*Homeopathic Learning*](https://arxiv.org/abs/2611.10110) (`arXiv:2611.10110`, Nov 2026); Feng et al., [*Regularization Amplifies Subliminal Learning*](https://arxiv.org/abs/2611.10397) (`arXiv:2611.10397`, Nov 2026); [*What Do Imperfect Verifiers Teach Models?*](https://arxiv.org/abs/2612.10167) (`arXiv:2612.10167`, Dec 2026).
- **Adjacent Weight-Space, Looped & Morphogenetic Work:** Youngseong Kim, [*wtable-lm*](https://www.preprints.org/manuscript/202611.3172) ([site](https://weights-as-code.pages.dev/), [code](https://github.com/Kim-Ai-gpu/wtable-lm), Nov 2026); Takehi et al., [*Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (MIT CSAIL, Nov 2026); Hu et al., [*Exploring Weight-Space Programming*](https://arxiv.org/html/2611.09382v1) (`arXiv:2611.09382`, Nov 2026); Fan et al., [*Language Models Can Rewrite Their Own Weights*](https://arxiv.org/abs/2611.21885) (`arXiv:2611.21885`, Nov 2026); Bae et al., [*Mixture-of-Recursions*](https://arxiv.org/abs/2507.10524) (`arXiv:2507.10524`, 2025); Jin, Deng & Wang, [*Transformers Stop Thinking Too Early, and a Tiny LoRA Fixes It*](https://arxiv.org/abs/2609.36585) (`arXiv:2609.36585`, Sep 2026); Zhao et al., [*SwiftLoop*](https://arxiv.org/abs/2611.31481) (`arXiv:2611.31481`, Nov 2026); Zang & Thiffeault, [*Memory-Based Steering for Looped Reasoning Models*](https://arxiv.org/abs/2612.08401) (`arXiv:2612.08401`, Dec 2026); Guichard et al., [*EngramNCA*](https://arxiv.org/abs/2504.11855) (2025); Pio-Lopez et al., [*BraiNCA*](https://arxiv.org/abs/2604.01932) (ALIFE 2026); Glybovets & Medvid, [*MorphoNAS*](https://arxiv.org/abs/2507.13785) (2026).
- **Biological Inspiration (1-line motivation):** Bubenik & Pavlansky (1965), [*J. Exp. Zool.*](https://doi.org/10.1002/jez.1401590302); Goss (1983), [*Deer Antlers*](https://shop.elsevier.com/books/deer-antlers/goss/978-0-12-293080-5); Lobo, Solano, Bubenik & Levin (2014), [*J. R. Soc. Interface*](https://doi.org/10.1098/rsif.2013.0918); Levin (2024), [*Thoughtforms*](https://thoughtforms.life/trophic-memory-deer-and-a-truly-unique-scientific-object/).

## Status Log

- `01_minimal_pair_check.py` — ready to run (Step 1 gate).
- `02_exact_verifier_ablation.py` — blocked on Step 1.
