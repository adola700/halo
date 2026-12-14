# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@adola700`
- Branch of the public fork that holds the final code: `ft-inkling-self-acting`

## What changed and why

thinkingmachines/Inkling-2-Mini is a 24-layer looped MoE where 5 of every 6 layers use Sliding-Window Attention (window 1,024), causing severe context rot and wasted prefill when multi-turn agents let dead ends accumulate until emergency auto-compaction (~83.5% full). We add four KV-cache-optimal self-acting context tools (collapse_tail, fork_subtask, pin_ledger, reopen_or_grep) under projects/self_acting_inkling/ and post-train Inkling-2-Mini using White Circle Halo 1.3.0 in two stages: (1) Calibrated Decision-Turn SFT v3 (sft.py, 765 exact-prefix rows built via moonshotai/kimi-k3.1-pro hindsight trajectory surgery on OpenRouter, train_on_last_assistant_only: true, eval loss 0.5037, 89.2% token acc), followed by (2) Branched Counterfactual Offline DAPO GRPO v1 (grpo/offline.py, 76 contrastive groups = 366 completions, kl_beta: 0.02, best_completion_emphasis: 1.35, final KL 0.0009). Both LoRA stages compose bit-exactly (r=32, alpha=64, max_abs_diff = 5.82e-11) and merge directly into the native 20 GB NVFP4 release via scripts/after_training/merge_peft_adapters.py --streaming.

## Result

Headline (1× NVIDIA B200, `thinkingmachines/Inkling-2-Mini` NVFP4, `vllm-0.34.0rc1.dev1133`, Code @ 32K T=0.2 seed=42 + Math @ 8K T=0.4 5 seeds): Pooled Disjoint Dev pass rate rises from `64.0%` (`Base + Auto`) to `73.0%` (`GRPO v1 + Self-Acting`, `+9.0 pts`, paired 10k bootstrap `p = 0.0057`, `11W/2L`), and beats the same-weights `GRPO v1 + Auto` control (`65.0%`) by `+8.0 pts` (`p = 0.0037`, `9W/1L`).

- Dev Code (25 disjoint SWE-smith repos @ 32K): `56.0%` vs `48.0%` Base+Auto, `44.0%` NVIDIA NOOA, `52.0%` Base Self-Acting 0-shot, `52.0%` SFT v3 Self-Acting; median peak `12,548` vs `20,616` (`-39.1%`), uncached prefill `15,527` vs `26,111` (`-40.5%`, `23W/2L`), turns `17.5` vs `21.7`, 1st fold `26.9%` vs `83.5%`, KV prefix hit `90.6%` vs `90.2%`, mean wall time `45.8s` vs `98.6s` (`-53.5%`) and `45.8s` vs `70.0s` (`-34.5%`) vs same-weights control.
- Dev Math (15 disjoint AIME 2018–2023 × 5 = 75 @ 8K): `78.7%` vs `69.3%` Base+Auto, `65.3%` NVIDIA NOOA, `70.7%` same-weights control; mean wall time `51.9s` vs `62.3s` (`-16.7%`); median peak context increased `1,756` to `2,531` due to tool schema & ledger pins.
- Full 100-episode Dev suite end-to-end wall clock (identical 1× B200): `549.5s` vs `701.8s` (`-21.7%`).
- Untouched Locked Test (`GRPO v1 + Self-Acting`, 2× B200): AIME 2025 `86.7%` (`150` evals), AIME 2026 `89.3%` (`150` evals), BigCodeBench-Hard `100.0%` (`30/30`), OOD QASPER `50.0%` (`24` papers, zero Docs training), SWE-bench_Verified `25.0%` (`4` Py3.14-compat); side-by-side pace to `360/374` episodes `580.0s` vs `721.0s` (`-19.6%` faster).

## How to reproduce

```bash
bash projects/self_acting_inkling/eval_model.sh akhilaaa3/inkling2-mini-proactive proactive_self_acting
```

Needs 1× NVIDIA B200 (~11 minutes total including NVFP4 streaming merge and full 100-episode Disjoint Dev evaluation). Public checkpoint: `https://huggingface.co/akhilaaa3/inkling2-mini-proactive`. Public dataset: `https://huggingface.co/datasets/akhilaaa3/self-acting-context-inkling-data`. Public writeup: `https://huggingface.co/spaces/akhilaaa3/self-acting-context-inkling`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (`https://huggingface.co/thinkingmachines/Inkling-2-Mini`)
- White Circle Halo 1.3.0 (`https://github.com/whitecircle/halo`)
- NVIDIA Context-Folding / NOOA middle-folding concept (implemented as baseline; improved via KV-prefix-preserving tail folding, copy-on-write forking, and Offline GRPO timing optimization)
- `SWE-bench/SWE-smith-py`, `SWE-bench/SWE-bench_Verified`, `bigcode/bigcodebench-hard`, `MathArena/aime_2025`, `MathArena/aime_2026`, `allenai/qasper`
- `moonshotai/kimi-k3.1-pro` via OpenRouter for hindsight trajectory surgery

## Limits

GRPO v1 was trained on 76 contrastive groups (366 completions), with scaling to 500-1000 groups remaining future work. On Locked Test, simultaneous Base + Auto reached 360/374 before the pre-submission GPU cutoff, running 19.6% slower (721s vs 580s). Full 4-arm paired statistical comparisons (p=0.0057 vs Base+Auto, p=0.0037 vs GRPOv1+Auto control) come from the strictly disjoint Dev suite.

Python 3.14 inside the vLLM image natively ran 4 of 7 historical SWE-bench_Verified repos (16 supplemented unseen-repo tasks encountered an env key mismatch and were excluded). On 8K Math, median peak context rises from 1756 to 2531 tokens due to tool schemas and pin_ledger entries, while pass rate improves +9.4 pts (69.3% -> 78.7%) and mean wall time drops -16.7% (62.3s -> 51.9s).

## Acknowledgment

- Rules read and accepted by: `@adola700`, `2026-12-14`
