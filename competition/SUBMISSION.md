# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@adola700`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `google/gemma-4-E4B-it` with Halo Full-BF16 SFT followed by 3 iterations of Halo Offline GRPO (`unslopper/`) into **Unslopper-GRPO** (`akhilaaa3/unslopper-grpo`) — an LLM meant for humans to understand and unslop AI text, steered by 7 explicit dials (`coverage`, `audience`, `format`, `tone`, `cut`, `hype`, `preserve`). Removing lexical slop (`w_clean=0.0`) and low-perplexity (`w_ppl=0.0`) from the RL reward keeps our 1,500-ngram anti-slop table and base-LM perplexity strictly held out, preventing blacklist gaming while optimizing coverage calibration, quadratic-gated information density, format compliance with bleed guards, anti-lazy-copy paraphrasing, and hard precision/pin/repetition-loop vetoes. Cleaning slogan-claims from SFT and RL prompts fixed the failure mode where `coverage=100%` forced models to retain hype filler.

## Result

Headline metric (`unslopper verifiable reward`, scalar `[-1, 1]`): **`0.5531 ± 0.0130` (Base `google/gemma-4-E4B-it`) → `0.6239 ± 0.0192` (`akhilaaa3/unslopper-grpo`, `+0.0708`, >5σ)**.

Conditions: 1× H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, BF16 SDPA, `enable_thinking=False`, `T=0.3`, `top_p=0.95`, `max_new_tokens=768`, 3 repeats (seeds `42, 43, 44`), 160 `eval_main` + 160 `eval_counterfactual` items per seed, frozen `Qwen/Qwen3-8B` two-pass verifier + `Qwen/Qwen3-4B-Base` PPL canary.

- `eval_main` overall reward: `0.5531` → `0.6239`
- `eval_main` in-family reward: `0.5614` → `0.6742`
- `eval_main` held-out OOD reward (`DeepSeek-R1`): `0.5464` → `0.5838`
- Coverage MAE (lower is better): `0.1786` → `0.1172`
- Recall floor at `coverage=100%` (trade-off): `0.8661` → `0.8307`
- Claim precision: `1.0000` → `0.9996`
- Pin survival rate (%): `96.47` → `96.84`
- Held-out table antislop per 1k words (lower is better, `w_clean=0`): `50.30` → `26.69`
- Held-out structural slop per 1k words (lower is better): `2.17` → `0.48`
- Compression ratio (×): `2.71` → `3.90`
- Goldilocks base-LM PPL rate (%, `w_ppl=0`): `54.17` → `66.25`
- Hard veto rate (%, lower is better): `3.75` → `1.87`
- Counterfactual coverage Spearman r: `0.2696` → `0.8664`
- Counterfactual audience delta FKGL (minor trade-off): `3.8733` → `3.7863`
- Counterfactual format compliance: `0.9542` → `0.9917`
- Late-2026 frontier OOD reward (`136` `DeepSeek-V4.1` + `Kimi-K3.1`): `0.6617` → `0.7646`
- Hard CS weak-student `Qwen3-1.7B` bits per 100w: `25.42` → `33.48`

## How to reproduce

```bash
python3 unslopper/eval_unslopper.py --model_path akhilaaa3/unslopper-grpo --eval_data akhilaaa3/unslopper-ft-gemma-data --seeds 42,43,44 --output_dir /tmp/unslopper_eval --report_to=none
```

Needs 1× H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (zero tokens, zero extra pip installs), ~18 minutes for all 3 seeds (replace `--model_path` with `google/gemma-4-E4B-it` for the baseline).

## What it builds on

- WhiteCircle Halo (`https://github.com/whitecircle/halo`)
- Base model `google/gemma-4-E4B-it` (`https://huggingface.co/google/gemma-4-E4B-it`)
- Frozen verifier `Qwen/Qwen3-8B` (`https://huggingface.co/Qwen/Qwen3-8B`) and PPL canary `Qwen/Qwen3-4B-Base` (`https://huggingface.co/Qwen/Qwen3-4B-Base`)

## Limits

Blind side-by-side Turing judging against untouched pre-2022 humans still spots rewrites 25/25 because upstream slopifiers erase human typos and original formatting while leaving mild OOD polish (even deep-thinking Gemini 4 Neon was caught 25/25 while beating humans 21–1 on clarity). Recall at `coverage=100%` dipped modestly (`0.8661 → 0.8307`) under `3.90×` compression. A subset of `v3` SFT prompts drew from legacy pre-2022 essays/lecture transcripts (`paul_graham`, `mit_ocw` CC-BY-NC-SA); we audited and documented a 100% commercial-OK pure-human replacement pipeline (`v5_pure_human/`) in `akhilaaa3/unslopper-ft-gemma-data`.

## Acknowledgment

- Rules read and accepted by: `@adola700, 2026-12-14`
