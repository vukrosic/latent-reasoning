# Baseline — latent-reasoning

This fork of [llm-research-kit](https://github.com/vukrosic/llm-research-kit) @ `base-8559e43`
adds **recurrent depth**: a contiguous span of transformer blocks `[loop_start, loop_end)` is
iterated `loop_steps` times before the output head, letting the model "think" in latent space
before emitting a token.

## The single change
- `configs/llm_config.py`: `loop_steps` (K), `loop_start`, `loop_end`.
- `models/llm.py` `MinimalLLM.forward`: iterate the block span K times.

**Invariant:** `loop_steps=1` is bit-for-bit the stock kit forward pass (verified:
`K=1 == baseline True`, `K=3 differs True` on `FastResearchConfig`). So every run has an
exact control — the same weights and config with `loop_steps=1`.

## North star
Does spending test-time compute via recurrent iteration inside the forward pass (K>1) buy
lower loss / better downstream accuracy **at matched parameter count** than the K=1 control —
and does it beat simply adding real layers to match the compute? Pinned baseline = the K=1
run at each preset; the honest comparison is K>1 vs a K=1 model with `loop_steps × span`
extra real layers (equal FLOPs).

## Metric
Val loss / bits-per-byte on the kit's eval, at matched params and at matched FLOPs.
Every iteration ends in a loss-curve figure (K sweep) per the thread rule.
