# Reproduce — latent-reasoning

Three files reproduce this thread from a cold box: this file, `BASELINE.md`, and `train_llm.py`.

## Setup
```bash
git clone -b latent-reasoning <this-repo-url> && cd <repo>
pip install -r requirements.txt
python data/prepare_mix_data.py --target_tokens 25_000_000   # one-time
```

## The comparison (recurrent-depth K sweep)
Same weights init, same data, same seed — only `--loop_steps` changes.
```bash
# K=1 control (bit-for-bit the stock kit)
python train_llm.py --config research --loop_steps 1 --seed 42 --output_dir ckpt/k1
# K=2, K=4 loop the whole stack
python train_llm.py --config research --loop_steps 2 --seed 42 --output_dir ckpt/k2
python train_llm.py --config research --loop_steps 4 --seed 42 --output_dir ckpt/k4
# loop only the last 2 layers, K=4
python train_llm.py --config research --loop_steps 4 --loop_start 2 --loop_end 4 --output_dir ckpt/k4_tail
```

## Matched-FLOPs control (the honest baseline)
K>1 adds compute. Compare each K>1 run against a K=1 model with `loop_steps × span`
extra *real* layers, so params differ but FLOPs match — that is the comparison that decides
whether recurrence beats just being deeper. See `BASELINE.md`.

## Figure
Every run ends in one loss-curve plot overlaying the K values (thread rule: no figure → not
shippable). Save under `reports/` in the thread journal, not in this code repo.
