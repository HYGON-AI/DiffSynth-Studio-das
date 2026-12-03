# MiniMax-H3 HCU launcher

Run the scripts from the repository root. They call the upstream
`examples/minimax_h3/model_training/train.py` entry directly.

Set `DIFFSYNTH_MODEL_BASE_PATH` to the absolute model root in the container
before running either script. The LoRA training stage sets `--fa_cache_layers 50`.
Full fine-tuning uses the default of 20 layers and enables fused CPUAdam
automatically on eligible DeepSpeed ZeRO-3 runs with CPU optimizer offload and
DeepSpeed 0.18.4. To disable FA replay, set `--fa_cache_layers 0` in the training
stage. Both scripts use DiffSynth's default five-update linear learning-rate warm-up.

The launcher keeps model download and local model-root settings as normal
DiffSynth configuration. No environment lock, patch manager, or HCU-specific
runtime switch is required.
