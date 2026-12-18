# Measuring a full training step

1. Start independent processes for the compact layer and AdamW. Record commit,
   device, driver, PyTorch, dtype, seeds and all optimizer settings.
2. Use the same starting dense checkpoint, split, sample order, model dimensions,
   batch, context and token budget. Record the compact conversion loss before training.
3. Record startup and first-step peaks separately. After warmup, synchronize the
   device, reset peak statistics, run complete forward, backward and update steps,
   then synchronize again. Report maximum allocated and reserved bytes separately,
   tokens per second, and any CPU offload. Include dense layers and optimizer state.
4. Report validation loss curves at matched token counts over at least three seeds.
   Compare time to a predeclared validation target. Report runs that never reach it.
5. For multiple devices report the largest per-device peak and the sum of per-device
   peaks separately. For RL include generation, KV cache, reference and reward models.

Peak bits per parameter = 8 x peak allocated bytes / total model parameters.
Memory reduction factor = baseline peak / compact peak under the same conditions.
Never substitute a packed layer size for the measured peak.
