# Hadamard-Native FP4 Training: Implementation Handoff

## Purpose

This document is a self-contained implementation plan for adding the following research mode to `ant`:

1. Store and train the Transformer directly in rotated coordinates.
2. Use Muon for hidden matrices and Scion for the tied embedding/LM head and scalar gains.
3. Periodically change the orthogonal bases while preserving the represented function and optimizer state.
4. Run real FP8 or NVIDIA NVFP4 forward, data-gradient, and weight-gradient GEMMs.

The original request was to identify the minimal, cleanest changes in the style of this repository. Do not add generic graph-rewriting machinery, a transform registry, custom autograd, or speculative WUSH support. Existing behavior and defaults must remain unchanged.

This plan was prepared against commit `bc39d64` on 2026-08-14. At that point the worktree was clean and there was no repository-local `AGENTS.md`.

## Scope and intended behavior

Add one Transformer-only native-rotation mode. In that mode:

- Parameters are rotated once before training.
- Embedding lookup immediately produces a rotated residual stream.
- Every subsequent operation consumes and produces tensors in its assigned rotated basis.
- Autograd naturally produces rotated activation and parameter gradients; no custom backward is needed.
- Equivariant optimizers update the rotated parameters in place.
- At a configured interval, parameters and same-shaped optimizer state are changed to new bases without changing logits.
- Transformer Engine optionally quantizes the three GEMMs associated with every eligible Linear operation: forward, data gradient, and weight gradient.

The normal model path must remain byte-for-byte equivalent in behavior when the new flags use their defaults.

## Current repository facts that matter

- Training entry point: `src/train.py`.
- Model construction and DDP/optimizer ordering: `src/models/utils_models.py`.
- Transformer, attention, ALiBi, and weight tying: `src/models/transformer.py`.
- RMSNorm and ReLU2: `src/models/mlp.py`.
- Parameter grouping and Muon/Scion recipes: `src/models/parametrizations.py`.
- DCP checkpoint state: `src/utils.py::Checkpoint`.
- `src/models/optimizers.py` is effectively empty; do not move unrelated optimizer code into it.
- The default Transformer has tied `emb.weight` and `linear.weight`.
- The default Transformer uses four blocks, six query heads, GQA ratio three, and `d_head = 8 * zeta`.
- `torch.autocast` currently controls BF16/FP16 AMP. It does not provide real NVFP4 training.
- Checkpoints already include the model, each optimizer, each scheduler, the GradScaler, and `train_batch`.
- The repository has no focused automated test suite for this feature yet.

## Mathematical conventions

PyTorch stores hidden states as row vectors. If an unrotated row activation is `x`, define its rotated representation as

```text
x' = x R^T
```

For a PyTorch Linear weight `W` with shape `d_out x d_in`, use

```text
W' = R_out W R_in^T
```

Then PyTorch's `x' @ W'.T` produces `(x @ W.T) R_out.T` as required.

The gradient with respect to `W'` transforms by exactly the same rule:

```text
G' = R_out G R_in^T
```

This is why ordinary PyTorch autograd is sufficient.

### Exact basis topology

Use the following bases:

- `B`: the residual-stream basis. Residual additions force a single shared residual basis across the whole model.
- `S_l`: the MLP hidden basis for Transformer block `l`.
- `A_g`: the Q/K basis for KV group `g`, block diagonal within an attention head.
- `C_g`: the V/attention-output basis for KV group `g`, also block diagonal within a head.

For GQA, repeat each group's basis for all query heads assigned to that KV group:

- `A_Q`: one `A_g` per query head.
- `A_K`: one `A_g` per KV group.
- `C_Q`: one `C_g` per query head.
- `C_KV`: one `C_g` per KV group.

Apply these transformations to the stored PyTorch parameters:

| Parameter | Stored transformation |
|---|---|
| tied `emb.weight` / `linear.weight` | `W B^T` |
| `blocks.l.mhsa.lq.weight` | `A_Q W B^T` |
| `blocks.l.mhsa.lk.weight` | `A_K W B^T` |
| `blocks.l.mhsa.lv.weight` | `C_KV W B^T` |
| `blocks.l.mhsa.lo.weight` | `B W C_Q^T` |
| `blocks.l.mlp.l1.weight` | `S_l W B^T` |
| `blocks.l.mlp.l2.weight` | `B W S_l^T` |

The embedding table has shape `vocab x d` in PyTorch. It therefore receives the hidden basis from the right. Because it is tied to the LM head, rotate that shared `Parameter` exactly once.

Q and the corresponding K group must use the same `A_g`, preserving QK dot products. Each V group and the query-head outputs that consume it must use the same `C_g`, preserving the weighted sum before `lo`.

ALiBi gives different heads different slopes, so do not mix heads. Only rotate coordinates within each head. Per-head QK sphere normalization is compatible because orthogonal transformations preserve norms.

## Important mathematical corrections and constraints

### The stated radial activation is not scalar ReLU2

The proposed activation was

```text
f(x) = ReLU(||x||)^2 x / ||x||
```

Because a norm is nonnegative, this simplifies to

```text
f(x) = x ||x||
```

with `f(0) = 0`. For a block of size one this is `x |x|`, not `ReLU(x)^2`. A function equivariant to the full orthogonal group, which includes reflection in one dimension, cannot equal one-sided ReLU2 at block size one.

Implement the formula exactly as stated, preferably as `x * norm` to avoid a `0/0` branch. Do not silently claim that block size one recovers ordinary ReLU2. If a different one-dimensional boundary condition is desired, that is a research decision for the user.

### Current embedding Scion is not rotation-equivariant

The current Scion recipe applies `norm_type=4` (sign LMO) to `input_params`. Elementwise sign does not commute with a dense right orthogonal transform:

```text
sign(G R^T) != sign(G) R^T
```

For the tied `vocab x d` embedding/head, use Scion's row-L2 LMO, `norm_type=7`, with normalized rows. Row norms are invariant to right orthogonal transformations, so the LMO commutes with `W -> W B^T`.

### Architectural restrictions in native mode

The minimal exact mode must select or enforce:

- `pos_type="alibi"`; no RoPE, learned feature-vector positions, or sinusoidal feature vectors.
- Scalar-affine RMSNorm; no learned coordinatewise RMS gains or LayerNorm affine vectors.
- The radial activation above; no coordinatewise ReLU2/GELU.
- `l1_type="linear"`; GLU's coordinatewise product is not generally equivariant.
- `bias=False`; rotating biases is possible but adds unnecessary parameter/state handling.
- `dropout=0`; coordinatewise dropout masks do not commute with dense rotations.
- `canon_a = canon_b = canon_c = canon_d = False`; channel-specific temporal convolutions do not commute with these rotations.
- `weight_tying=True`.
- Initially allow attention backend `pytorch` or `flash2`; ALiBi is not natively supported by the other current FlashAttention paths.
- `pre_norm=False` and `post_norm=False` training flags.
- Initially require `family="transformer"` and `parametrization="np"`.

The existing `fix_norm` output path would be compatible with a right orthogonal basis because it normalizes rows, but leave it at its existing default rather than expanding scope.

The non-`np` parametrization path currently derives optimizer scaling only for SGD and Adam in parts of `parametrizations.py`. Do not pretend Muon+Scion supports that path without a separate parametrization audit.

## Minimal CLI surface

Append the following arguments to `src/train.py`:

```text
--rotation          choices=["none", "hadamard"], default="none"
--rotation_size     int, default=16
--rotation_freq     int, default=utils.INF
--rotation_seed     int, default=0
--low_precision     choices=["none", "fp8", "nvfp4"], default="none"
```

Also add optimizer choice `muon_scion` to `OPTIMIZERS`.

Interpret `rotation != "none"` as enabling the native equivariant architecture. `rotation_freq=utils.INF` means rotate initially and never refresh. Low precision should be independently usable, although the primary experiment combines it with native rotation.

Validate early with clear errors:

- `rotation_size` is a positive power of two.
- It divides `d`, `d_head`, `d_KV`, and `d_hidden` wherever used.
- Native rotation uses the Transformer, NP parametrization, ALiBi-compatible backend, and the architectural settings above.
- Native rotation uses `muon_scion` unless explicitly allowing a known-equivariant ablation such as plain SGD.
- FP8/NVFP4 use CUDA and BF16 as the high-precision compute dtype.
- Every converted Linear's input and output feature counts satisfy Transformer Engine's divisibility requirements, normally multiples of 16.
- NVFP4 availability is checked at runtime and its hardware failure reason is shown to the user.

Do not make these options part of every model constructor in the repository. Append optional arguments to `get_model_opts` so old positional callers remain valid.

## File-by-file implementation

### 1. `src/models/mlp.py`

Add `ScalarRMSNorm`:

- Store one learned scalar `weight`, preferably shape `(1,)` so it naturally belongs to the existing `vector_params` group.
- Normalize over the full final feature dimension.
- Initialize the scalar to one.
- Preserve the input dtype at the output.
- Use a numerically sensible epsilon matching PyTorch RMSNorm behavior.

Add a `"rms_scalar"` case to `get_norm`.

Add `RadialReLU2Gate(block_size)`:

```python
class RadialReLU2Gate(torch.nn.Module):
    def __init__(self, block_size):
        super().__init__()
        self.block_size = block_size

    def forward(self, x):
        shape = x.shape
        x = x.unflatten(-1, (-1, self.block_size))
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        y = x * norm
        return y.flatten(-2).reshape(shape)
```

The exact reshape syntax may need adjustment because `unflatten` does not accept inferred `-1` in every supported PyTorch version. Assert divisibility and calculate the number of blocks explicitly. Consider computing the norm in FP32 and casting the scale back when inputs are BF16, but keep the implementation small and benchmark the effect.

Keep the existing `ReLU2` unchanged.

Update `Transformer.init` in `transformer.py` to recognize `ScalarRMSNorm.weight` as an all-ones gain, even though the class constructor should already initialize it correctly.

### 2. New `src/models/rotations.py`

Keep this module specific and small. It should contain:

1. A normalized blockwise fast Walsh-Hadamard transform.
2. Deterministic Rademacher signs for randomized Hadamard bases.
3. Helpers for applying a transform or its transpose along a selected tensor dimension.
4. Transformer-specific initial rotation and periodic re-basing.
5. Matching transformation of optimizer state.

Do not materialize dense Hadamard matrices. Reshape the selected axis into blocks and use iterative butterfly additions/subtractions, normalized by `sqrt(block_size)`.

Be explicit about the randomized transform convention. For example, if `R = H D`, then:

- applying `R` and applying `R^T = D H` require opposite sign/FWHT order;
- tests must compare both helpers against a small dense reference.

Use a private CPU `torch.Generator` and move sign tensors to the target device. Do not use Python's randomized `hash()` to derive seeds. Derive stable seeds arithmetically from:

```text
rotation_seed, rotation_epoch, basis role, block index, layer index, group/head index
```

Run parameter and optimizer-state transforms under `torch.no_grad()` and with autocast disabled. If master parameters are ever BF16, use FP32 temporaries for the re-basing operation and cast back.

#### Initial rotation

After model initialization and `.to(device)`, but before DDP wrapping and optimizer construction, apply absolute basis epoch zero using the parameter map above.

#### Periodic re-basing

For old and new absolute bases, define:

```text
Delta_out = R_out,new R_out,old^T
Delta_in  = R_in,new  R_in,old^T
W_new' = Delta_out W_old' Delta_in^T
```

Do not actually construct a canonical unrotated copy. Regenerate the old and new randomized-Hadamard descriptors from their deterministic epochs, then apply the old inverse followed by the new transform. This gives exact fresh absolute bases with constant memory and constant work per refresh.

An even smaller incremental-only transform would also preserve the function, but it changes the distribution of the absolute basis after repeated refreshes. Prefer deterministic old-to-new absolute bases because it exactly matches the stated "unrotate, then use new rotations" experiment and makes resume semantics obvious.

#### Optimizer state

Apply the same parameter transformation to every same-shaped first-moment buffer:

- Muon: `state[parameter]["momentum_buffer"]`.
- Scion: `state[parameter]["d"]`.

A small generic loop over optimizer states is acceptable if it transforms only tensor values whose shape equals the owning parameter's shape. Skip scalar counters and unrelated metadata. Parameters must be transformed once even though optimizer state is distributed across several optimizer objects.

Never rotate the tied embedding/head twice. Build the transformation map by `Parameter` identity or explicitly handle `model.emb.weight` once.

### 3. `src/models/transformer.py`

Use the native architecture values when requested by `utils_models.py`:

- `pos_type="alibi"`
- `norm_type="rms_scalar"`
- `act=mlp.RadialReLU2Gate(rotation_size)`
- all restrictions listed above

No explicit rotation operation belongs in the normal forward path. Once parameters are initialized in the chosen bases, embedding lookup and the transformed Linear weights keep activations in those bases automatically.

Add a very small low-precision forward wrapper:

- Keep the existing forward body in a private helper such as `_forward`.
- If no Transformer Engine recipe is attached, call `_forward` directly.
- Otherwise enter `transformer_engine.pytorch.autocast(recipe=...)`, call `_forward`, and exit the context before returning to the caller's backward pass.
- Do not use deprecated `fp8_autocast`.
- Do not enable Transformer Engine FP8 attention in this change; only TE Linear GEMMs are in scope.

Transformer Engine requires backward to occur outside its autocast region. A wrapper entirely inside `Transformer.forward` satisfies that rule because the context exits before `loss.backward()`.

For variable-length evaluation inputs whose flattened Linear `M` dimension is unsupported, either fall back to high-precision execution or fail clearly. Training inputs should be validated rather than silently falling back, so benchmarked runs are genuinely low precision.

### 4. `src/models/parametrizations.py`

Append `"muon_scion"` to `OPTIMIZERS`.

In the existing NP grouping:

- `input_params` already contains the tied embedding/head once.
- `vector_params` contains scalar RMS gains and the per-head QK scale.
- `hidden_params` contains the 2-D block weights.

Add the following narrow recipe:

```text
input_params  -> SCION, norm_type=7 (ROW), normalized rows
vector_params -> SCION, norm_type=8 (GAIN)
hidden_params -> SingleDeviceMuon
```

Use the same Muon and Scion shared kwargs already present in their individual branches unless a hyperparameter is deliberately exposed. Preserve the current learning-rate conventions initially:

- embedding/head Scion: current Scion embedding LR/scale convention;
- gains Scion: current Scion gain LR;
- hidden Muon: `k_hidden` and requested momentum.

Do not modify the existing `muon` or `scion` baselines. In particular, do not silently change the current sign-based Scion result; only the new native recipe uses row-L2 Scion for the tied table.

Muon's polar update is equivariant to left and right orthogonal transformations. Scion's spectral LMO is likewise suitable for hidden matrices, while the row-L2 LMO is suitable for a table transformed on the right. Linear momentum and decoupled weight decay also commute with these basis changes.

### 5. `src/models/utils_models.py`

Append the new optional arguments to `get_model_opts`.

For the target Transformer only:

1. Construct the native architecture when `rotation != "none"`.
2. Move it to the selected device.
3. Apply initial basis epoch zero.
4. If requested, convert eligible `torch.nn.Linear` modules to Transformer Engine Linear modules.
5. Wrap with DDP.
6. Construct optimizers.

This ordering ensures:

- model initialization still follows the repository's current `Transformer.init` logic;
- tied parameter identity is established before conversion;
- rotations occur before optimizer state exists;
- DDP sees the final module graph;
- optimizers receive the final `Parameter` objects.

#### Transformer Engine Linear conversion

Use NVIDIA Transformer Engine for both FP8 and NVFP4. Do not implement fake quantization by casting to `torch.float8_*`; PyTorch has no ordinary NVFP4 tensor dtype and that would not provide the requested training kernels.

Recursively replace only `torch.nn.Linear` children with `transformer_engine.pytorch.Linear`. Preserve the old `weight` and optional `bias` `Parameter` objects when installing the replacement. This is essential for tied `emb.weight is linear.weight`, initialization, names, and optimizer ownership.

Test this replacement against the exact installed Transformer Engine version. TE Linear maintains internal metadata in addition to `weight`; simply assigning a parameter is expected to work for high-precision master parameters, but parameter identity, state dict keys, and forward/backward must be verified before relying on it.

Do not use `quantized_model_init`: periodic re-basing and Muon/Scion need writable high-precision master parameters. Let TE create temporary quantized forms for GEMMs.

Do not pass `is_first_microbatch`, so TE does not cache a quantized weight across optimizer steps or basis refreshes. Verify that a refresh cannot leave a stale quantized workspace in the selected TE release.

Create recipes with keyword arguments:

```python
from transformer_engine.common.recipe import Format
from transformer_engine.common.recipe import Float8CurrentScaling
from transformer_engine.common.recipe import NVFP4BlockScaling

fp8_recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
nvfp4_recipe = NVFP4BlockScaling(disable_rht=True)
```

Current scaling is preferred over delayed scaling because periodic basis changes should not inherit stale amax history. NVFP4 enables an internal random Hadamard transform by default; disable it to avoid double rotation and to keep the native-basis experiment interpretable. Retain NVFP4's default 2-D weight scaling and stochastic rounding.

Before construction, lazily import TE and call:

- `te.is_fp8_available(return_reason=True)` for FP8;
- `te.is_nvfp4_available(return_reason=True)` for NVFP4.

Surface the returned reason on failure. Official TE documentation currently states that NVFP4 requires SM100/Blackwell or later and uses E2M1 values with hierarchical 16-element block scaling.

The repository's DDP evaluation is master-only. Do not select a delayed-scaling recipe that performs an all-rank amax collective from inside that master-only forward. `Float8CurrentScaling` and `NVFP4BlockScaling` avoid delayed amax history, but still run a DDP smoke test to ensure the selected TE release performs no unmatched collective during evaluation.

### 6. `src/train.py`

Add and validate the CLI options, then pass them to `get_model_opts`.

Keep the existing forward/backward loop. PyTorch AMP remains the high-precision envelope, normally BF16; TE autocast inside the model controls FP8/NVFP4 Linear compute.

At the end of a successful training iteration, use this exact order:

1. `scaler.step` every optimizer.
2. Existing optional post-normalization, which native mode rejects.
3. Zero gradients.
4. `scaler.update()`.
5. Step schedulers.
6. Increment `checkpoint.train_batch`.
7. If the new completed-step count is a refresh boundary, rebase parameters and optimizer state from epoch `e-1` to epoch `e`.
8. Save a checkpoint if due.

Define:

```text
rotation_epoch = train_batch // rotation_freq
```

The initial model uses epoch zero. Thus a frequency of 200 rebases after completed steps 200, 400, and so on. Rebase before checkpoint save at the boundary so model and optimizer state are always in the same basis.

Because `train_batch` is already checkpointed and bases are regenerated deterministically, no checkpoint-schema field is required. On resume, DCP overwrites the initially rotated model/optimizer state, and the next refresh epoch follows from the loaded `train_batch`.

The plain best-model `.pt` files contain rotated weights but require no rotation metadata for inference: the jointly transformed weights already represent the same function. They must, however, be loaded into the same native architecture (scalar RMS, radial activation, ALiBi) and, when TE extra state is present, the same converted module graph.

### 7. `src/utils.py`

No checkpoint schema change should be necessary.

Verify that DCP saves and loads:

- Muon's `momentum_buffer`;
- Scion's `d` buffer;
- Transformer Engine module extra state;
- all schedulers and the GradScaler as it does currently.

Only add code here if TE extra-state handling or portable `.pt` export demonstrably requires it. Avoid preemptive checkpoint abstraction.

### 8. `requirements.txt` and `README.md`

Transformer Engine should remain an optional dependency, like FlashAttention effectively is for particular backends. Do not make CPU/macOS installation fail by adding an unconditional package import at module scope.

Document an NVIDIA installation command, preferably the official stable package form appropriate for the target CUDA environment, and mention that NVIDIA recommends a matching NGC container for reliable CUDA/TE compatibility.

Add one example command, conceptually:

```bash
python ./src/train.py \
    --rotation hadamard \
    --rotation_size 16 \
    --rotation_freq 200 \
    --opt muon_scion \
    --low_precision nvfp4 \
    --dtype bfloat16 \
    ./out/hadamard_nvfp4
```

The final flags may need the repository's existing batch/context settings to satisfy TE divisibility constraints.

## WUSH or learned orthogonal transforms

Do not implement a WUSH branch in this change.

WUSH is a data-aware, closed-form, generally nonorthogonal transform combining a Hadamard backbone with a second-moment component. Its nonorthogonal part breaks the exact scalar-RMS/radial equivariance and Muon/Scion commutation used here. See:

- <https://github.com/IST-DASLab/WUSH>
- <https://arxiv.org/abs/2512.00956>

If Jiale provides an orthogonal data-aware construction, add only another basis sampler to `rotations.py`; the parameter topology, state re-basing, and training-loop hook should remain unchanged.

Do not add trainable rotations without specifying an objective. Full-precision loss is invariant to an exact change of basis, so it supplies no basis-selection signal by itself. A learned component would need a quantization-error or quantized-loss objective and is a separate feature.

## Verification plan

Add one focused test module. Do not spread one-off test code across unrelated files.

### Pure mathematical tests, runnable on CPU

1. **FWHT reference**
   - Compare transform and transpose helpers with explicitly materialized small orthogonal matrices.
   - Check norm preservation and inverse recovery.

2. **Primitive equivariance**
   - Check scalar RMSNorm: `norm(x R^T) == norm(x) R^T`.
   - Check radial activation for every supported block size.
   - Check the zero vector produces finite zeros.

3. **Linear and gradient invariance**
   - Compare unrotated and rotated forward outputs after mapping back.
   - Compare parameter gradients under the expected transformation.

4. **Whole Transformer invariance**
   - Use a tiny GQA Transformer with ALiBi, scalar RMS, radial activation, and tied weights.
   - Compare logits and cross-entropy before/after initial rotation in FP32.
   - Compare again after an epoch-zero to epoch-one refresh.

5. **Topology checks**
   - Assert `model.emb.weight is model.linear.weight` before and after TE conversion.
   - Assert the tied parameter was transformed once.
   - Assert Q/K use the same group bases and V/attention-output use matching bases.

6. **Optimizer equivariance**
   - Initialize Muon and Scion state with one step.
   - Rebase parameters and state.
   - Check that the next unrotated and rotated optimizer steps agree after mapping bases.
   - Explicitly cover Muon `momentum_buffer` and Scion `d`.

7. **Checkpoint boundary**
   - Save immediately after a refresh boundary.
   - Resume and compare the next step with an uninterrupted run.

Use tight FP64/FP32 tolerances for algebraic tests. Do not use FP4 accuracy tolerances to hide a basis-mapping bug.

### GPU integration tests

1. FP8 availability check and one forward/backward/optimizer step.
2. NVFP4 availability check on Blackwell and one full step.
3. Verify with profiler/kernel names or TE debug facilities that fprop, dgrad, and wgrad use TE low-precision kernels rather than BF16 fallback.
4. Verify unsupported shapes fail during training.
5. Verify variable-length evaluation either deliberately falls back or errors as documented.
6. Run two DDP ranks through training, master-only validation, refresh, checkpoint, and resume to detect unmatched TE collectives.
7. Assert the NVFP4 recipe has its internal RHT disabled.
8. Verify no stale quantized weight is reused after periodic re-basing.

## Suggested implementation order

1. Add scalar RMSNorm and radial activation with primitive tests.
2. Implement dense-reference-tested FWHT helpers.
3. Implement the exact Transformer parameter map and initial rotation.
4. Prove whole-model logits/loss/gradient invariance in FP32.
5. Add `muon_scion` and optimizer-state re-basing tests.
6. Add the training-loop refresh hook and resume test.
7. Add TE Linear conversion and FP8 integration.
8. Add NVFP4 recipe and Blackwell validation.
9. Add documentation and benchmark commands.

Do not debug FP4 numerics until the FP32 invariance and optimizer equivalence tests pass.

## Rough LOC estimate

These are physical LOC estimates including repository-style blank lines and short comments.

| File/change | Added LOC |
|---|---:|
| `src/models/mlp.py`: scalar RMSNorm and radial activation | 35-45 |
| `src/models/transformer.py`: native setup hooks and TE autocast wrapper | 25-40 |
| new `src/models/rotations.py`: FWHT, topology, parameter/state re-basing | 170-230 |
| `src/models/parametrizations.py`: `muon_scion` recipe | 30-40 |
| `src/models/utils_models.py`: validation, TE conversion, recipes | 65-90 |
| `src/train.py`: CLI, initial plumbing, periodic refresh hook | 30-45 |
| checkpoint/export adjustments, only if proven necessary | 5-15 |
| README/install/example command | 20-30 |
| focused correctness/integration tests | 180-250 |

Totals:

- Core implementation: approximately **360-500 LOC**.
- Tests and documentation: approximately **200-280 LOC**.
- Whole PR: approximately **560-780 LOC**.

Grouped by original idea:

- Native equivariant model and rotations: about **250-340 LOC**.
- Muon+Scion recipe: about **30-40 LOC**.
- Periodic re-basing: about **40-60 LOC**, mostly inside `rotations.py` and `train.py` and already counted above.
- FP8/NVFP4: about **90-130 LOC**.
- Tests: about **180-250 LOC**.

Once specified, an orthogonal WUSH-like sampler would likely add only **30-60 LOC**. Learning it from activation statistics or a quantized objective would be a separate **150+ LOC** feature and is excluded.

## Explicit non-goals

- No custom backward or gradient hooks.
- No dense rotation matrices in the training implementation.
- No support for non-Transformer model families in the first change.
- No non-NP parametrization support without a separate audit.
- No vector RMS gains, GLU, coordinatewise dropout, RoPE, or Canon in native mode.
- No quantized attention QK/AV kernels; only Linear GEMMs.
- No generic transform registry or graph IR.
- No nonorthogonal WUSH implementation.
- No learned rotation without a defined training signal.
- No silent low-precision fallback during benchmarked training.
- No changes to existing Muon or Scion baselines.

## Definition of done

The feature is complete when all of the following hold:

1. Default training behavior is unchanged.
2. A native FP32/BF16 model has matching logits, loss, and mapped gradients before and after initial rotation.
3. The same is true after a periodic basis refresh.
4. Muon and Scion state are rebased, and a subsequent optimizer step agrees with its unrotated reference.
5. Tied embedding/head identity survives every transformation and TE conversion.
6. Refresh-boundary checkpoint/resume matches uninterrupted training.
7. FP8 and NVFP4 runs use real TE fprop/dgrad/wgrad kernels on supported hardware.
8. NVFP4 does not apply a second internal RHT in the native experiment.
9. Unsupported architecture, shape, dtype, and hardware combinations fail early with useful messages.
10. DDP training plus master-only evaluation does not hang.

