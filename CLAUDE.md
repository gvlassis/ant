# CLAUDE.md

## What this repo is

`ant` is a PyTorch research framework for training (mostly) Transformer LMs. Entry point is
`src/train.py`; the architecture is pinned in `src/models/utils_models.py/get_model_opts()` and
`src/models/transformer.py`. Style: explicit over clever, shape comments above tensor ops
(`# (batches*)context*d`), `test_*` functions next to the code they test (`test_sdpa`,
`test_table1`, `test_rands`), no over-abstraction, Greek letters where they read well.

**Match this style.** Minimal, clean diffs. No defensive scaffolding, no config objects, no new
abstraction layers "for later".

---

# Project: Hadamard-Native FP4 Training

Status: **designed, not implemented.** Everything below is the agreed plan. Ask before deviating.

## The idea (owner's formulation)

1. Formalized recipe:
   1. Rotate input embeddings `E:d*vocab` from the left `E'=R_o E`, all linear layers `W:d_o*d_i`
      from both sides `W'=R_o W R_i^T`, LM head `P:vocab*d` from the right `P'=P R_i^T`. Two
      conditions on `R_o`/`R_i`: (a) both orthogonal, (b) the `R_i` of module `l-1` matches the
      `R_o` of module `l`.
   2. For an input `x` that would otherwise be fed to the regular pipeline, feed it instead to the
      rotated `E'`. This produces rotated hidden vectors.
   3. Recursively feed rotated `h_{l-1}` to get `h_l`. For linear layers this is the classic
      computational invariance from QuaRot/HALO. For RMSNorm it holds because we use scalar gains
      instead of vectors. For PE it holds because we use ALiBi instead of RoPE. For the activations
      it holds because we use RadialReLU2Gate `f(x_i)=ReLU(‖x_i‖)² x_i/‖x_i‖`, operating on
      slices/blocks of `x_i` (the block-equivariant version of ReLU2).
   4. Eventually use `P'` to get the normal logits, which give the loss `L`.
   5. Backpropagate **rotated** data gradients.
   6. Calculate **rotated** weight gradients.
   7. Use a commuting/equivariant optimizer to update the **rotated** weights. Adam would not work,
      but Muon+Scion do.
   8. Go back to (ii).
2. The normal Muon recipe uses Adam for the input embeddings + RMSNorm gains, which was the last
   problem in the recipe above. Scion can be used in their place.
3. In (viii), instead of always going back to (ii), once in a while (e.g. every 200 steps) unrotate
   all the weights and use new rotations/transforms. The recipe works for anything orthogonal;
   Hadamard was just the first guess. This means a learned component à la WUSH is possible too
   (WUSH is dense and not orthogonal — an orthogonal variant is being investigated).
4. Add real FP8 + NVFP4 support.

## Key structural insight

**Nothing in any `forward()` changes.** Rotating `emb` from the right and `linear` from the right
(the same tensor under `weight_tying`, so tying is preserved for free) leaves the logits identical
up to fp error, so loss/backprop/logging follow automatically. The rotation touches exactly two
things: **the weights** (offline, at init + every `rot_freq` steps) and **the optimizer state that
lives in the same basis**.

Consequence: rotations are never applied to activations inside the forward pass, so **no fast
Hadamard kernel is needed**. A materialized `d*d` matmul every ~200 steps is free. Do not add
`fast_hadamard_transform` as a dependency.

Second consequence worth knowing: rotating at init is a *distributional no-op* (iid Gaussian init
is rotation-invariant). All the value is in item (3), the periodic re-rotation — that is what stops
outliers from accumulating in whatever basis the model happens to be in. `--rot_freq` is the
load-bearing knob, not the init rotation. The init rotation is kept anyway so the code path is
uniform and exercised every run.

---

## 0) Config the recipe forces

All in the `transformer` branch of `get_model_opts()`:

| setting | value | why |
|---|---|---|
| `pos_type` | `"alibi"` | RoPE's 2×2 blocks don't commute with `R_qk` |
| `norm_type` | `"rms_scalar"` (new) | vector gains are per-channel; `"rms_const"` already works if a learned gain isn't wanted |
| `act` | `mlp.RadialReLU2(act_block)` (new) | block-equivariant |
| `l1_type` | `"linear"` | GLU's `z1 * act(g)` is elementwise → not equivariant |
| `canon_a..d` | `False` | depthwise conv has per-channel kernels (a kernel *shared across a block* would be equivariant, if Canon is ever wanted back) |
| `dropout` | `0` | elementwise mask breaks exactness (already the default) |
| `heads`, `d_head` | powers of 2 | Sylvester Hadamard. Current `heads=6, d_head0=8, ratio=3` gives `d=768` ✗ — use `heads=8, ratio=2` so `d`, `d_KV`, `d_hidden=4d` are all powers of 2 |
| `act_block` | `16` | = NVFP4 scale-group size, see §4 |

## 1) New file `src/models/rotations.py`

Four matrices, because the equivariance constraints differ per dimension:

- `R` — dense `d*d`, the residual-stream basis. Right-multiplies `emb`/`linear`/`lq`/`lk`/`lv`/`l1`,
  left-multiplies `lo`/`l2`.
- `R_qk` — `d_head*d_head`, applied **blockwise per head**. Must be the *same* block for Q and K,
  which is why reusing one `d_head` matrix across all heads is not just simpler but necessary for
  GQA (heads sharing a K group must share the block).
- `R_v` — `d_head*d_head`, blockwise, left of `lv` / right of `lo`.
- `R_act` — `act_block*act_block`, blockwise on `d_hidden`, left of `l1` / right of `l2`. Its block
  size *is* `RadialReLU2.block`.

`R_qk`/`R_v`/`R_act` must be block-diagonal (not dense) because they have to commute with the head
reshape and with the per-block nonlinearity respectively.

```python
ROT_TYPES = ["hadamard", "haar"]

# Sylvester's construction, d must be a power of 2
def get_hadamard(d):
    H = torch.ones((1,1))
    while H.shape[0] < d:
        H = torch.cat((torch.cat((H,H),dim=1), torch.cat((H,-H),dim=1)), dim=0)
    return H/sqrt(d)

# Randomized Hadamard, H*diag(s) with s~{-1,+1}. Generated on the CPU so that all ranks agree.
def get_rot(d, rot_type, generator):
    if rot_type=="hadamard":
        s = torch.randint(0, 2, (d,), generator=generator)*2-1
        R = get_hadamard(d)*s
    elif rot_type=="haar":
        R = torch.linalg.qr(torch.randn((d,d), generator=generator)).Q

    return R

def get_rots(model, rot_type="hadamard", seed=0):
    generator = torch.Generator().manual_seed(seed)
    device = model.emb.weight.device

    # R (residual stream), R_qk/R_v (per head), R_act (per activation block)
    return tuple(get_rot(d, rot_type, generator).to(device) for d in (model.d, model.d_head, model.d_head, model.act.block))
```

Appliers. `x'=R x` means `W'=R_o W R_i^T`; `blocks=1` makes the dense case fall out of the same
code path:

```python
# (blocks*block)*d_i
def rot_left(tensors, R, blocks=1):
    for tensor in tensors:
        tensor.copy_((R @ tensor.unflatten(0, (blocks,-1))).flatten(0,1))

# d_o*(blocks*block)
def rot_right(tensors, R, blocks=1):
    for tensor in tensors:
        tensor.copy_((tensor.unflatten(1, (blocks,-1)) @ R.mT).flatten(1,2))

# The optimizer's momentum lives in the same basis as the weight
def get_tensors(parameter, opts):
    tensors = [parameter.data]

    for opt in opts:
        for tensor in opt.state[parameter].values():
            if torch.is_tensor(tensor) and tensor.shape==parameter.shape: tensors.append(tensor)

    return tensors

@torch.no_grad()
def rotate(model, rots, opts=[], inverse=False):
    R, R_qk, R_v, R_act = (rot.mT for rot in rots) if inverse else rots
    act_blocks = model.blocks[0].mlp.d1//model.act.block

    # vocab*d. Under weight tying, emb.weight IS linear.weight, and both roles want the same rotation
    rot_right(get_tensors(model.emb.weight, opts), R)
    if not model.weight_tying: rot_right(get_tensors(model.linear.weight, opts), R)

    for block in model.blocks:
        for l, R_o, blocks in ((block.mhsa.lq, R_qk, model.heads), (block.mhsa.lk, R_qk, model.groups), (block.mhsa.lv, R_v, model.groups), (block.mlp.l1, R_act, act_blocks)):
            tensors = get_tensors(l.weight, opts)
            rot_right(tensors, R)
            rot_left(tensors, R_o, blocks)

        for l, R_i, blocks in ((block.mhsa.lo, R_v, model.heads), (block.mlp.l2, R_act, act_blocks)):
            tensors = get_tensors(l.weight, opts)
            rot_right(tensors, R_i, blocks)
            rot_left(tensors, R)

def test_rotate(...):  # in the style of test_sdpa/test_table1
```

`test_rotate()` builds a small `Transformer` with the §0 config, saves `model(ids)`, calls
`rotate()`, and `torch.testing.assert_close`s the logits. That single test pins the whole recipe.
Nothing else needs rotating: `mhsa.scale` is a per-head scalar, the norm gains are scalars, ALiBi
has no parameters. (`pos` would need `rot_right` if `pos_type="learned"` is ever used here.)

**Rotating the optimizer state is not optional.** Muon/Scion momentum is a matrix in the old basis;
leaving it stale injects a garbage update for ~`1/(1-μ)` steps after every re-rotation. This is
also exactly why Adam cannot be used on rotated tensors: its second moment is a positive elementwise
object with no valid basis change.

## 2) `src/models/mlp.py` + `src/models/transformer.py` — the two equivariant components

```python
# RMSNorm with a scalar (instead of vector) gain, and hence rotation equivariant
class RMSNormScalar(torch.nn.Module):
    def __init__(self, d):
        super().__init__()

        self.d = d
        # Shape (1,) rather than () so that it lands in vector_params and get_stats_abs() works
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, X):
        return self.weight * torch.nn.functional.rms_norm(X, (self.d,))

# Block-equivariant ReLU2. Since ‖x‖>=0, ReLU(‖x‖)²x/‖x‖ = ‖x‖x; the RMS keeps the scale of ReLU2
class RadialReLU2(torch.nn.Module):
    def __init__(self, block=16):
        super().__init__()

        self.block = block

    # (batches*)context*d
    def forward(self, X):
        # (batches*)context*blocks*block
        X_ = X.unflatten(-1, (-1, self.block))

        Y = (X_.norm(dim=-1, keepdim=True)/sqrt(self.block))*X_

        return Y.flatten(-2,-1)
```

Two notes: the `ReLU` in `RadialReLU2Gate` is algebraically a no-op (keep the form only if a learned
radial bias is added later), and the `/sqrt(block)` is deliberate so `coordinate_check.py` and μP
stay comparable to `ReLU2` — without it the activation scale carries a `sqrt(block)`.

Wiring: `NORM_TYPES += ["rms_scalar"]` in `transformer.py` and one branch in `mlp.get_norm()`. That
is it — `act` is already threaded `get_model_opts` → `Transformer` → `Block` → `MLP2L`. With shape
`(1,)` the gain already falls through `Transformer.init()` correctly (stays at one) and `get_fan()`
treats it as `"class"` (fanin=1), which is right; optionally add `mlp.RMSNormScalar` to the
isinstance tuples in `init()` / `get_parameter_type()` for explicitness.

## 3) `src/models/parametrizations.py` — optimizers

Item (2) of the idea is right but narrower than stated: **only rotated parameters need an
equivariant optimizer.** `vector_params` (norm gains, `mhsa.scale`) are never rotated, so AdamW on
them stays fine. In the `muon` branch the only mandatory change is moving `input_params` off AdamW:

```python
    elif opt=="muon":
        import muon
        import pytorch_optimizer
        ...
        opts = [
            # Adam's second moment is elementwise and cannot be rebased; Scion's row-wise LMO commutes with R
            pytorch_optimizer.SCION(input_params, lr=1, momentum=1-momentum, weight_decay=weight_decay, weight_decouple=True, constraint=False, scale=1, norm_type=4),
            torch.optim.AdamW(vector_params, lr=3e-3, **adam_kwargs),
            muon.SingleDeviceMuon(hidden_params, lr=k_hidden, **muon_kwargs),
        ]
```

**Verify in the `pytorch_optimizer` fork** that `norm_type=4` for `input_params` is the **row/col ℓ2**
LMO (`G/‖G_row‖`, which commutes with `G → G R^T`), **not** the sign/ℓ∞ one — `sign()` is elementwise
and breaks equivariance exactly like Adam. Check `pytorch_optimizer.base.type.LMONorm`. This matters
more than usual because under weight tying that same tensor is the unembedding.

Equivariance status of the existing `OPTIMIZERS` list, for rotated params:
- Equivariant: `sgd`, `muon`, `scion` (spectral + row-norm), `shampoo` modulo its Adam grafting.
- **Not**: `adam`, `soap`, `laprop`, `lion`, `adopt`, `marsadam`, `cadam`, `kron`, `pro`, `dash`,
  `adamuon`, `normuon`, `unormuon`, `aurora`. NorMuon's per-row second moment survives the right
  rotation but not the left one.

Worth a `warnings.warn` in `parametrize()` when `rot_freq != INF` and `opt` is not in an
`EQUIVARIANT` list.

## 4) `src/train.py` — periodic re-rotation

Two args in the existing style: `--rot_type` (`choices=models.rotations.ROT_TYPES`) and `--rot_freq`
(`type=int, default=utils.INF`, like `--checkpoint_freq`).

After the `if resume: torch.distributed.checkpoint.load(...)` line:

```python
# On resume the loaded weights are already rotated. rot_freq=INF gives seed=0.
rots = models.rotations.get_rots(model, args.rot_type, (checkpoint_dict["checkpoint"].train_batch//args.rot_freq)*args.rot_freq)
if not resume: models.rotations.rotate(model, rots, opts)
```

In the loop, immediately after `train_batch += 1` and **before** the `checkpoint_freq` save (so a
checkpoint written at step 400 is stored in basis 400, which is what the resume line recomputes):

```python
    if args.rot_freq != utils.INF and (checkpoint_dict["checkpoint"].train_batch % args.rot_freq == 0):
        models.rotations.rotate(model, rots, opts, inverse=True)
        rots = models.rotations.get_rots(model, args.rot_type, checkpoint_dict["checkpoint"].train_batch)
        models.rotations.rotate(model, rots, opts)
```

Deriving the seed from `train_batch` means no new checkpoint state and no `d*d` buffers, and all DDP
ranks generate identical matrices (CPU generator → `.to(device)`). Gradients are already zeroed at
that point, so nothing stale is left in the old basis.

**Hook for the learned/WUSH transform:** a new `ROT_TYPES` entry and a new branch in `get_rot()`,
nothing else — `rotate()` does not care where the orthogonal came from. If it is fitted from data
(kurtosis / quantization error on a calibration batch), pass the batch into `get_rots()`.
On the orthogonality question: the computational invariance in (1.iii) only needs invertibility
(`R_i^{-1}` instead of `R_i^T`), but **orthogonality is what (1.iii)'s norms and (1.vii)'s optimizer
need** — `rms_norm`, `sphere_norm` (qk_norm) and `RadialReLU2` all require norm preservation, and
Muon's `msign` equivariance requires orthogonal factors. So a dense WUSH is a non-starter without
giving those up; an orthogonal-constrained WUSH (Cayley, or `expm` of a skew-symmetric
parametrization) drops straight in.

## 5) FP8 / NVFP4

`requirements.txt`: `torchao # FP8/FP4 training`. In `utils_models.py`:

```python
QUANTS = ["bf16", "fp8", "nvfp4"]

def quantize(model, quant):
    if quant=="fp8":
        import torchao.float8

        # Row-wise scaling is more robust than tensor-wise. Keep the vocab-sized emb/linear in bf16.
        torchao.float8.convert_to_float8_training(model, config=torchao.float8.Float8LinearConfig.from_recipe_name("rowwise"), module_filter_fn=lambda module, name: name.startswith("blocks"))

    elif quant=="nvfp4":
        import torchao.prototype.mx_formats
        ...
```

One line in `get_model_opts()`: `quantize(model, quant)` right after `model = model.to(device)`,
before the DDP wrap and before `parametrize()`. Add `quant="bf16"` as the **last** parameter of
`get_model_opts()` so `utils.write_heat()`'s positional call keeps working, and `--quant` to
`train.py`.

`Float8Linear`/`MXLinear` subclass `torch.nn.Linear`, so every `isinstance` check in
`parametrizations.py` and `Transformer.init()` still fires, and the master weight stays a normal
fp32 Parameter (quantization is dynamic in the forward), so Muon/Scion and `rotate()` are untouched.
`train.py` already compiles last, which is what torchao wants.

Caveat: the NVFP4-*training* symbol in `torchao.prototype.mx_formats` has been moving
(`MXLinearConfig(elem_dtype=torch.float4_e2m1fn_x2, block_size=32)` is the MXFP4 path; NVFP4 with
its `block_size=16` E4M3 scales is separate). **Check `dir(torchao.prototype.mx_formats)` for the
installed version instead of trusting a remembered name.** TransformerEngine's `fp8_autocast` is the
fallback. Requires sm89+ for FP8, sm100 for NVFP4.

This is where `act_block=16` pays off: NVFP4 groups along the reduction dim, so for `l2`
(`d*d_hidden`) the scale groups are 16-wide along `d_hidden` and `R_act` is *exactly* a per-group
Hadamard. For `l1` the reduction dim is `d`, where the dense `R` spreads outliers across all of `d`,
which is strictly better. Attention matmuls stay bf16 — flash-attn FP8 is a separate axis.

## 6) What silently breaks

- `--pre_norm`/`--post_norm` (`utils_models.weight_norm()`): normalizes `.lo`/`.l2` along `dim=0`,
  i.e. column norms over the *output* dim, which left-rotation does not preserve. Incompatible.
- `--fix_norm` is fine (row norms over `d`, preserved by right-rotation).
- `get_train_stats()` numbers become basis-dependent after the first re-rotation — that is the
  measurement wanted, not a bug.
- `--dropout > 0`, `l1_type="glu"`, `canon_*`, `pos_type="rope"`: all break equivariance (§0).

## 7) Validation

- `test_rotate()`: logit invariance under `rotate()`.
- Two-run check: `--rot_freq 200 --opt muon` vs. `--rot_freq <INF>` must give the same loss curve to
  within fp noise. Divergence means either an optimizer in the group list is not equivariant, or a
  state tensor was not rebased.
- `utils.write_heat()` already computes kurtosis, `kurtrms` and max/median ratio (MMR) of
  activations — that is the incoherence metric for free. Sweep `rot_freq` and watch whether
  MMR/kurtosis stop growing.

## Rough size

~120 new lines (`rotations.py`), ~25 (`mlp.py`), ~10 (`transformer.py` + `utils_models.py`), ~12
(`train.py`), ~5 (`parametrizations.py`), plus a README bullet.
