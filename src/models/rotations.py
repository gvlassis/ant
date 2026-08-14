import torch
from math import sqrt

ROTATIONS = ["none", "hadamard"]

def validate(model, block):
    if block < 1 or block & (block-1):
        raise ValueError(f"rotation_size must be a positive power of two, got {block}")

    for transformer_block in model.blocks:
        if transformer_block.d_hidden % block != 0:
            raise ValueError(f"rotation_size ({block}) must divide d_hidden ({transformer_block.d_hidden})")

def _max_block(d):
    # Largest power-of-two block that tiles the dimension.
    return d & -d

# Applies blockdiag(H*diag(signs)) along dim. H is the normalized Sylvester Hadamard.
def hadamard(X, signs, block, dim=-1, transpose=False):
    dim = dim % X.ndim
    d = X.shape[dim]
    if signs.numel() != d:
        raise ValueError(f"Expected {d} Hadamard signs, got {signs.numel()}")
    if d % block != 0:
        raise ValueError(f"Dimension {d} must be divisible by Hadamard block size {block}")

    dtype = X.dtype
    Y = X.movedim(dim,-1)
    if dtype in (torch.float16, torch.bfloat16):
        Y = Y.float()
    signs = signs.to(device=Y.device, dtype=Y.dtype)

    if not transpose:
        Y = signs*Y

    Y = Y.unflatten(-1, (d//block, block))
    width = 1
    while width < block:
        shape = Y.shape
        Y = Y.reshape(*shape[:-1], block//(2*width), 2, width)
        A = Y[...,:,0,:]
        B = Y[...,:,1,:]
        Y = torch.cat((A+B,A-B), dim=-1).flatten(-2,-1)
        width *= 2
    Y = Y.flatten(-2,-1)/sqrt(block)

    if transpose:
        Y = signs*Y

    return Y.movedim(-1,dim).to(dtype)

def _get_signs(d, seed, epoch, key, device):
    generator = torch.Generator(device="cpu")
    derived_seed = (seed + 1_000_003*epoch + 97_409*key) % (2**63-1)
    generator.manual_seed(derived_seed)
    signs = 2*torch.randint(0, 2, (d,), generator=generator, dtype=torch.int8)-1

    return signs.to(device)

def _get_tensors(parameter, opts):
    tensors = [parameter]
    seen = {id(parameter)}

    for opt in opts:
        state = opt.state.get(parameter, {})
        for value in state.values():
            if torch.is_tensor(value) and value.shape == parameter.shape and id(value) not in seen:
                tensors.append(value)
                seen.add(id(value))

    return tensors

def _transform(parameter, out_basis, in_basis, opts, inverse):
    for tensor in _get_tensors(parameter, opts):
        Y = tensor
        if out_basis is not None:
            signs, block = out_basis
            Y = hadamard(Y, signs, block, dim=0, transpose=inverse)
        if in_basis is not None:
            signs, block = in_basis
            Y = hadamard(Y, signs, block, dim=1, transpose=inverse)
        tensor.copy_(Y)

@torch.no_grad()
def rotate(model, block=16, seed=0, epoch=0, opts=(), inverse=False):
    validate(model, block)
    device = model.emb.weight.device

    residual = (_get_signs(model.d, seed, epoch, 0, device), _max_block(model.d))
    _transform(model.emb.weight, None, residual, opts, inverse)
    if model.linear.weight is not model.emb.weight:
        _transform(model.linear.weight, None, residual, opts, inverse)

    for i, transformer_block in enumerate(model.blocks):
        qk_K = _get_signs(model.groups*model.d_head, seed, epoch, 3*i+1, device)
        qk_Q = qk_K.view(model.groups,model.d_head).repeat_interleave(model.ratio,dim=0).flatten()
        qk_K = (qk_K, _max_block(model.d_head))
        qk_Q = (qk_Q, _max_block(model.d_head))

        v_KV = _get_signs(model.groups*model.d_head, seed, epoch, 3*i+2, device)
        v_Q = v_KV.view(model.groups,model.d_head).repeat_interleave(model.ratio,dim=0).flatten()
        v_KV = (v_KV, _max_block(model.d_head))
        v_Q = (v_Q, _max_block(model.d_head))

        hidden = (_get_signs(transformer_block.d_hidden, seed, epoch, 3*i+3, device), block)

        _transform(transformer_block.mhsa.lq.weight, qk_Q, residual, opts, inverse)
        _transform(transformer_block.mhsa.lk.weight, qk_K, residual, opts, inverse)
        _transform(transformer_block.mhsa.lv.weight, v_KV, residual, opts, inverse)
        _transform(transformer_block.mhsa.lo.weight, residual, v_Q, opts, inverse)
        _transform(transformer_block.mlp.l1.weight, hidden, residual, opts, inverse)
        _transform(transformer_block.mlp.l2.weight, residual, hidden, opts, inverse)

@torch.no_grad()
def rebase(model, old_epoch, new_epoch, block=16, seed=0, opts=()):
    rotate(model, block, seed, old_epoch, opts, inverse=True)
    rotate(model, block, seed, new_epoch, opts)
