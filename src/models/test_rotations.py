import copy
from types import SimpleNamespace
import torch

from . import mlp
from . import optimizers
from . import rotations
from . import transformer

def get_hadamard(d):
    H = torch.ones((1,1), dtype=torch.float64)
    while H.shape[0] < d:
        H = torch.cat((torch.cat((H,H),dim=1), torch.cat((H,-H),dim=1)), dim=0)

    return H/d**0.5

def get_transform(signs, block):
    H = torch.block_diag(*[get_hadamard(block) for _ in range(len(signs)//block)])

    return H @ torch.diag(signs.to(torch.float64))

def get_model():
    return transformer.Transformer(vocab_size=64,
                                   num_blocks=2,
                                   heads=6,
                                   d_head=8,
                                   ratio=3,
                                   backend="pytorch",
                                   pos_type="alibi",
                                   max_context=8,
                                   norm_type="rms_scalar",
                                   act=mlp.RadialReLU2(16),
                                   dropout=0,
                                   bias=False,
                                   l1_type="linear",
                                   weight_tying=True).double()

def test_hadamard():
    X = torch.randn((3,8), dtype=torch.float64)
    signs = torch.tensor([1,-1,-1,1,1,1,-1,1])
    R = get_transform(signs, 4)

    torch.testing.assert_close(rotations.hadamard(X, signs, 4), X @ R.mT)
    torch.testing.assert_close(rotations.hadamard(X, signs, 4, transpose=True), X @ R)
    torch.testing.assert_close(rotations.hadamard(rotations.hadamard(X, signs, 4), signs, 4, transpose=True), X)

    assert rotations._max_block(768) == 256
    assert rotations._max_block(128) == 128

def test_equivariant_primitives():
    X = torch.randn((2,3,8), dtype=torch.float64)
    signs = torch.tensor([1,-1,-1,1,1,1,-1,1])
    X_rotated = rotations.hadamard(X, signs, 4)

    norm = mlp.RMSNormScalar(8).double()
    norm.weight.data.fill_(0.7)
    torch.testing.assert_close(norm(X_rotated), rotations.hadamard(norm(X), signs, 4))

    act = mlp.RadialReLU2(4)
    torch.testing.assert_close(act(X_rotated), rotations.hadamard(act(X), signs, 4))
    torch.testing.assert_close(act(torch.zeros_like(X)), torch.zeros_like(X))

def test_transformer_rotation():
    torch.manual_seed(0)
    model = get_model()
    rotated = copy.deepcopy(model)
    ids = torch.randint(0, model.vocab_size, (2,8))
    labels = torch.randint(0, model.vocab_size, (2,8))

    rotations.rotate(rotated, block=16, seed=7)
    assert rotated.emb.weight is rotated.linear.weight

    logits = model(ids)
    logits_rotated = rotated(ids)
    torch.testing.assert_close(logits_rotated, logits)

    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), labels.flatten())
    loss_rotated = torch.nn.functional.cross_entropy(logits_rotated.flatten(0,1), labels.flatten())
    loss.backward()
    loss_rotated.backward()

    state = SimpleNamespace(state={parameter: {"gradient": parameter.grad.clone()} for parameter in rotated.parameters()})
    rotations.rotate(rotated, block=16, seed=7, opts=(state,), inverse=True)

    for (name, parameter), (name_rotated, parameter_rotated) in zip(model.named_parameters(), rotated.named_parameters()):
        assert name == name_rotated
        torch.testing.assert_close(parameter_rotated, parameter)
        torch.testing.assert_close(state.state[parameter_rotated]["gradient"], parameter.grad)

    rotations.rotate(rotated, block=16, seed=7)
    rotations.rebase(rotated, 0, 1, block=16, seed=7)
    torch.testing.assert_close(rotated(ids), logits)

def test_scion_row():
    torch.manual_seed(0)
    signs = torch.tensor([1,-1,-1,1,1,1,-1,1])
    parameter = torch.nn.Parameter(torch.randn((5,8), dtype=torch.float64))
    parameter_rotated = torch.nn.Parameter(rotations.hadamard(parameter.detach(), signs, 4))
    opt = optimizers.ScionRow([parameter], lr=0.03, momentum=0.2, weight_decay=0.01)
    opt_rotated = optimizers.ScionRow([parameter_rotated], lr=0.03, momentum=0.2, weight_decay=0.01)

    for step in range(2):
        gradient = torch.randn_like(parameter)
        parameter.grad = gradient
        parameter_rotated.grad = rotations.hadamard(gradient, signs, 4)
        opt.step()
        opt_rotated.step()

        if step == 0:
            torch.testing.assert_close(opt.state[parameter]["d"], 0.2*gradient)
        torch.testing.assert_close(parameter_rotated, rotations.hadamard(parameter, signs, 4))
        torch.testing.assert_close(opt_rotated.state[parameter_rotated]["d"], rotations.hadamard(opt.state[parameter]["d"], signs, 4))
