from functools import partial
import torch
import warnings
from . import mlp
from . import vgg
from . import resnet
from . import vit
from . import transformer
from . import ngpt
from . import parametrizations
from . import rotations

FAMILIES=["mlp", "mlp_image", "vgg", "resnet", "vit", "transformer", "ngpt"]
LOW_PRECISIONS = ["none", "fp8", "nvfp4"]

def low_precision(model, precision, nvfp4_rht=True):
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import Float8CurrentScaling, Format, NVFP4BlockScaling
    except ImportError as error:
        raise ImportError("FP8/NVFP4 training requires Transformer Engine: pip install --no-build-isolation transformer_engine[pytorch]") from error

    if precision=="fp8":
        available, reason = te.is_fp8_available(return_reason=True)
        recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    elif precision=="nvfp4":
        available, reason = te.is_nvfp4_available(return_reason=True)
        recipe = NVFP4BlockScaling(disable_rht=not nvfp4_rht)

    if not available:
        raise RuntimeError(f"{precision.upper()} is unavailable: {reason}")

    for module in model.modules():
        if type(module) is torch.nn.Linear:
            if module.in_features % 16 != 0 or module.out_features % 16 != 0:
                raise ValueError(f"Transformer Engine Linear dimensions must be divisible by 16, got {module.in_features}x{module.out_features}")

    def convert(module):
        for name, child in list(module.named_children()):
            if type(child) is torch.nn.Linear:
                linear = te.Linear(child.in_features, child.out_features, bias=child.bias is not None, params_dtype=child.weight.dtype, device=child.weight.device)
                linear.weight = child.weight
                if child.bias is not None: linear.bias = child.bias
                linear.train(child.training)
                setattr(module, name, linear)
            else:
                convert(child)

    convert(model)
    model.low_precision_autocast = partial(te.autocast, recipe=recipe)

    return model

def get_model_opts(vocab_size=32000, family="transformer", parametrization="np", zeta=16, scale_type="1/sqrt(d)", c_input=0.02, c_hidden=0.02, c_output=0.02, k_input=1e-3, k_hidden=1e-3, k_output=1e-3, opt="adam", momentum=0.9, beta2=0.95, beta3=0.98, alpha=5, gamma=0.025, eps=1e-8, weight_decay=0, max_context=1024, test_parametrization=False, warning=True, backend="pytorch", device="cuda:0", comp=False, rotation="none", rotation_size=16, rotation_seed=0, precision="none", nvfp4_rht=True):
    if rotation not in rotations.ROTATIONS:
        raise ValueError(f"Unknown rotation: {rotation}")
    if precision not in LOW_PRECISIONS:
        raise ValueError(f"Unknown low precision: {precision}")
    if rotation!="none":
        if family!="transformer": raise ValueError("Native rotation only supports family=transformer")
        if parametrization!="np": raise ValueError("Native rotation only supports parametrization=np")
        if opt!="muon_scion": raise ValueError("Native rotation requires opt=muon_scion")
        if backend not in {"pytorch", "flash2"}: raise ValueError("Native rotation with ALiBi only supports backend=pytorch or flash2")
    if precision!="none" and family!="transformer":
        raise ValueError("FP8/NVFP4 training currently only supports family=transformer")
    if precision!="none" and parametrization!="np":
        raise ValueError("FP8/NVFP4 training currently only supports parametrization=np")

    if warning and ((parametrization != "mup" and scale_type == "1/d") or (parametrization == "mup" and scale_type == "1/sqrt(d)")): warnings.warn(f"You use {scale_type} attention scaling even though the parametrization is {parametrization}", UserWarning)
    
    if family=="mlp":
        model0 = mlp.MLP3L(8, 16, 16, 1)
        model = mlp.MLP3L(8, 16*zeta, 16*zeta, 1)
        model_ = mlp.MLP3L(8, 16*2, 16*2, 1)

    elif family=="mlp_image":
        model0 = mlp.MLP3L_image(d1=16, d2=16)
        model = mlp.MLP3L_image(d1=16*zeta, d2=16*zeta)
        model_ = mlp.MLP3L_image(d1=16*2, d2=16*2)

    elif family=="vgg":
        model0 = vgg.VGG(out_channels0=4)
        model = vgg.VGG(out_channels0=4*zeta)
        model_ = vgg.VGG(out_channels0=4*2)

    elif family=="resnet":
        model0 = resnet.ResNet(out_channels0=4)
        model = resnet.ResNet(out_channels0=4*zeta)
        model_ = resnet.ResNet(out_channels0=4*2)

    elif family=="vit":
        channels = 3
        max_res = 32
        patch_size = 4
        num_blocks = 6
        heads = 8
        exp_factor = 1
        dropout = 0.1
        pos_type = "sin"
        all_pos = False
        norm_type = "layer"
        bias = False
        act = torch.nn.GELU()
        l1_type = "linear"
        classes = 10
        model0 = vit.ViT(channels, max_res, patch_size, num_blocks, heads, 4, scale_type, exp_factor, dropout, pos_type, all_pos, norm_type, bias, act, l1_type, classes)
        model = vit.ViT(channels, max_res, patch_size, num_blocks, heads, 4*zeta, scale_type, exp_factor, dropout, pos_type, all_pos, norm_type, bias, act, l1_type, classes)
        model_ = vit.ViT(channels, max_res, patch_size, num_blocks, heads, 4*2, scale_type, exp_factor, dropout, pos_type, all_pos, norm_type, bias, act, l1_type, classes)

    elif family=="transformer":
        num_blocks = 4
        heads = 6
        d_head0 = 8
        ratio = 3
        model0 = transformer.Transformer(vocab_size, num_blocks, heads, d_head0, scale_type, ratio, backend=backend, max_context=max_context, std=c_input, test=False)
        if rotation=="none":
            model = transformer.Transformer(vocab_size, num_blocks, heads, zeta*d_head0, scale_type, ratio, backend=backend, max_context=max_context, std=c_input, test=test_parametrization)
        else:
            model = transformer.Transformer(vocab_size, num_blocks, heads, zeta*d_head0, scale_type, ratio, backend=backend, pos_type="alibi", max_context=max_context, norm_type="rms_scalar", act=mlp.RadialReLU2(rotation_size), std=c_input, test=test_parametrization)
        model_ = transformer.Transformer(vocab_size, num_blocks, heads, 2*d_head0, scale_type, ratio, backend=backend, max_context=max_context, std=c_input, test=False)

    elif family=="ngpt":
        num_blocks = 12
        heads = 12
        d_head0 = 4
        model0 = None
        model = ngpt.nGPT(vocab_size, num_blocks, heads=heads, d_head=zeta*d_head0, backend=backend, std=c_input, test=test_parametrization)
        model_ = None
    
    model = model.to(device)
    if rotation!="none": rotations.rotate(model, rotation_size, rotation_seed)
    if precision!="none": model = low_precision(model, precision, nvfp4_rht)
    # AFTER .to()
    model_or_ddp = torch.nn.parallel.DistributedDataParallel(model) if torch.distributed.is_initialized() else model
    
    # AFTER DDP()
    opts = parametrizations.parametrize(model0, model_or_ddp, model_, parametrization, c_input, c_hidden, c_output, k_input, k_hidden, k_output, opt, momentum, beta2, beta3, alpha, gamma, eps, weight_decay, test_parametrization, warning, comp)

    return model_or_ddp, opts

def weight_norm(model):
    for parameter_name, parameter in model.named_parameters():
        parent_name, _, suffix = parameter_name.rpartition(".")
        parent = model.get_submodule(parent_name)
        
        if parent_name.endswith(".lo") and suffix=="weight":
            parameter.data = ngpt.sphere_norm(parameter.data, dim=0)
        elif parent_name.endswith(".l2") and suffix=="weight":
            parameter.data = ngpt.sphere_norm(parameter.data, dim=0)
        elif suffix=="weight":
            parameter.data = ngpt.sphere_norm(parameter.data, dim=1)

    return model

def get_train_stats_header(model):
    train_stats_header = ""

    for name, _ in model.named_parameters():
        train_stats_header += f"{name}.grad_mean {name}.grad_top {name}.grad_bot {name}.grad_max {name}.data_mean {name}.data_top {name}.data_bot {name}.data_max "

    # Remove last space
    train_stats_header = train_stats_header[:-1]

    return train_stats_header

def get_stats_abs(tensor):
    mean = tensor.mean().item()

    # https://github.com/pytorch/pytorch/issues/29372
    std = 0 if tensor.numel()==1 else tensor.std().item()

    top = mean+std
    # Absolute value cannot be negative
    bot = max(mean-std,0)
    _max = tensor.max().item()

    return mean, top, bot, _max

def get_train_stats(model):
    train_stats = ""

    for parameter in model.parameters():
        grad_mean, grad_top, grad_bot, grad_max = get_stats_abs(parameter.grad.abs())
        
        data_mean, data_top, data_bot, data_max = get_stats_abs(parameter.data.abs())

        train_stats += f"{grad_mean} {grad_top} {grad_bot} {grad_max} {data_mean} {data_top} {data_bot} {data_max} "
    
    # Remove last space
    train_stats = train_stats[:-1]

    return train_stats

def get_batch_stats(family, model, batch_Y_):
    out = batch_Y_.abs().mean().item()

    if family == "mlp":
        grad_mean = model.l2.weight.grad.abs().mean().item()
        data_mean = model.l2.weight.data.abs().mean().item()

    return out, grad_mean, data_mean
