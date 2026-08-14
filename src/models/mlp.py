import torch
from math import sqrt

CONV1D_BACKENDS = ["pytorch", "causal-conv1d"]

# Normalizes on the hypersphere along dim
# (s1*...*)s-1
def sphere_norm(X, dim=-1):
    return torch.nn.functional.normalize(X, dim=dim)

class SphereNorm(torch.nn.Module):
    def __init__(self, dim=-1):
        super().__init__()

        self.dim = dim

    def forward(self, X):
        Y = sphere_norm(X, dim=self.dim)

        return Y

# RMSNorm with one gain for the whole feature dimension
class RMSNormScalar(torch.nn.Module):
    def __init__(self, d):
        super().__init__()

        self.d = d
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, X):
        Y = torch.nn.functional.rms_norm(X, (self.d,))
        Y = self.weight.to(Y.dtype)*Y

        return Y

def get_norm(enable, norm_type, d, bias):
    if enable:
        if norm_type=="layer":
            norm = torch.nn.LayerNorm(d, bias=bias)
        elif norm_type=="rms_learned":
            norm = torch.nn.RMSNorm(d, elementwise_affine=True)
        elif norm_type=="rms_const":
            norm = torch.nn.RMSNorm(d, elementwise_affine=False)
        elif norm_type=="rms_scalar":
            norm = RMSNormScalar(d)
        elif norm_type=="sphere":
            norm = SphereNorm(dim=-1)
    else:
        norm = None

    return norm

class ReLU2(torch.nn.Module):
    def forward(self, x):
        y = torch.nn.functional.relu(x)**2

        return y

# Block-equivariant ReLU2: ReLU(||x||_rms)^2*x/||x||_rms = ||x||_rms*x
class RadialReLU2(torch.nn.Module):
    def __init__(self, block=16):
        super().__init__()

        self.block = block

    # (batches*)context*d
    def forward(self, X):
        # (batches*)context*blocks*block
        X_ = X.unflatten(-1, (X.shape[-1]//self.block, self.block))
        norm = X_.norm(dim=-1, keepdim=True)/sqrt(self.block)

        Y = norm*X_

        return Y.flatten(-2,-1)

class Abs(torch.nn.Module):
    def forward(self, x):
        y = x.abs()

        return y

class Canon(torch.nn.Module):
    def __init__(self, d, res=True, kernel_size=4):
        super().__init__()
        
        self.d = d
        self.res = res
        self.kernel_size = kernel_size
        
        b = 1/sqrt(kernel_size)
        weight = torch.empty((d, kernel_size)).uniform_(-b, b)
        self.weight = torch.nn.Parameter(weight)

    # (batches*)context*d
    def forward(self, X, conv1d_backend="causal-conv1d"):
        context = X.shape[-2]
        
        if conv1d_backend == "pytorch":
            # (batches*)d*(context+kernel_size-1)
            Y = torch.nn.functional.conv1d(X.swapdims(-2,-1), self.weight.unsqueeze(1), bias=None, stride=1, padding=self.kernel_size-1, groups=self.d)
            # (batches*)d*context
            Y = Y[...,:context]
            Y = Y.swapdims(-2,-1)
        
        elif conv1d_backend == "causal-conv1d":
            import causal_conv1d
            
            # (batches*)d*context
            Y = causal_conv1d.causal_conv1d_fn(X.swapdims(-2,-1), self.weight, bias=None, activation=None)
            Y = Y.swapdims(-2,-1)
        
        if self.res:
            Y = X + Y
        
        return Y

class MLP2L(torch.nn.Module):
    def __init__(self, d0, d1, d2, bias=True, act=torch.nn.ReLU(), dropout=0, l1_type="linear", norm_type="rms_learned", norm=False, canon=False, canon_res=True, canon_kernel_size=4):
        super().__init__()

        self.d0 = d0
        self.d1 = d1
        self.d2 = d2
        self.bias = bias
        self.act = act
        self.dropout = dropout
        self.l1_type = l1_type
        self.norm_type = norm_type
        self.canon = canon
        self.canon_res = canon_res
        self.canon_kernel_size = canon_kernel_size
        
        self.l1 = torch.nn.Linear(d0, d1, bias)
        if canon: self.canon1 = Canon(d1, canon_res, canon_kernel_size)
        
        if l1_type=="glu":
            self.lg = torch.nn.Linear(d0, d1, bias)
            if canon: self.canon_g = Canon(d1, canon_res, canon_kernel_size)

        self.norm = get_norm(norm, norm_type, d1, bias)

        self.l2 = torch.nn.Linear(d1, d2, bias)

    def forward(self, x, conv1d_backend="causal-conv1d"):
        z1 = self.l1(x)
        if self.canon: z1 = self.canon1(z1, conv1d_backend)

        if self.l1_type=="linear":
            a1 = self.act(z1)

        elif self.l1_type=="glu":
            g = self.lg(x)
            if self.canon: g = self.canon_g(g, conv1d_backend)
            a1 = z1 * self.act(g)

        if self.norm: a1 = self.norm(a1)
        a1 = torch.nn.functional.dropout(a1, p=self.dropout, training=self.training)

        y = self.l2(a1)

        return y

class MLP3L(torch.nn.Module):
    def __init__(self, d0, d1, d2, d3, bias=True, act=torch.nn.ReLU(), dropout=0):
        super().__init__()

        self.d0 = d0
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.bias = bias
        self.act = act
        self.dropout=dropout

        self.l1 = torch.nn.Linear(d0, d1, bias)
        self.l2 = torch.nn.Linear(d1, d2, bias)
        self.l3 = torch.nn.Linear(d2, d3, bias)

    def forward(self, x):
        z1 = self.l1(x)
        a1 = self.act(z1)
        a1 = torch.nn.functional.dropout(a1, p=self.dropout, training=self.training)

        z2 = self.l2(a1)
        a2 = self.act(z2)
        a2 = torch.nn.functional.dropout(a2, p=self.dropout, training=self.training)

        y = self.l3(a2)

        return y

class MLP3L_image(torch.nn.Module):
    def __init__(self, res=28, d1=16, d2=16, dropout=0, classes=10):
        super().__init__()

        self.res = res
        self.d1 = d1
        self.d2 = d2
        self.dropout = dropout
        self.classes = classes

        self.mlp = MLP3L(res*res, d1, d2, classes, dropout=dropout)

    def forward(self, x):
        x = x.flatten(start_dim=-3, end_dim=-1)

        y = self.mlp(x)

        return y
