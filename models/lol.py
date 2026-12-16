import torch
from torch import nn
from torch.nn import functional as F

ARCH = {
    "T": ((2, 2, 2, 1, 4, 4), (48, 64, 192, 128, 192, 256),
          (7, 7, 7, 7, 7, 7), (3.1, 3.1, 4, 3, 4, 4)),
    "S": ((2, 2, 2, 2, 6, 6), (64, 128, 192, 128, 192, 320),
          (3, 9, 9, 7, 9, 7), (3.07, 3.5, 4, 4, 4, 4)),
    "B": ((2, 2, 2, 2, 8, 8), (64, 128, 224, 160, 224, 352),
          (13, 13, 13, 11, 11, 11), (4.1, 4, 4, 4, 4, 4.4)),
}


class RoPE(nn.Module):
    def __init__(self, heads, size):
        super().__init__()
        mag = 1 / (10 ** (torch.arange(0, 16, 4).float() / 16))
        angle = torch.rand(heads, 1, generator=torch.Generator().manual_seed(42)) * 2 * torch.pi
        angle = torch.cat((angle, angle + torch.pi / 2), dim=-1)
        self.freqs = nn.Parameter(torch.stack([fn(angle).repeat_interleave(4, 1) * mag.repeat(2)
                                               for fn in (torch.cos, torch.sin)]))
        t = torch.arange(size * size, dtype=torch.float32)
        self.register_buffer("freqs_t_x", t % size, persistent=False)
        self.register_buffer("freqs_t_y", t.div(size, rounding_mode="floor"), persistent=False)

    def forward(self, h, w, target=None):
        if target is None and h == w and h * w == self.freqs_t_x.numel():
            x, y = self.freqs_t_x, self.freqs_t_y
        else:
            th, tw = target or (h, w)
            x = (torch.arange(w, device=self.freqs.device) + 0.5) * (tw / w) - 0.5
            y = (torch.arange(h, device=self.freqs.device) + 0.5) * (th / h) - 0.5
            x, y = x.repeat(h), y.repeat_interleave(w)
        with torch.autocast(device_type=x.device.type, enabled=False):
            f = self.freqs.float()
            phase = x.float()[:, None] * f[0, :, None] + y.float()[:, None] * f[1, :, None]
            return torch.polar(torch.ones_like(phase), phase)


def rotate(x, phase):
    pairs = torch.view_as_complex(x.float().contiguous().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phase).flatten(-2).to(x.dtype)


class MKA(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        for name in ("mem_q", "mem_k", "mem_v"):
            m = torch.empty(1, dim // 16, 7, 7, 16)
            setattr(self, name, nn.Parameter(nn.init.trunc_normal_(m, std=0.02)))
        self.attn_gate_proj = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.rope = RoPE(dim // 16, 7)

    def forward(self, x):
        b, c, h, w = x.shape

        def tokens(t):
            return t.flatten(2).reshape(b, c // 16, 16, h * w).transpose(2, 3)

        def memory(m):
            if (h, w) != (7, 7):
                m = m.permute(0, 1, 4, 2, 3).reshape(1, c, 7, 7)
                m = F.interpolate(m, (h, w), mode="bilinear", align_corners=False)
                return tokens(m.expand(b, -1, -1, -1)).to(x.dtype)
            return m.flatten(2, 3).to(x.dtype).expand(b, -1, -1, -1)

        phase = self.rope(h, w)
        q = rotate(tokens(self.q(x)) + memory(self.mem_q), phase)
        k = rotate(memory(self.mem_k), phase)
        v = tokens(self.v(x)) + memory(self.mem_v)
        y = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape_as(x)
        return self.proj(y * self.attn_gate_proj(x).sigmoid())


class OFJA(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.attn_gate_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = RoPE(dim // 16, size)

    def forward(self, x, ctx):
        h, w = x.shape[-2:]
        oh, ow = ctx.shape[-2:]
        seq = torch.cat((ctx.flatten(2).transpose(1, 2), x.flatten(2).transpose(1, 2)), dim=1)
        phase = torch.cat((self.rope(oh, ow, (h, w)), self.rope(h, w)), dim=1)

        def heads(proj):
            return proj(seq).unflatten(-1, (-1, 16)).transpose(1, 2)

        q, k = rotate(heads(self.q), phase), rotate(heads(self.k), phase)
        v = heads(self.v)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        y = self.proj(y * self.attn_gate_proj(seq).sigmoid()).transpose(1, 2)
        context, focus = y.split((oh * ow, h * w), dim=2)
        return focus.reshape_as(x), context.reshape_as(ctx)


BRANCHES = {
    3: [((3, 3), 1), ((1, 3), 1), ((3, 1), 1)],
    7: [(7, 1), (5, 1), (3, 1), (3, 2), (3, 3), ((5, 7), 1), ((7, 5), 1)],
    9: [(5, 1), (7, 1), (5, 2), (3, 3), (3, 4)],
    11: [(5, 1), (7, 1), (5, 2), (3, 3), (3, 4), (3, 5)],
    13: [(5, 1), (7, 1), (7, 2), (3, 3), (3, 4), (3, 5)],
}


class RepDWConv(nn.Module):
    def __init__(self, c, kernel):
        super().__init__()
        self.lk_origin = nn.Conv2d(c, c, kernel, padding=kernel // 2, groups=c, bias=False)
        self.origin_bn = nn.BatchNorm2d(c)
        self.branches = []
        for k, d in BRANCHES[kernel]:
            name = f"k{k}_{d}"
            self.branches.append(name)
            shape = (k, k) if isinstance(k, int) else k
            pad = tuple(d * (n // 2) for n in shape)
            conv = nn.Conv2d(c, c, k, padding=pad, groups=c, dilation=d, bias=False)
            setattr(self, "dil_conv_" + name, conv)
            setattr(self, "dil_bn_" + name, nn.BatchNorm2d(c))

    def forward(self, x):
        y = self.origin_bn(self.lk_origin(x.contiguous()))
        for name in self.branches:
            y = y + getattr(self, "dil_bn_" + name)(getattr(self, "dil_conv_" + name)(x))
        return y


class RepFullConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, 2, 1)
        self.repconv = nn.Conv2d(cin, cout, 1, 2)
        self.repconv_1xn = nn.Conv2d(cin, cout, (1, 3), 2, (0, 1))
        self.repconv_nx1 = nn.Conv2d(cin, cout, (3, 1), 2, (1, 0))
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x) + self.repconv(x) + self.repconv_1xn(x) + self.repconv_nx1(x))


class Downsample(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = RepFullConv(cin, cout)
        self.norm = nn.GroupNorm(1, cout)

    def forward(self, x):
        return self.norm(self.proj(x))


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__()
        self.add_module("c", nn.Conv2d(cin, cout, 1, bias=False))
        self.add_module("bn", nn.BatchNorm2d(cout))


class SE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = ((dim // 4 + 4) // 8) * 8
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        y = self.fc1(x.mean((2, 3), keepdim=True)).relu()
        return x * self.fc2(y).sigmoid()


class ChannelMixer(nn.Module):
    def __init__(self, c, ratio, swiglu):
        super().__init__()
        hidden = int(c * ratio)
        self.swiglu = swiglu
        if swiglu:
            self.fc1 = nn.Linear(c, hidden * 2)
            self.fc2 = nn.Linear(hidden, c)
        else:
            self.fc_norm1 = ConvBN(c, hidden)
            self.fc_norm2 = ConvBN(hidden, c)

    def forward(self, x):
        if self.swiglu:
            a, b = self.fc1(x.flatten(2).transpose(1, 2)).chunk(2, dim=-1)
            return self.fc2(F.silu(a) * b).transpose(1, 2).reshape_as(x)
        return self.fc_norm2(F.gelu(self.fc_norm1(x)))


class TokenMixer(nn.Module):
    def __init__(self, stage, dim, ctx_dim, kernel):
        super().__init__()
        self.width = 0
        self.branches = nn.ModuleList()
        if stage == 3:
            self.width = dim // 2
            self.branches.append(MKA(self.width))
        if stage >= 4:
            self.width = ctx_dim
            self.branches.append(OFJA(ctx_dim, 14 if stage == 4 else 7))
        self.branches.append(RepDWConv(dim - self.width, kernel))

    def forward(self, x, ctx):
        if not self.width:
            return self.branches[0](x), None
        a, b = x[:, :self.width], x[:, self.width:]
        if ctx is None:
            a = self.branches[0](a)
        else:
            a, ctx = self.branches[0](a, ctx)
        return torch.cat((a, self.branches[1](b)), dim=1), ctx


class LayerScale(nn.Conv2d):
    def __init__(self, dim):
        super().__init__(dim, dim, 1, groups=dim)


class Block(nn.Module):
    def __init__(self, stage, dim, ctx_dim, kernel, ratio, se, swiglu, drop):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        if stage >= 4:
            self.ctx_norm1 = nn.GroupNorm(1, ctx_dim)
            self.ctx_layer_scale_1 = LayerScale(ctx_dim)
        self.token_mixer = TokenMixer(stage, dim, ctx_dim, kernel)
        self.token_mixer_se = SE(dim) if se else nn.Identity()
        self.norm2 = nn.GroupNorm(1, dim)
        self.channel_mixer = ChannelMixer(dim, ratio, swiglu)
        self.feat_layer_scale_1 = LayerScale(dim)
        self.feat_layer_scale_2 = LayerScale(dim)
        self.drop = drop

    def mask(self, x):
        if not self.training or not self.drop:
            return 1.0
        keep = 1.0 - self.drop
        return x.new_empty((len(x), 1, 1, 1)).bernoulli_(keep).div_(keep)

    def forward(self, x, ctx=None):
        z = self.ctx_norm1(ctx) if ctx is not None else None
        dx, dc = self.token_mixer(self.norm1(x), z)
        mask = self.mask(x)
        x = self.token_mixer_se(x + mask * self.feat_layer_scale_1(dx))
        if ctx is not None:
            ctx = ctx + mask * self.ctx_layer_scale_1(dc)
        x = x + self.mask(x) * self.feat_layer_scale_2(self.channel_mixer(self.norm2(x)))
        return x if ctx is None else (x, ctx)


class Head(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.fc = nn.Linear(dim, classes)

    def forward(self, x):
        return self.fc(x.mean((2, 3)))


class AuxHead(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.head = nn.Sequential(ConvBN(dim, 1024), nn.SiLU(), nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(1024, classes, 1))

    def forward(self, x):
        return self.head(x).flatten(1)


class LOL(nn.Module):
    def __init__(self, variant, num_classes=1000, drop_path_rate=0.0, auxiliary=False):
        super().__init__()
        depths, dims, kernels, ratios = ARCH[variant]
        c = dims[0]
        self.patch_embed1 = nn.Sequential(RepFullConv(3, c // 2), nn.GELU(),
                                          RepFullConv(c // 2, c), nn.GELU())
        self.patch_embed2 = Downsample(c, dims[1])
        self.patch_embed3 = Downsample(dims[1], dims[2])
        self.patch_embed4 = Downsample(dims[2], dims[3])
        self.patch_embed6 = Downsample(dims[4], dims[5])
        for i, depth in enumerate(depths):
            blocks = []
            for j in range(depth):
                drop = drop_path_rate * (sum(depths[:i]) + j) / (sum(depths) - 1)
                se = variant != "T" or i < 4
                swiglu = variant == "T" and i == 5 and j >= 2
                blocks.append(Block(i, dims[i], dims[3], kernels[i], ratios[i], se, swiglu, drop))
            setattr(self, f"blocks{i+1}", nn.ModuleList(blocks))
        self.head = Head(dims[-1], num_classes)
        if auxiliary:
            self.aux_ctx_head = AuxHead(dims[3], num_classes)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                if isinstance(layer, LayerScale):
                    nn.init.constant_(layer.weight, 1e-5)
                else:
                    nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward_features(self, x):
        for i in (1, 2, 3):
            x = getattr(self, f"patch_embed{i}")(x)
            for block in getattr(self, f"blocks{i}"):
                x = block(x)
        ctx = self.patch_embed4(x)
        for block in self.blocks4:
            ctx = block(ctx)
        for block in self.blocks5:
            x, ctx = block(x, ctx)
        x = self.patch_embed6(x)
        for block in self.blocks6:
            x, ctx = block(x, ctx)
        return x, ctx

    def forward(self, x):
        x, ctx = self.forward_features(x)
        logits = self.head(x)
        if self.training and hasattr(self, "aux_ctx_head"):
            return {"main": logits, "aux": self.aux_ctx_head(ctx)}
        return logits

    @torch.no_grad()
    def reparameterize_model(self):
        if self.training:
            raise RuntimeError("Call eval() before merging convolution branches.")

        def fold(conv, bn, weight=None, bias=None):
            weight = conv.weight if weight is None else weight
            bias = 0 if bias is None else bias
            std = (bn.running_var + bn.eps).sqrt()
            gain = bn.weight / std
            offset = (bias - bn.running_mean) * gain if conv.bias is not None else (
                (bias - bn.running_mean) * bn.weight / std)
            return weight * gain[:, None, None, None], bn.bias + offset

        for parent in list(self.modules()):
            for name, m in list(parent.named_children()):
                if isinstance(m, RepFullConv):
                    conv = m.conv
                    w = conv.weight + F.pad(m.repconv.weight, (1, 1, 1, 1))
                    w = w + F.pad(m.repconv_1xn.weight, (0, 0, 1, 1))
                    w = w + F.pad(m.repconv_nx1.weight, (1, 1, 0, 0))
                    b = conv.bias + m.repconv.bias + m.repconv_1xn.bias + m.repconv_nx1.bias
                    w, b = fold(conv, m.bn, w, b)
                elif isinstance(m, RepDWConv):
                    conv = m.lk_origin
                    w, b = fold(conv, m.origin_bn)
                    for key in m.branches:
                        branch = getattr(m, "dil_conv_" + key)
                        k, bias = fold(branch, getattr(m, "dil_bn_" + key))
                        d = branch.dilation[0]
                        i = w.size(2) // 2 - (k.size(2) // 2) * d
                        j = w.size(3) // 2 - (k.size(3) // 2) * d
                        w[:, :, i:w.size(2)-i:d, j:w.size(3)-j:d] += k
                        b += bias
                elif isinstance(m, ConvBN):
                    conv = m.c
                    w, b = fold(conv, m.bn)
                else:
                    continue
                conv.weight.copy_(w)
                conv.bias = nn.Parameter(b)
                setattr(parent, name, conv)
        return self


def LOL_T(**kwargs):
    return LOL("T", **kwargs)


def LOL_S(**kwargs):
    return LOL("S", **kwargs)


def LOL_B(**kwargs):
    return LOL("B", **kwargs)


def load_classifier(variant, weights):
    from safetensors.torch import load_file

    model = LOL(variant).eval()
    state = load_file(str(weights), device="cpu")
    if "patch_embed1.0.weight" in state:
        model.reparameterize_model()
    else:
        for name, grid in model.named_buffers():
            if name.endswith((".freqs_t_x", ".freqs_t_y")) and name in state:
                if not torch.equal(state.pop(name), grid):
                    raise ValueError(f"Invalid coordinate grid for {name}")
    model.load_state_dict(state, strict=True)
    return model
