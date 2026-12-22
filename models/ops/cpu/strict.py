import ctypes as C
import hashlib
import os
import subprocess
import sys
import threading
import weakref
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _compile():
    if sys.platform != "linux" or "avx512f" not in Path("/proc/cpuinfo").read_text().split():
        raise RuntimeError("FP32 kernels require Linux x86-64 with AVX-512F.")
    src = Path(__file__).with_suffix(".cpp")
    directory = Path(torch.hub.get_dir()).parent / "lol" / "cpu"
    directory.mkdir(parents=True, exist_ok=True)
    flags = [
        "-shared",
        "-fPIC",
        "-O3",
        "-fno-strict-aliasing",
        "-funroll-loops",
        "-fno-math-errno",
        "-march=sapphirerapids",
        "-mprefer-vector-width=512",
        "-fopenmp",
        "-std=c++17",
    ]
    key = hashlib.sha256(src.read_bytes() + repr(flags).encode()).hexdigest()[:16]
    target = directory / f"fp32-{key}.so"
    if not target.exists():
        with TemporaryDirectory(dir=directory) as tmp:
            out = Path(tmp) / target.name
            subprocess.run(
                [os.getenv("CXX", "g++"), *flags, str(src), "-o", str(out), "-lmvec"], check=True
            )
            out.replace(target)
    lib = C.CDLL(str(target))
    lib.infer.restype = None
    lib.infer.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int]
    return lib


def enc(w, d):
    for _ in range(d):
        e, g = w.chunk(2, 1)
        e, f = e.chunk(2, 2)
        g, h = g.chunk(2, 2)
        i = f - e
        j = h - i
        w = torch.stack((e, g, h, j - g, i, j, h - f), 1).flatten(0, 1)
    return w.contiguous()


def up(n, k):
    return (n + k - 1) // k * k


def plan(m, k, n, d):
    q = 2**d
    if k % q or n % q:
        return 10**15
    r = (m + q - 1) // q
    j = k // q
    l = n // q
    return 7**d * r * j * up(l, 8) + ((7**d - 4**d) // 3) * r * (4 * j + 7 * l) + (r * q * n if d else 0)


def pick(m, k, n, tag):
    if tag == "conv":
        return 0
    d = 2 if k * n >= 120000 or (tag == "qkv" and m > 180) else 1 if k * n >= 16000 else 0
    return min(range(d + 1), key=lambda s: plan(m, k, n, s))


class _Plan:
    def compact(self):
        lookup = {t.untyped_storage().data_ptr(): i for i, t in enumerate(self.temps)}
        owners = {}
        for a in self.refs:
            base = a.untyped_storage().data_ptr()
            if base in lookup:
                owners[a.data_ptr()] = (lookup[base], a.data_ptr() - base)
        live = {}
        for i, row in enumerate(self.ops):
            for p in row[5:]:
                if p not in owners:
                    continue
                j, _ = owners[p]
                if j not in live:
                    live[j] = [i, i]
                live[j][1] = i
        offsets = {}
        size = 0
        for j in sorted(live, key=lambda j: -self.temps[j].numel()):
            a, b = live[j]
            length = up(self.temps[j].numel(), 64)
            ranges = sorted(
                (off, off + up(self.temps[t].numel(), 64))
                for t, off in offsets.items()
                if not (live[t][1] < a or b < live[t][0])
            )
            pos = 0
            for left, right in ranges:
                if pos + length <= left:
                    break
                pos = max(pos, right)
            offsets[j] = pos
            size = max(size, pos + length)
        self.arena = torch.zeros(size)

        def addr(p):
            if p not in owners:
                return p
            j, delta = owners[p]
            return self.arena.data_ptr() + offsets[j] * 4 + delta

        for row in self.ops:
            row[5:] = [addr(p) for p in row[5:]]

        def view(x):
            j, _ = owners[x.data_ptr()]
            return self.arena[offsets[j] : offsets[j] + x.numel()].view_as(x)

        self.input = view(self.input)
        self.output = view(self.output)
        self.temps = []
        self.refs = [a for a in self.refs if a.data_ptr() not in owners]

    def tmp(self, m, c):
        z = torch.zeros(up(m, 4), c)
        self.temps.append(z)
        return z[:m]

    def add(self, i, m, k, n, d, *args):
        row = [i, m, k, n, d]
        for a in args:
            if a is None:
                row.append(0)
                continue
            assert a.dtype == torch.float32 and a.is_contiguous() and a.device.type == "cpu"
            self.refs.append(a)
            row.append(a.data_ptr())
        self.ops.append(row + [0] * (13 - len(row)))

    def norm(self, x, layer, out=None):
        r, c = x.shape
        y = out if out is not None else self.tmp(r, c)
        assert layer.eps == 1e-5
        self.add(1, r * c, c, 0, 0, x, y, layer.weight, layer.bias)
        parts = up(r * c, 1024) // 1024
        self.bill["norm"] += 5 * r * c + 30 * parts + self.threads * (2 * parts + 7)
        return y

    def linear(self, x, *layers, scale=None, tag="linear", gelu=False):
        if tag == "conv":
            w = layers[0].weight.permute(0, 2, 3, 1).flatten(1)
        else:
            w = torch.cat([p.weight.flatten(1) for p in layers])
        b = torch.cat([p.bias for p in layers])
        if scale is not None:
            w = w * scale.weight.reshape(-1, 1)
            b = b * scale.weight.flatten() + scale.bias
        m, k = x.shape
        n = len(b)
        assert w.shape == (n, k)
        d = pick(m, k, n, tag)
        q = 2**d
        j = k // q
        l = n // q
        r = up(m, q) // q
        if q * r > m:
            x2 = self.tmp(m, k)
            self.add(7, m, k, k, q * r - m, x, x2)
            x = x2
        y = self.tmp(m, n)
        bw = 16 if l % 32 else 32
        w = enc(w.T.double()[None], d).float()
        w = F.pad(w, (0, -l % bw)).reshape(w.size(0), j, -1, bw).transpose(1, 2).contiguous()
        self.add(0, r, j, l, d, x, y, w, F.pad(b, (0, -n % 16)))
        self.bill[tag + "_mm"] += 7**d * r * j * up(l, 8)
        if d:
            self.bill["input_transform"] += ((7**d - 4**d) // 3) * r * 4 * j
            self.bill["output_transform"] += ((7**d - 4**d) // 3) * r * 7 * l + r * q * n
        self.workspace = max(self.workspace, 7**d * r * (j + l) + 28 * r * max(j, l))
        if gelu:
            self.add(4, m * n, 0, 0, 0, y, y)
        return y

    def conv(self, x, layer, gelu=False):
        m, k = x.shape
        h = int(m**0.5) // 2
        assert m == 4 * h * h
        a = self.tmp(h * h, k * 9)
        self.add(6, h, k, 0, 0, x, a)
        return self.linear(a, layer, gelu=gelu, tag="conv")

    def attn(self, x, ctx, att, c):
        m, k = x.shape
        h = int(m**0.5)
        p = 0 if ctx is None else 49
        n = m + p
        z = self.tmp(n, c)
        phase = att.rope(h, h)
        mem = None
        parts = [att.q]
        if p:
            self.norm(ctx[0], ctx[1], z[:p])
            phase = torch.cat((att.rope(7, 7, (h, h)), phase), 1)
            parts.append(att.k)
        else:
            mem = torch.cat((att.mem_q, att.mem_k, att.mem_v)).flatten(2, 3).transpose(1, 2).contiguous()
        self.add(7, m, k, c, 0, x, z[p:])
        t = self.linear(z, *parts, att.v, att.attn_gate_proj, tag="qkv")
        ph = (
            torch.view_as_real(phase.transpose(0, 1))
            .transpose(-1, -2)
            .repeat_interleave(2, -1)
            .contiguous()
        )
        assert n <= 256 and c % 16 == 0 and ph.numel() == n * c * 2
        self.add(3, n, c, 0, 0, t, z, ph, mem)
        self.bill["qk"] += up(n, 8) * up(n, 16) * c
        self.bill["av"] += up(n, 8) * n * c
        self.bill["rotary"] += 4 * n * c
        self.bill["scale"] += up(n, 8) * up(n, 16) * (c // 16) + n * c
        o = self.linear(z, att.proj, tag="proj")
        return o[p:], o[:p]

    def residual(self, x, dx, a=None, scale=None):
        m, k = x.shape
        c = a.size(1) if a is not None else 0
        w = b = None
        if c:
            w = scale.weight[:c].flatten()
            b = scale.bias[:c].flatten()
        y = self.tmp(m, k)
        self.add(8, m, k, c, 0, x, y, w, b, dx, a)
        self.bill["scale"] += m * c
        return y

    def pool(self, x):
        m, k = x.shape
        y = self.tmp(1, k)
        self.add(9, m, k, 0, 0, x, y)
        self.bill["mean"] += (m + 4) * k
        return y

    def fc(self, x, l, act=0):
        n, k = l.weight.shape[:2]
        y = self.tmp(1, n)
        self.add(10, 1, k, n, act, x, y, l.weight, l.bias)
        self.bill["fc"] += (k + 16) * n
        return y

    def block(self, x, ctx, block):
        m, k = x.shape
        h = int(m**0.5)
        z = self.norm(x, block.norm1)
        c = block.token_mixer.width
        a = block.feat_layer_scale_1
        dw = block.token_mixer.branches[-1]
        w = (dw.weight * a.weight[c:])[:, 0].permute(1, 2, 0).contiguous()
        b = dw.bias * a.weight[c:].flatten() + a.bias[c:]
        d = w.size(0)
        y = self.tmp(m, k)
        assert h <= 56 and h * h == m and (k - c) % 16 == 0
        self.add(2, h, k, c, d, z, y, w, b)
        self.bill["dw"] += (h * d - (d // 2) * (d // 2 + 1)) ** 2 * (k - c)
        out = None
        if c:
            aux = (ctx, block.ctx_norm1) if hasattr(block, "ctx_norm1") else None
            out, dc = self.attn(z, aux, block.token_mixer.branches[0], c)
            if aux is not None:
                ctx = self.residual(ctx, None, dc, block.ctx_layer_scale_1)
        x = self.residual(x, y, out, a)
        se = block.token_mixer_se
        if hasattr(se, "fc1"):
            g = self.fc(self.fc(self.pool(x), se.fc1, 1), se.fc2)
            self.add(11, m, k, 0, 0, x, x, None, None, g)
            self.bill["se"] += m * k
        mix = block.channel_mixer
        v = self.norm(x, block.norm2)
        if mix.swiglu:
            t = self.linear(v, mix.fc1, tag="ffn")
            v = self.tmp(m, t.size(1) // 2)
            self.add(5, m, v.size(1), 0, 0, t, v)
            self.bill["swi"] += m * v.size(1)
        else:
            v = self.linear(v, mix.fc_norm1, tag="ffn", gelu=True)
        y = self.linear(
            v, mix.fc2 if mix.swiglu else mix.fc_norm2, scale=block.feat_layer_scale_2, tag="ffn"
        )
        return self.residual(x, y), ctx

    @torch.inference_mode()
    def __init__(self, model):
        self.lock = threading.Lock()
        self.threads = torch.get_num_threads()
        self.lib = _compile()
        self.refs = []
        self.ops = []
        self.temps = []
        self.workspace = 1024 * 1024
        self.bill = Counter()
        assert torch.get_default_dtype() == torch.float32
        assert model.head.fc.out_features == 1000
        self.input = x = self.tmp(224 * 224, 3)
        for j in (0, 2):
            x = self.conv(x, model.patch_embed1[j], True)
        ctx = None
        for i in range(1, 7):
            if i == 4:
                base = x
            if i in (2, 3, 4, 6):
                layer = getattr(model, "patch_embed" + str(i))
                x = self.norm(self.conv(x, layer.proj), layer.norm)
            for b in getattr(model, "blocks" + str(i)):
                x, ctx = self.block(x, ctx, b)
            if i == 4:
                ctx, x = x, base
        self.output = self.fc(self.pool(x), model.head.fc)
        self.compact()
        self.prog = torch.tensor(self.ops, dtype=torch.int64)
        self.buf = torch.empty(self.workspace)
        self.args = (
            C.c_void_p(self.prog.data_ptr()),
            len(self.ops),
            C.c_void_p(self.buf.data_ptr()),
            self.threads,
        )

    @torch.inference_mode()
    def run(self, x):
        if x.device.type != "cpu" or x.dtype != torch.float32 or tuple(x.shape) != (1, 3, 224, 224):
            raise ValueError("Expected a CPU float32 tensor of shape (1,3,224,224).")
        with self.lock:
            self.input.copy_(x.permute(0, 2, 3, 1).reshape(-1, 3))
            self.lib.infer(*self.args)
            return self.output.clone()


_plans = weakref.WeakValueDictionary()
_ops = torch.library.Library("lol_cpu_fp32", "DEF")
_ops.define("classify(Tensor image, int key) -> Tensor")


def _run(image, key):
    return _plans[key].run(image)


_ops.impl("classify", _run, "CPU")


def _count(inputs, outputs):
    return _plans[inputs[1].toIValue()].bill.copy()


class FP32Classifier(torch.nn.Module):
    def __init__(self, variant, weights):
        super().__init__()
        from models import load_classifier

        if not __debug__:
            raise RuntimeError("Run without -O to keep kernel checks enabled.")
        model = load_classifier(variant, weights).reparameterize_model()
        self._plan = _Plan(model)
        self.key = id(self._plan)
        _plans[self.key] = self._plan
        self.eval()

    def forward(self, x):
        return torch.ops.lol_cpu_fp32.classify(x, self.key)
