# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import math
import os
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint
from .model import NoiseEmbedding, TabDiffusion
CLASS_VOCAB = 256
DUAL_SIZES = {'m': dict(width=384, layers=14, heads=6, ff=2), 'l': dict(width=512, layers=15, heads=8, ff=2), 'xl': dict(width=640, layers=19, heads=10, ff=2)}
_FA4 = {}

def fa4_function():
    if 'f' not in _FA4:
        from flash_attn.cute import flash_attn_func
        _FA4['f'] = flash_attn_func
    return _FA4['f']

def fa4_attention(q, k, v):
    _FA4['calls'] = _FA4.get('calls', 0) + 1
    try:
        out = fa4_function()(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
        return (out[0] if isinstance(out, tuple) else out).transpose(1, 2)
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        import warnings
        AxisAttention.FA4 = False
        _FA4['failed'] = type(error).__name__
        warnings.warn(f"tabpoint: FlashAttention-4 failed on this machine ({type(error).__name__}); PyTorch's own attention kernel is used from now on (same results up to rounding)", RuntimeWarning)
        step = AxisAttention.MAX_BATCH // 2 + 1
        if q.shape[0] <= AxisAttention.MAX_BATCH:
            return F.scaled_dot_product_attention(q, k, v)
        return torch.cat([F.scaled_dot_product_attention(q[i:i + step], k[i:i + step], v[i:i + step]) for i in range(0, q.shape[0], step)])
fa4_attention = torch._dynamo.disable(fa4_attention)

class AxisAttention(nn.Module):
    MAX_BATCH = 65535
    SHORT = int(SETTINGS.get('POINT_SHORT_ATTENTION', '48'))
    FA4 = False
    FA4_TOKENS = 2048
    MASK_ROWS = 67000
    MASK_PIECE = 2048
    MAX_PAIRS = 262144
    cap = 0.0

    def __init__(self, width, heads, length_scale=False, query_gate=False):
        super().__init__()
        if width % heads:
            raise ValueError((width, heads))
        self.heads, self.dim = (heads, width // heads)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm, self.k_norm = (nn.RMSNorm(self.dim), nn.RMSNorm(self.dim))
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.length = LengthScale(heads, gate=self.dim if query_gate else 0) if length_scale else None

    def forward(self, h, keys=None, isolate=False):
        n, length, width = h.shape
        q, k, v = self.qkv(h).view(n, length, 3, self.heads, self.dim).unbind(2)
        q, k = (self.q_norm(q), self.k_norm(k))
        if self.cap:
            with torch.autocast(q.device.type, enabled=False):
                q, k = (q.float(), k.float())
                q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-06)
                k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + 1e-06)
                k = k - k[:, :length if keys is None or keys >= length else keys].mean(1, keepdim=True)
        q, k = (q.to(v.dtype), k.to(v.dtype))
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if self.length is not None:
            q = self.length(q, length if keys is None or keys >= length else keys)
        mask = {}
        if keys is None or keys >= length:
            pass
        elif not isolate:
            k, v = (k[:, :, :keys], v[:, :, :keys])
        elif self.training or length <= self.MASK_ROWS:
            index = torch.arange(length, device=h.device)
            mask = dict(attn_mask=(index[None, :] < keys) | (index[:, None] == index[None, :]))
        else:
            parts = [self.attend(q[:, :, :keys], k[:, :, :keys], v[:, :, :keys])]
            for lo in range(keys, length, self.MASK_PIECE):
                hi = min(lo + self.MASK_PIECE, length)
                own = torch.arange(hi - lo, device=h.device)
                allowed = torch.zeros(hi - lo, keys + hi - lo, dtype=torch.bool, device=h.device)
                allowed[:, :keys] = True
                allowed[own, keys + own] = True
                parts.append(self.attend(q[:, :, lo:hi], torch.cat((k[:, :, :keys], k[:, :, lo:hi]), 2), torch.cat((v[:, :, :keys], v[:, :, lo:hi]), 2), attn_mask=allowed))
            return self.out(torch.cat(parts, 2).transpose(1, 2).reshape(n, length, width))
        return self.out(self.attend(q, k, v, **mask).transpose(1, 2).reshape(n, length, width))

    def attend(self, q, k, v, **mask):
        n, heads = (q.shape[0], q.shape[1])
        if not mask and q.shape[2] <= self.SHORT:
            scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(q.shape[-1]))
            return torch.matmul(scores.float().softmax(-1).to(v.dtype), v)
        if AxisAttention.FA4 and getattr(self, 'FA4_OK', False) and (not mask) and (q.shape[2] >= AxisAttention.FA4_TOKENS) and (n * heads <= self.MAX_PAIRS) and (q.dtype in (torch.bfloat16, torch.float16)) and (not torch.is_grad_enabled()):
            return fa4_attention(q, k, v)
        step = self.MAX_BATCH // 2 + 1
        if torch.is_grad_enabled():
            step = min(step, max(1, self.MAX_PAIRS // heads))
            whole = n * heads <= self.MAX_PAIRS and n <= self.MAX_BATCH
        else:
            whole = self.training or n <= self.MAX_BATCH
        if whole:
            return F.scaled_dot_product_attention(q, k, v, **mask)
        return torch.cat([F.scaled_dot_product_attention(q[i:i + step], k[i:i + step], v[i:i + step], **mask) for i in range(0, n, step)])
LENGTH_REFERENCE = 1024.0
GATE_HIDDEN = 64

class LengthScale(nn.Module):
    cap = 0.0

    def __init__(self, heads, gate=0):
        super().__init__()
        self.a = nn.Parameter(torch.full((heads,), 1.0 / math.log(LENGTH_REFERENCE)))
        self.c = nn.Parameter(torch.zeros(heads))
        self.gate = None
        if gate:
            self.add_gate(gate)

    def add_gate(self, dim):
        self.gate = nn.Sequential(nn.Linear(dim, GATE_HIDDEN), nn.GELU(), nn.Linear(GATE_HIDDEN, dim)).to(self.a.device)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        return self

    def forward(self, q, keys):
        log_keys = (q.new_ones((), dtype=torch.float32) * keys).clamp_min(2.0).log()
        factor = self.a.float() * log_keys + self.c.float()
        if self.cap:
            factor = self.cap * torch.tanh(factor / self.cap)
        scaled = q * factor.to(q.dtype)[None, :, None, None]
        if self.gate is not None:
            scaled = scaled * (1 + torch.tanh(self.gate(q)))
        return scaled

class DualAxisBlock(nn.Module):

    def __init__(self, width, heads, ff, length_scale=False, query_gate=False):
        super().__init__()
        self.norm_row, self.norm_column, self.norm_mlp = (nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width))
        self.row_attention = AxisAttention(width, heads)
        self.column_attention = AxisAttention(width, heads, length_scale, query_gate=query_gate)
        self.column_attention.FA4_OK = True
        self.mlp = nn.Sequential(nn.Linear(width, ff * width), nn.GELU(), nn.Linear(ff * width, width))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
    LEAN_CELLS = 3000000
    PIECE_CELLS = 1000000

    def forward(self, x, keys=None, isolate=False):
        b, r, c, d = x.shape
        if not self.training and b * r * c > self.LEAN_CELLS:
            return self.forward_in_pieces(x, keys, isolate)
        x = x + self.row_attention(self.norm_row(x).reshape(b * r, c, d)).view(b, r, c, d)
        h = self.norm_column(x).transpose(1, 2).reshape(b * c, r, d)
        x = x + self.column_attention(h, keys, isolate).view(b, c, r, d).transpose(1, 2)
        return x + self.mlp(self.norm_mlp(x))

    @torch.no_grad()
    def forward_lean(self, x, keys=None):
        b, r, c, d = x.shape
        rows, columns = (max(1, self.PIECE_CELLS // (b * c)), max(1, self.PIECE_CELLS // (b * r)))
        for i in range(0, r, rows):
            piece = x[:, i:i + rows].float()
            n = piece.shape[1]
            piece = piece + self.row_attention(self.norm_row(piece).reshape(b * n, c, d)).view(b, n, c, d)
            x[:, i:i + rows] = piece.to(x.dtype)
        for j in range(0, c, columns):
            piece = x[:, :, j:j + columns].float()
            m = piece.shape[2]
            h = self.norm_column(piece).transpose(1, 2).reshape(b * m, r, d)
            piece = piece + self.column_attention(h, keys, False).view(b, m, r, d).transpose(1, 2)
            del h
            piece = piece + self.mlp(self.norm_mlp(piece))
            x[:, :, j:j + columns] = piece.to(x.dtype)
        return x

    def forward_in_pieces(self, x, keys=None, isolate=False):
        b, r, c, d = x.shape
        rows, columns = (max(1, self.PIECE_CELLS // (b * c)), max(1, self.PIECE_CELLS // (b * r)))
        out = torch.empty_like(x) if torch.is_grad_enabled() else x
        for i in range(0, r, rows):
            piece = x[:, i:i + rows]
            n = piece.shape[1]
            out[:, i:i + rows] = piece + self.row_attention(self.norm_row(piece).reshape(b * n, c, d)).view(b, n, c, d)
        for j in range(0, c, columns):
            piece = out[:, :, j:j + columns]
            m = piece.shape[2]
            h = self.norm_column(piece).transpose(1, 2).reshape(b * m, r, d)
            out[:, :, j:j + columns] = piece + self.column_attention(h, keys, isolate).view(b, m, r, d).transpose(1, 2)
        for i in range(0, r, rows):
            piece = out[:, i:i + rows]
            out[:, i:i + rows] = piece + self.mlp(self.norm_mlp(piece))
        return out

class DualAxisDiffusion(TabDiffusion):

    def __init__(self, arm, *, size='l', width=None, layers=None, heads=None, ff=None, metric_dim=512, metric_hidden=1024, noise_dim=256, bandwidth=8.0, temperature=2.0, residual=True, seed=43, support='all', cell_tokens='index', backbone='dual', stats='all', loop=None, length_scale=False, query_gate=False, point_logn=0.0, query_sharpness=0.0, stage2=0, value_fourier=0, sharpness_cap=0.0):
        nn.Module.__init__(self)
        import math
        if arm not in ('edm', 'mask') or support not in ('all', 'context') or cell_tokens != 'index' or (backbone != 'dual'):
            raise ValueError((arm, support, cell_tokens, backbone))
        torch.manual_seed(seed)
        shape = dict(DUAL_SIZES[size]) if size else {}
        shape.update({k: v for k, v in dict(width=width, layers=layers, heads=heads, ff=ff).items() if v is not None})
        width = shape['width']
        self.arm, self.support, self.cell_tokens, self.stats = (arm, support, cell_tokens, stats)
        self.value = nn.Linear(1, width)
        self.classes = nn.Embedding(CLASS_VOCAB + 1, width)
        self.state = nn.Embedding(3, width)
        self.noise = NoiseEmbedding(noise_dim)
        self.time = nn.Linear(noise_dim, width)
        self.depth = shape['layers']
        blocks = [DualAxisBlock(width, shape['heads'], shape['ff'], length_scale, query_gate=query_gate) for _ in range(self.depth)]
        if loop:
            if not 0 < loop < self.depth or self.depth % loop:
                raise ValueError(f'loop {loop}: the number of shared blocks must divide the depth {self.depth}')
            blocks = blocks[:loop]
        self.blocks = nn.ModuleList(blocks)
        self.eval_depth = None
        self.compiled_trunk = None
        self.output_norm = nn.LayerNorm(width)
        self.checkpoint_blocks = False
        self.metric = nn.Sequential(nn.Linear(width, metric_hidden), nn.GELU(), nn.Linear(metric_hidden, metric_dim))
        self.query_diagonal = nn.Linear(width, metric_dim)
        nn.init.zeros_(self.query_diagonal.weight)
        nn.init.zeros_(self.query_diagonal.bias)
        self.log_bandwidth = nn.Parameter(torch.tensor(math.log(math.expm1(bandwidth))))
        self.register_buffer('temperature', torch.tensor(float(temperature)))
        self.residual = None
        if arm == 'edm' and residual:
            self.residual = nn.Sequential(nn.Linear(width + 1, width), nn.GELU(), nn.Linear(width, 1))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        self.config = dict(arm=arm, size=size, width=shape['width'], layers=shape['layers'], heads=shape['heads'], ff=shape['ff'], metric_dim=metric_dim, metric_hidden=metric_hidden, noise_dim=noise_dim, bandwidth=bandwidth, temperature=temperature, residual=residual, support=support, cell_tokens=cell_tokens, backbone='dual', stats=stats)
        if loop:
            self.config['loop'] = loop
        if length_scale:
            self.config['length_scale'] = True
        if query_gate:
            if not length_scale:
                raise ValueError('query_gate multiplies the length scale of the column attention: it needs length_scale')
            self.config['query_gate'] = True
        self.point_logn = None
        if point_logn:
            self.add_point_logn(point_logn)
        self.query_sharpness = None
        if query_sharpness:
            self.add_query_sharpness(query_sharpness)
        self.depth1 = self.depth
        self.stage2 = int(stage2 or 0)
        self.blocks2 = None
        if self.stage2:
            if not loop or self.stage2 < 0:
                raise ValueError('stage2: passes of a second LOOPED stage - it needs a looped trunk (loop)')
            self.blocks2 = nn.ModuleList([DualAxisBlock(width, shape['heads'], shape['ff'], length_scale, query_gate=query_gate) for _ in range(loop)])
            self.depth = self.depth1 + self.stage2 * loop
            self.config['stage2'] = self.stage2
        if sharpness_cap:
            if not length_scale or sharpness_cap < 1:
                raise ValueError('sharpness_cap: a bound >= 1 on the length factor of the column attention (it needs length_scale)')
            for block in list(self.blocks) + list(self.blocks2 or []):
                block.column_attention.cap = block.column_attention.length.cap = float(sharpness_cap)
            self.config['sharpness_cap'] = float(sharpness_cap)
        self.value_fourier = int(value_fourier or 0)
        self.value_frequencies = self.cat_frequencies = self.cat_value = None
        self.label_value = self.label_token = self.open_token = None
        if self.value_fourier:
            generator = torch.Generator().manual_seed(seed + 20261205)
            bound = 1.0 / math.sqrt(2 * self.value_fourier)

            def fourier():
                frequencies = nn.Parameter(torch.randn(self.value_fourier, generator=generator))
                linear = torch.nn.utils.skip_init(nn.Linear, 2 * self.value_fourier, width)
                with torch.no_grad():
                    linear.weight.copy_((2 * torch.rand(linear.weight.shape, generator=generator) - 1) * bound)
                    linear.bias.copy_((2 * torch.rand(linear.bias.shape, generator=generator) - 1) * bound)
                return (frequencies, linear)
            self.value_frequencies, self.value = fourier()
            self.cat_frequencies, self.cat_value = fourier()
            self.label_value = torch.nn.utils.skip_init(nn.Linear, 1, width, bias=False)
            with torch.no_grad():
                self.label_value.weight.copy_(2 * torch.rand(self.label_value.weight.shape, generator=generator) - 1)
            self.label_token = nn.Parameter(torch.randn(width, generator=generator))
            self.open_token = nn.Parameter(torch.randn(width, generator=generator))
            self.config['value_fourier'] = self.value_fourier

    def block_of(self, index):
        if self.blocks2 is None or index < self.depth1:
            return self.blocks[index % len(self.blocks)]
        return self.blocks2[(index - self.depth1) % len(self.blocks2)]

    def all_blocks(self):
        return list(self.blocks) + (list(self.blocks2) if self.blocks2 is not None else [])

    def init_stage2(self):
        if self.blocks2 is None:
            raise ValueError('init_stage2: the model has no second stage')
        with torch.no_grad():
            for new, old in zip(self.blocks2, self.blocks):
                new.load_state_dict(old.state_dict())
                for layer in (new.row_attention.out, new.column_attention.out, new.mlp[-1]):
                    layer.weight.zero_()
                    layer.bias.zero_()
        return self

    def add_point_logn(self, reference):
        self.logn = float(reference)
        self.point_logn = nn.Parameter(torch.tensor(1.0 / math.log(self.logn), device=self.log_bandwidth.device))
        self.config['point_logn'] = self.logn
        return self

    def add_query_sharpness(self, bound):
        if not bound > 1:
            raise ValueError(f'query sharpness: the bound must exceed 1 (got {bound})')
        self.sharpness_bound = float(bound)
        self.query_sharpness = nn.Linear(self.query_diagonal.in_features, 1).to(self.log_bandwidth.device)
        nn.init.zeros_(self.query_sharpness.weight)
        nn.init.zeros_(self.query_sharpness.bias)
        self.config['query_sharpness'] = self.sharpness_bound
        return self

    def add_length_scale(self):
        for block in self.all_blocks():
            attention = block.column_attention
            if attention.length is None:
                attention.length = LengthScale(attention.heads).to(attention.out.weight.device)
                with torch.no_grad():
                    attention.length.a.zero_()
                    attention.length.c.fill_(1.0)
        self.config['length_scale'] = True
        return self

    def add_query_gate(self):
        for block in self.all_blocks():
            attention = block.column_attention
            if attention.length is None:
                raise ValueError('add_query_gate: the model has no length scale')
            if attention.length.gate is None:
                attention.length.add_gate(attention.dim)
        self.config['query_gate'] = True
        return self

    def compile_trunk(self, backend='inductor', variants=64):
        import torch._dynamo
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, variants)
        blocks, depth = (self.blocks, self.depth)
        if self.blocks2 is None:

            def trunk(x):
                for index in range(depth):
                    x = blocks[index % len(blocks)](x, None, False)
                return x
        else:
            blocks2, depth1 = (self.blocks2, self.depth1)

            def trunk(x):
                for index in range(depth1):
                    x = blocks[index % len(blocks)](x, None, False)
                for index in range(depth - depth1):
                    x = blocks2[index % len(blocks2)](x, None, False)
                return x
        self.compiled_trunk = torch.compile(trunk, dynamic=True, backend=backend)
        self.compiled_context = None
        if self.blocks2 is None and self.support == 'context':

            def trunk_context(x, marker):
                keys = marker.shape[0]
                for index in range(depth):
                    x = blocks[index % len(blocks)](x, keys, False)
                return x
            self.compiled_context = torch.compile(trunk_context, dynamic=True, backend=backend)
    WARM_SHAPES = tuple(((b, r, c) for b in (2, 1) for r, c in ((256, 9), (256, 8), (257, 9), (257, 8), (1023, 17), (1023, 16), (1024, 17), (1024, 16))))

    def warm_trunk(self):
        import time
        if self.compiled_trunk is None:
            raise RuntimeError('warm_trunk: compile_trunk first')
        device = self.value.weight.device
        training = self.training
        self.train()
        seconds = []
        for b, r, c in self.WARM_SHAPES:
            generator = torch.Generator(device=device).manual_seed(b * 1000000 + r * 100 + c)
            values = torch.randn(b, r, c, device=device, generator=generator)
            level = torch.zeros(b, r, 2, device=device)
            level[:, r // 2:, 1] = 0.5
            values[:, r // 2:, -1] = torch.nan
            categorical = torch.zeros(b, c, dtype=torch.bool, device=device)
            start = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                layout = dict(first_query=r // 2, context_rows=r // 2) if self.support == 'context' else {}
                out = self(values, categorical, level, recompute=False, **layout)
            out['mean'].float().square().mean().backward()
            if device.type == 'cuda':
                torch.cuda.synchronize()
            seconds.append(round(time.perf_counter() - start, 1))
        self.zero_grad(set_to_none=True)
        self.train(training)
        return seconds

    def class_entries(self, values, finite):
        codes = torch.nan_to_num(values).round().long().clamp(0, CLASS_VOCAB - 1)
        if self.training:
            b, _, c = values.shape
            permutation = torch.rand(b * c, CLASS_VOCAB, device=values.device).argsort(-1).flatten()
            column = (torch.arange(b, device=values.device)[:, None] * c + torch.arange(c, device=values.device))[:, None, :]
            codes = permutation[column * CLASS_VOCAB + codes]
        return torch.where(finite, codes, CLASS_VOCAB)
    lean = None

    def context_mean(self, values, categorical, keys):
        finite = torch.isfinite(values[:, :keys])
        is_cat = categorical[:, None, :].expand_as(values[:, :keys])
        observed = torch.where(finite & ~is_cat, values[:, :keys], torch.nan).float()
        return torch.nan_to_num(observed.nanmean(1, keepdim=True), nan=0.0)

    @torch.no_grad()
    def encode_lean(self, values, categorical, level, corrupted, keys, types):
        b, rows, c = values.shape
        if self.value_frequencies is None or self.blocks2 is not None:
            raise ValueError('lean: a one-stage model built with value_fourier')
        columns = getattr(self, 'lean_columns', None)
        if columns is None:
            raise ValueError('lean: the readout of chosen columns (columns=), as every prediction asks for')
        dtype = self.lean.get('dtype', torch.float32)
        mean = self.context_mean(values, categorical, keys)
        x = torch.empty((b, rows, c, self.output_norm.normalized_shape[0]), dtype=dtype, device=values.device)
        step = max(1, DualAxisBlock.PIECE_CELLS // (b * c))
        for i in range(0, rows, step):
            x[:, i:i + step] = self.embed(values[:, i:i + step], categorical, level[:, i:i + step], corrupted[:, i:i + step], None, keys, types, mean=mean).to(dtype)
        depth = self.depth
        if self.eval_depth:
            if len(self.blocks) == self.depth or self.eval_depth % len(self.blocks):
                raise ValueError('eval_depth: a looped model, and a multiple of its number of blocks')
            depth = self.eval_depth
        context = None if keys >= rows else keys
        self.recomputing = False
        for index in range(depth):
            self.application = index
            self.block_of(index).forward_lean(x, context)
        self._lean_sliced = True
        return self.output_norm(x[:, :, columns].float())

    def encode(self, values, categorical, level, corrupted, noised, keys, *, recompute, isolate=False, types=None):
        rows = values.shape[1]
        if self.lean and (not self.training) and (not isolate) and (noised is None) and (values.shape[0] * rows * values.shape[2] > self.lean.get('cells', 0)):
            return (self.encode_lean(values, categorical, level, corrupted, keys, types), None, None)
        batch, columns = (values.shape[0], values.shape[2])
        if not self.training and noised is None and self.value_frequencies is not None and (not torch.is_grad_enabled()) and (batch * rows * columns > DualAxisBlock.LEAN_CELLS):
            mean = self.context_mean(values, categorical, keys)
            step = max(1, DualAxisBlock.PIECE_CELLS // (batch * columns))
            first = self.embed(values[:, :step], categorical, level[:, :step], corrupted[:, :step], None, keys, types, mean=mean)
            x = first.new_empty((batch, rows) + tuple(first.shape[2:]))
            x[:, :step] = first
            del first
            for i in range(step, rows, step):
                x[:, i:i + step] = self.embed(values[:, i:i + step], categorical, level[:, i:i + step], corrupted[:, i:i + step], None, keys, types, mean=mean)
        else:
            x = self.embed(values, categorical, level, corrupted, noised, keys, types)
        return self.run_trunk(x, rows, keys, recompute, isolate)

    def embed(self, values, categorical, level, corrupted, noised, keys, types, mean=None):
        finite = torch.isfinite(values)
        is_cat = categorical[:, None, :].expand_as(values)
        numeric = torch.where(finite & ~is_cat, values, 0.0).float()[..., None]
        if self.value_frequencies is not None:
            if mean is None:
                observed = torch.where(finite & ~is_cat, values, torch.nan).float()[:, :keys]
                mean = torch.nan_to_num(observed.nanmean(1, keepdim=True), nan=0.0)
            numeric = torch.where(finite & ~is_cat, values.float(), mean.expand(values.shape))[..., None]
        if self.value_frequencies is not None:
            angle = numeric * self.value_frequencies.float()
            token = self.value(torch.cat((angle.sin(), angle.cos()), -1))
            angle = numeric * self.cat_frequencies.float()
            other = self.cat_value(torch.cat((angle.sin(), angle.cos()), -1))
            kind = torch.zeros_like(categorical) if types is None else types.to(categorical.device).bool()
            token = torch.where(kind[:, None, :, None], other, token)
            numeric = torch.cat((token[:, :, :-1], self.label_value(numeric[:, :, -1]).to(token.dtype)[:, :, None]), 2)
        else:
            if types is not None:
                raise ValueError('types: for a model built with value_fourier')
            numeric = self.value(numeric)
        x = torch.where(is_cat[..., None], self.classes(self.class_entries(values, finite & is_cat)), numeric)
        if self.value_frequencies is None:
            state = (~finite).long()
            if noised is not None:
                state = torch.where(noised, 2, state)
            x = x + self.state(state)
            target = (state > 0) & corrupted[..., None]
        else:
            if noised is not None:
                raise ValueError('a model built with value_fourier is a mask-arm prediction model')
            empty = ~finite
            label = torch.arange(values.shape[2], device=values.device) == values.shape[2] - 1
            x = x + self.state((empty & ~label).long())
            mark = self.label_token.to(x.dtype) + empty[:, :, -1, None].to(x.dtype) * self.open_token.to(x.dtype)
            x = torch.cat((x[:, :, :-1], x[:, :, -1:] + mark[:, :, None]), 2)
            target = empty & label & corrupted[..., None]
        phi = self.noise(level, corrupted)
        return x + self.time(phi.to(x.dtype))[:, :, None] * target[..., None].to(x.dtype)

    def run_trunk(self, x, rows, keys, recompute, isolate):
        context = None if keys >= rows else keys
        depth = self.depth
        if self.compiled_trunk is not None and self.training and (not isolate) and (not recompute) and (not self.checkpoint_blocks):
            if context is None:
                return (self.output_norm(self.compiled_trunk(x)), None, None)
            if getattr(self, 'compiled_context', None) is not None:
                return (self.output_norm(self.compiled_context(x, x.new_empty(int(context)))), None, None)
        if self.eval_depth and (not self.training):
            if self.blocks2 is not None:
                raise ValueError('eval_depth is not defined for a model with a second stage')
            if len(self.blocks) == self.depth or self.eval_depth % len(self.blocks):
                raise ValueError('eval_depth: a looped model, and a multiple of its number of blocks')
            depth = self.eval_depth
        self.recomputing = bool(recompute or (self.checkpoint_blocks and torch.is_grad_enabled()))
        for index in range(depth):
            if self.recomputing:
                x = torch.utils.checkpoint.checkpoint(self.apply_block, index, x, context, isolate, use_reentrant=False)
            else:
                x = self.apply_block(index, x, context, isolate)
        if not self.training and (not torch.is_grad_enabled()) and getattr(self, 'lean_columns', None) is not None and (not getattr(self, '_lean_sliced', True)) and (x.shape[0] * x.shape[1] * x.shape[2] > DualAxisBlock.LEAN_CELLS):
            x = x[:, :, self.lean_columns]
            self._lean_sliced = True
        return (self.final_norm(x), None, None)
    NORM_ELEMENTS = 1 << 28

    def final_norm(self, x):
        if self.training or x.numel() <= self.NORM_ELEMENTS:
            return self.output_norm(x)
        rows = max(1, self.NORM_ELEMENTS // max(1, x.numel() // x.shape[1]))
        first = self.output_norm(x[:, :rows])
        out = first.new_empty((x.shape[0], x.shape[1]) + tuple(x.shape[2:]))
        out[:, :rows] = first
        for i in range(rows, x.shape[1], rows):
            out[:, i:i + rows] = self.output_norm(x[:, i:i + rows])
        return out

    def apply_block(self, index, x, context, isolate):
        self.application = index
        return self.block_of(index)(x, context, isolate)

    def cell_hidden(self, tokens, state, phi):
        return [tokens]

def build(arm, config):
    config = dict(config)
    if config.get('backbone') != 'dual':
        raise ValueError('this release holds the dual-axis backbone only')
    return DualAxisDiffusion(arm, **config)
