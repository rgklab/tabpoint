# Generated from the evaluation code that produced the reported results; extended with the entry of the fused Triton kernels (fast_kernels.py).
from ._runtime import SETTINGS, _log
import time
import torch
STATE = dict(rounds=0, eager=0, slow_calls=[], function=None, min_cells=0, cudnn_blocks=0, fast_triton=0)

def install(model, min_cells=0, backend='inductor', compiled=True, cudnn_rows=0, eager_from_context=0):
    from . import trunk as dual
    from . import fast_kernels as fk
    from torch.nn.attention import SDPBackend, sdpa_kernel
    blocks = model.blocks
    count = len(blocks)
    STATE.update(rounds=0, eager=0, slow_calls=[], function=None, min_cells=int(min_cells), cudnn_blocks=0, fast_triton=0)
    cudnn_first = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def round_context(x, marker):
        keys = marker.shape[0]
        for index in range(count):
            x = blocks[index](x, keys, False)
        return x
    STATE['function'] = None

    def compiled_function():
        if STATE['function'] is None:
            STATE['function'] = torch.compile(round_context, dynamic=True, backend=backend)
        return STATE['function']
    original_run_trunk = getattr(dual.DualAxisDiffusion, '_orig_run_trunk', dual.DualAxisDiffusion.run_trunk)
    original = getattr(dual.DualAxisDiffusion, '_orig_apply_block', dual.DualAxisDiffusion.apply_block)
    dual.DualAxisDiffusion._orig_run_trunk = original_run_trunk
    dual.DualAxisDiffusion._orig_apply_block = original

    def kernel(rows, call):
        if cudnn_rows and rows >= cudnn_rows and (not torch.is_grad_enabled()):
            STATE['cudnn_blocks'] += 1
            with sdpa_kernel(cudnn_first, set_priority=True):
                return call()
        return call()

    use_fast_triton = compiled and fk.HAS_TRITON and SETTINGS.get('POINT_FAST_TRITON', '1') != '0'

    def run_trunk(self, x, rows, keys, recompute, isolate):
        context = None if keys >= rows else keys
        if use_fast_triton and (not STATE.get('triton_disabled')) and self is model and (not recompute) and (not (eager_from_context and context is not None and context >= eager_from_context)) and fk.can_run(self, x, context, isolate):
            depth = self.depth
            if self.eval_depth and (not self.training):
                if self.blocks2 is not None:
                    raise ValueError('eval_depth is not defined for a model with a second stage')
                if len(self.blocks) == self.depth or self.eval_depth % len(self.blocks):
                    raise ValueError('eval_depth: a looped model, and a multiple of its number of blocks')
                depth = self.eval_depth
            self.recomputing = False
            try:
                out = fk.run_fast_trunk(self, x, context, depth)
                STATE['fast_triton'] += 1
                STATE['rounds'] += depth // max(1, count)
                return (out, None, None)
            except torch.OutOfMemoryError:
                raise
            except Exception as error:
                import warnings
                STATE['triton_disabled'] = True
                warnings.warn(f"tabpoint: fused Triton kernels failed on this machine ({type(error).__name__}: {error}); falling back to standard path (same results up to rounding)", RuntimeWarning)
        return original_run_trunk(self, x, rows, keys, recompute, isolate)

    def apply_block(self, index, x, context, isolate):
        b, r, c, d = x.shape
        plain = compiled and (not STATE.get('disabled')) and self is model and (not self.training) and (context is not None) and (not isolate) and (not torch.is_grad_enabled()) and (STATE['min_cells'] <= b * r * c <= dual.DualAxisBlock.LEAN_CELLS) and (getattr(self, 'blocks2', None) is None) and (not (eager_from_context and context >= eager_from_context))
        if not plain:
            STATE['eager'] += 1
            return kernel(r, lambda: original(self, index, x, context, isolate))
        if index % count:
            return x
        self.application = index
        start = time.perf_counter()
        try:
            function = compiled_function()
            out = kernel(r, lambda: function(x, x.new_empty(int(context))))
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            import warnings
            STATE['disabled'] = True
            warnings.warn(f"tabpoint: torch.compile failed on this machine ({type(error).__name__}); the network runs uncompiled from now on (same results up to rounding)", RuntimeWarning)
            return kernel(r, lambda: original(self, index, x, context, isolate))
        seconds = time.perf_counter() - start
        if seconds > 3.0:
            STATE['slow_calls'].append((round(seconds, 1), b * r * c))
        STATE['rounds'] += 1
        return out
    dual.DualAxisDiffusion.run_trunk = run_trunk
    dual.DualAxisDiffusion.apply_block = apply_block
    _log(f'[compiled_round] evaluation forwards: ' + ('fused Triton kernels (all sizes)' if use_fast_triton else (f"tables of {STATE['min_cells']:,} .. {dual.DualAxisBlock.LEAN_CELLS:,} cells run one compiled round at a time ({count} blocks per round)" + (f', contexts below {eager_from_context:,} rows' if eager_from_context else '') if compiled else 'eager')) + (f'; cuDNN attention first for tables of >= {cudnn_rows:,} rows' if cudnn_rows else ''))
    return compiled_function
