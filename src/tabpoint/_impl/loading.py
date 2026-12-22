# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import json
from pathlib import Path

def load_model(checkpoint, weights='ema', device='cuda'):
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from .trunk import build
    folder = Path(checkpoint)
    if not (folder / 'config.json').is_file() or not (folder / 'model.safetensors').is_file():
        raise FileNotFoundError(f'{checkpoint}: a TabPOINT weights folder holds config.json and model.safetensors')
    card = json.loads((folder / 'config.json').read_text())
    if card.get('model_type') != 'tabpoint':
        raise ValueError(f'{checkpoint}: not a TabPOINT weights folder')
    config = dict(card['model'])
    import torch
    # building the network seeds torch's generators for its (overwritten) initial weights: the caller's generators stay as they were
    # (the GPU generators too when CUDA is in use; a CPU load does not start CUDA for it)
    on_gpu = torch.cuda.is_available() and (torch.cuda.is_initialized() or str(device).startswith('cuda'))
    with torch.random.fork_rng(devices=range(torch.cuda.device_count()) if on_gpu else []):
        model = build(config.pop('arm'), config)
    model.load_state_dict(load_file(str(folder / 'model.safetensors')), strict=True)
    return (model.to(device).eval(), dict(arm=card['model']['arm'], step=card.get('label') or None))
