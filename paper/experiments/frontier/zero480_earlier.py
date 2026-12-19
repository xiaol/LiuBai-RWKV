"""Export earlier 480103 nulls only if the same replay reproduces the installed S96 exactly.

Run from src with PYTHONPATH=. and the project Python. Stream one layer at a time
to keep the replay small. Preserve the original batch, precision and token order.
"""
from pathlib import Path
import json
import numpy as np
import torch
from tools import gen_song as g
from vae.cfg_null import _sha


@torch.inference_mode()
def main():
    ckpt = Path('../ckpt/M_ema_s480000.pt').resolve()
    zero = ckpt.parent.parent/'paper1-480k/zero480'
    ref = g.load_reference(ckpt, 480000, 'auto')
    info = ref['info']
    if (info['seed'], info['blocks'], info['text_tokens']) != (480103, 96, 0):
        raise ValueError('Expected installed no-text 480103 S96')
    origin = zero/'b0'
    songs = json.loads((origin/'gen.json').read_text())['songs'][5:]
    files = [(origin/s['file']).with_suffix('.lat.npy') for s in songs]
    if len(files) != 5 or songs[2]['seed'] != 480103 or _sha(files[2]) != info['source_sha256']:
        raise ValueError('Original no-text batch or source mismatch')
    sd = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
    with torch.device('meta'):
        model = g.LiuBaiH(lora=0, blk=8, n_mark=g.N_MARK, n_stanza=True)
    model.load_state_dict(sd['M'], assign=True)
    model.requires_grad_(False).eval().bfloat16()
    captures = {16: [], 48: [], 96: []}
    n = len(files)
    z = torch.tensor(np.stack([np.load(f)[:96*8] for f in files]), device='cuda')
    z = ((z-sd['lat_m'].float().cuda())/sd['lat_s'].float().cuda()).reshape(n, 96, model.D)
    window = torch.full((n, model.wb+model.wf), g.NULL, dtype=torch.long, device='cuda')
    for layer in (model.inp, model.win, model.wl, model.wx, model.wz):
        layer.cuda()
    # Each causal layer only needs the preceding layer's outputs and first-layer values.
    with torch.autocast('cuda', dtype=torch.bfloat16):
        kind = model.kind.weight[0].cuda()
        win = model.win((model.lemb(window)+model.wpos.cuda()).flatten(1).bfloat16())
        tokens = [model.bos.cuda().expand(n, -1)]
        tokens.extend(model.inp(z[:, j].contiguous().bfloat16()) for j in range(96))
        xs = [(x + kind + win)[:, None] for x in tokens]
        vf = [None]*len(xs)
        for l, (block, saved) in enumerate(zip(model.blocks, ref['cache'], strict=True)):
            block.cuda()
            cache = {k: torch.zeros_like(v.expand(n, *v.shape[1:]), device='cuda') for k,v in saved.items()}
            for j in range(len(xs)):
                xs[j], vf[j] = block.step_a(xs[j], vf[j], cache)
                if j in captures:
                    captures[j].append({k:v[2:3].cpu().clone() for k,v in cache.items()})
            for k,v in saved.items():
                if not torch.equal(captures[96][-1][k], v):
                    raise ValueError(f'S96 mismatch at layer {l}, field {k}')
            block.to('meta')
            if (l+1) % 8 == 0:
                print(f'{l+1} layers verified', flush=True)
    for length in (16, 48):
        cache = captures[length]
        if not all(v.isfinite().all() for layer in cache for v in layer.values()):
            raise ValueError('Non-finite state')
        meta = {k:info[k] for k in ('format','step','seed','checkpoint_sha256','source_sha256','text_tokens')}
        meta.update(blocks=length, parent_sha256=info['state_sha256'])
        dst = zero/'guided/screen'/f'480103-s{length}.pt'
        tmp = dst.with_suffix('.tmp')
        torch.save(dict(info=meta, cache=cache), tmp)
        tmp.replace(dst)
        print(dst, _sha(dst))
    print('Peak allocated MiB', torch.cuda.max_memory_allocated()/2**20)


if __name__ == '__main__':
    main()
