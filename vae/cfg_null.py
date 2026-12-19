"""Optional per-checkpoint RWKV reference for classifier-free song guidance."""
from pathlib import Path
import hashlib
import os
from functools import lru_cache

import torch
import numpy as np


@lru_cache(maxsize=4)
def _digest(path, size, mtime_ns, ctime_ns):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _sha(path):
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def load_reference(ckpt, step, mode=None):
    """Auto uses a sibling snapshot only on the checkpoint it was made from."""
    mode = mode or os.environ.get('LIUBAI_CFG_NULL', 'auto')
    if mode == 'request':
        return None
    if mode != 'auto':
        raise ValueError('LIUBAI_CFG_NULL must be auto or request')
    model = Path(ckpt).resolve()
    path = model.with_suffix('.null.pt')
    if not path.exists():
        return None
    snapshot = torch.load(path, map_location='cpu', weights_only=True)
    info = snapshot['info']
    if (info['format'] != 'liubai-null-v1' or info['step'] != step
            or info['checkpoint_sha256'] != _sha(model)):
        raise ValueError(f'CFG reference does not match checkpoint: {path}')
    snapshot['info'] = dict(info, state_sha256=_sha(path))
    return snapshot


def load_earlier_reference(ckpt, reference, blocks):
    """Read a shorter replay of the installed snapshot's original no-text history."""
    origin = reference['info']
    if not 0 < blocks < origin['blocks']:
        raise ValueError('Fade target must have fewer positive warm-up blocks than the opening snapshot')
    source = Path(ckpt).resolve().with_suffix('.null.pt').resolve()
    path = source.with_name(f'{source.stem}-s{blocks}.pt')
    snapshot = torch.load(path, map_location='cpu', weights_only=True)
    info = snapshot['info']
    keys = ('format', 'step', 'checkpoint_sha256', 'seed', 'source_sha256', 'text_tokens')
    if (any(info.get(k) != origin[k] for k in keys) or info.get('blocks') != blocks
            or info.get('parent_sha256') != origin['state_sha256']):
        raise ValueError(f'CFG fade target does not match opening history: {path}')
    for saved, earlier in zip(reference['cache'], snapshot['cache'], strict=True):
        if saved.keys() != earlier.keys() or any(
                v.shape != earlier[k].shape or v.dtype != earlier[k].dtype for k,v in saved.items()):
            raise ValueError(f'CFG fade target has incompatible cache: {path}')
    snapshot['info'] = dict(info, state_sha256=_sha(path))
    return snapshot


def inject_reference(cache, rows, reference):
    """Replace only the null rows, once AFTER audio BOS, before the first flow read."""
    if reference is None:
        return
    for live, saved in zip(cache, reference['cache'], strict=True):
        if live.keys() != saved.keys():
            raise ValueError('Incompatible CFG cache fields')
        for key, tensor in live.items():
            value = saved[key]
            if tensor.shape[0] != 2*rows or value.shape != tensor[:1].shape or value.dtype != tensor.dtype:
                raise ValueError(f'Incompatible CFG cache tensor {key}')
            tensor[rows:].copy_(value.to(tensor.device))


class SongFade:
    """Measure progress after the opening independently for each take."""
    def __init__(self, songs, start, block_seconds, pairs=False):
        self.start = start
        self.block_seconds = block_seconds
        self.first = None
        self.length = np.array([len(s['ids']) for s in songs], dtype=np.int64)
        self.blocks = np.array([s['NB'] for s in songs], dtype=np.int64)
        self.active = (self.blocks - 1) * block_seconds >= start
        if pairs:
            self.active[::2] = False
        self.songs = songs
        for s, length, active in zip(songs, self.length, self.active):
            s['null_fade_end'] = None
            s['null_fade_mode'] = ('cursor' if length else 'duration') if active else 'fixed'

    def progress(self, i, cursor, advance):
        # Use the first block starting at or after the requested time. The
        # sampled advance already describes where this block will end.
        if i * self.block_seconds < self.start:
            return None
        if self.first is None:
            self.first = np.array(cursor, copy=True)
            self.active &= (self.length == 0) | (self.first < self.length)
            for s, active in zip(self.songs, self.active):
                if not active:
                    s['null_fade_mode'] = 'fixed'
        lyric = (cursor + advance - self.first) / np.maximum(1, self.length - self.first)
        elapsed = (i + 1) * self.block_seconds - self.start
        span = self.blocks * self.block_seconds - self.start
        duration = elapsed / np.where(span > 0, span, 1.)
        p = np.where(self.length > 0, lyric, duration)
        p = np.where(self.active, np.clip(p, 0., 1.), 0.)
        for r in np.flatnonzero((p >= 1) & (i < self.blocks)):
            song = self.songs[r]
            if song['null_fade_end'] is None:
                song['null_fade_end'] = round((i + 1) * self.block_seconds, 6)
        return p


class NullFade:
    """Track a second null on the current audio. Mix velocities, never recurrent matrices."""
    main_block = None
    main_only = False

    @property
    def flow_copies(self):
        if self.main_only:
            return 2
        return 4 if self.main_block is not None else 3

    def __init__(self, model, device, requests, start, end, pairs=False, target=None, schedule=None):
        self.start, self.end, self.pairs = start, end, pairs
        self.done = False
        self.schedule = schedule
        self.rows = len(requests)
        self.has_bos = target is not None
        if self.main_only:
            # No incoming history until the requested capture block.
            self.shadow = []
        elif target is not None:
            # Post-BOS shifts may be float32 under autocast even when empty
            # model caches use bfloat16. Preserve the saved precision.
            self.shadow = [{k: v.to(device).expand(self.rows, *v.shape[1:]).clone()
                            for k, v in layer.items()} for layer in target['cache']]
        else:
            prefills = {ids: model.cache_init(1, device, torch.tensor([ids], device=device) % model.emb.num_embeddings)
                        for ids in dict.fromkeys(map(tuple, requests))}
            states = [prefills[tuple(ids)] for ids in requests]
            self.shadow = [{k: torch.cat([s[l][k] for s in states]) for k in layer}
                           for l, layer in enumerate(states[0])]
        self.weight = torch.ones(self.rows, 1, device=device)
        if pairs:
            self.weight[::2] = 0

    def step(self, model, cache, seconds, previous, window, *, block=None, cursor=None, advance=None, main_window=None):
        """Call after the ordinary hidden update, including at BOS. Retire the extra cache after handoff."""
        # Saved references already contain the audio start update.
        if previous is not None or not self.has_bos:
            model.step_hidden(None if previous is None else previous[:self.rows], window, self.shadow)
        if self.schedule is not None:
            p = self.schedule.progress(block, cursor, advance)
            if p is None:
                return None
            pending = self.schedule.active & (p < 1) & (block < self.schedule.blocks)
            if pending.any():
                w = p*p*(3 - 2*p)
                return self.weight.new_tensor(w[:, None])
            take = torch.as_tensor(np.flatnonzero(p >= 1), device=self.weight.device)
        elif seconds <= self.start:
            return None
        elif seconds >= self.end:
            take = slice(1, None, 2) if self.pairs else slice(None)
        else:
            t = (seconds - self.start) / (self.end - self.start)
            return self.weight * (t*t*(3 - 2*t))
        for live, shadow in zip(cache, self.shadow, strict=True):
            for key, value in live.items():
                value[self.rows:][take] = shadow[key][take]
        self.done = True
        del self.shadow
        return None

    def join(self, cache, dest=None):
        if dest is not None:
            for live, shadow, layer in zip(cache, self.shadow, dest, strict=True):
                for key, value in live.items():
                    layer[key][:len(value)].copy_(value)
                    layer[key][len(value):].copy_(shadow[key])
            return dest
        return [{k: torch.cat([value, shadow[k]]) for k, value in live.items()}
                for live, shadow in zip(cache, self.shadow, strict=True)]


class RepeatingNullFade(NullFade):
    """Refresh a saved null, a song's own conditional history, or both together."""

    def __init__(self, model, device, target, schedule, fade_seconds=50., period=50.,
                 main_seconds=None, main_pairs=False):
        if not schedule.block_seconds <= fade_seconds <= period < float('inf'):
            raise ValueError("Fade must span at least one audio block and fit within the repeat interval")
        self.period = period
        self.fade_seconds = fade_seconds
        self.main_only = target is None
        if self.main_only and (main_seconds is None or main_pairs):
            raise ValueError("Without a null target, every active take needs a main snapshot")
        self.prefix = 'main_fade_' if self.main_only else 'null_fade_'
        super().__init__(model, device, [None]*len(schedule.songs), schedule.start, None,
                         target=target, schedule=schedule)
        self.initial = [{k: v[:1].clone() for k,v in layer.items()} for layer in self.shadow]
        if main_seconds is not None:
            if not schedule.block_seconds <= main_seconds < self.start:
                raise ValueError("Main snapshot must precede the first fade")
            self.main_block = int(np.ceil(main_seconds / schedule.block_seconds - 1e-9))
            if self.main_block * schedule.block_seconds >= self.start:
                raise ValueError("Main snapshot rounds up to the first fade")
            self.main_enabled = schedule.active.copy()
            if main_pairs:
                self.main_enabled[::2] = False
            self.main_mask = self.weight.new_tensor(self.main_enabled[:, None])
        self.cycle = -1
        for song in schedule.songs:
            if self.main_only:
                for field in ('end', 'mode'):
                    song[self.prefix + field] = song.pop('null_fade_' + field)
            song[self.prefix + 'cycles'] = 0

    def step(self, model, cache, seconds, previous, window, *, block, cursor, advance,
             main_window=None):
        plan = self.schedule
        if block == self.main_block:
            # After step_hidden(i), the cache has consumed generated blocks [0,i).
            # Freeze independent per-take copies, in [main, null] order like the live cache.
            if self.main_only:
                self.shadow = [{k: v.clone() for k,v in layer.items()} for layer in cache]
            else:
                self.shadow = [{k: torch.cat([v[:self.rows], null[k]]) for k, v in live.items()}
                               for live, null in zip(cache, self.shadow, strict=True)]
            self.initial = [{k: v.clone() for k, v in layer.items()} for layer in self.shadow]
            for song, enabled in zip(plan.songs, self.main_enabled):
                if enabled:
                    song['main_snapshot_time'] = round(seconds, 6)
        if seconds < self.start:
            return None
        # Anchor boundaries to absolute time, avoiding drift from rounding each interval to blocks.
        cycle = int((seconds - self.start) // self.period)
        start = self.start + cycle * self.period
        if seconds >= start + self.fade_seconds:
            # The promoted null continues in the ordinary live cache during the hold.
            plan.active &= np.where(plan.length > 0, cursor + advance < plan.length, block + 1 < plan.blocks)
            if not plan.active.any():
                self.done = True
                del self.shadow, self.initial
            return None
        if cycle != self.cycle:
            self.cycle = cycle
            self.first = cursor.copy()
            plan.active &= (block < plan.blocks) & ((plan.length == 0) | (cursor < plan.length))
            for r in range(self.rows):
                if plan.active[r]:
                    plan.songs[r][self.prefix + 'cycles'] += 1
                elif cycle == 0:
                    plan.songs[r][self.prefix + 'mode'] = 'fixed'
            if cycle:
                for shadow, initial in zip(self.shadow, self.initial, strict=True):
                    for k, v in shadow.items():
                        v.copy_(initial[k])
        if not plan.active.any():
            self.done = True
            del self.shadow, self.initial
            return None
        # Each fresh state includes BOS already. Consume the preceding audio block once.
        if self.main_only:
            model.step_hidden(previous, main_window, self.shadow)
        elif self.main_block is None:
            model.step_hidden(previous[:self.rows], window, self.shadow)
        else:
            model.step_hidden(previous, torch.cat([main_window, window]), self.shadow)
        end = (block + 1) * plan.block_seconds
        elapsed = end - start
        # Shorten the last instrumental cycle. For lyrics, use the remaining
        # cursor progress if it reaches the last letter before the fade ends.
        span = np.where(plan.length == 0, np.minimum(self.fade_seconds, plan.blocks * plan.block_seconds - start),
                        self.fade_seconds)
        time_progress = elapsed / np.where(span > 0, span, 1.)
        lyric_progress = (cursor + advance - self.first) / np.maximum(1, plan.length - self.first)
        finished = np.where(plan.length > 0, cursor + advance >= plan.length, block + 1 >= plan.blocks)
        boundary = end >= start + self.fade_seconds
        promote = plan.active & (finished | boundary)
        if promote.any():
            dual = self.main_block is not None and not self.main_only
            select = np.concatenate([promote & self.main_enabled, promote]) if dual else promote
            take = torch.as_tensor(np.flatnonzero(select), device=self.weight.device)
            for live, shadow in zip(cache, self.shadow, strict=True):
                for k, v in live.items():
                    dest = v if self.main_block is not None else v[self.rows:]
                    dest[take] = shadow[k][take]
            for r in np.flatnonzero(promote):
                plan.songs[r][self.prefix + 'end'] = round(end, 6)
            plan.active &= ~finished
            if not plan.active.any():
                self.done = True
                del self.shadow, self.initial
                return None
        if boundary and self.fade_seconds < self.period:
            return None
        # Promoted rows now read the new state from the live cache. Keeping
        # the same batch shape through a cycle boundary avoids recapturing CUDA graphs.
        p = np.where(plan.active & ~promote, np.maximum(time_progress, lyric_progress), 0.).clip(0., 1.)
        return self.weight.new_tensor((p*p*(3 - 2*p))[:, None])
