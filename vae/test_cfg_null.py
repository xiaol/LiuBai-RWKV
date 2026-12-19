"""Tests for one-time CFG reference initialization with no GPU."""
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from vae.cfg_null import inject_reference, load_reference


class TestNullReference(unittest.TestCase):
    def test_snapshot_lookup(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp)/"test.pt"
            model.write_bytes(b"weights")
            self.assertIsNone(load_reference(model, 8, "auto"))
            info = dict(format="liubai-null-v1", step=8, seed=123,
                        checkpoint_sha256=hashlib.sha256(b"weights").hexdigest())
            torch.save(dict(info=info, cache=[]), model.with_suffix(".null.pt"))
            self.assertIsNone(load_reference(model, 8, "request"))
            self.assertEqual(load_reference(model, 8, "auto")["info"]["seed"], 123)
            with self.assertRaises(ValueError):
                load_reference(model, 9, "auto")
            model.write_bytes(b"other weights")
            with self.assertRaises(ValueError):
                load_reference(model, 8, "auto")

    def test_condition_and_rows_are_independent(self):
        live = [dict(S=torch.arange(8).view(4, 2), p1=torch.zeros(4, 2), p2=torch.zeros(4, 2))]
        old = {key: value.clone() for key, value in live[0].items()}
        saved = {key: torch.full_like(value[:1], 17) for key, value in old.items()}
        inject_reference(live, 2, None)
        for key, value in live[0].items():
            self.assertTrue(torch.equal(value, old[key]))
        inject_reference(live, 2, dict(cache=[saved]))
        for key, value in live[0].items():
            self.assertTrue(torch.equal(value[:2], old[key][:2]))
            self.assertTrue((value[2:] == 17).all())
            value[2].zero_()
            self.assertTrue((value[3] == 17).all())
            self.assertTrue((saved[key] == 17).all())


class TestNullFade(unittest.TestCase):
    def test_same_audio_replay_and_handoff(self):
        from vae.cfg_null import NullFade
        from vae.gated_rwkv7 import LiuBaiH
        torch.manual_seed(4)
        model = LiuBaiH(n_layer=2, C=128, vocab=100, dims=(16, 16, 16, 32), lora=8, dc=32, da=64).double().eval()
        from vae.cursor_lm import NULL
        with torch.no_grad():
            for p in model.parameters():
                if p.abs().sum() == 0:
                    p.normal_(std=.1)
            for paired in (True, False):
                tokens = [[2, 3], [2, 3], [6, 7], [6, 7]]
                fade = NullFade(model, 'cpu', tokens, 1., 3., pairs=paired)
                cache = model.cache_init(8, 'cpu')
                original = model.cache_init(8, 'cpu')
                request = model.cache_init(4, 'cpu', torch.tensor(tokens))
                window = torch.full((4, model.wb+model.wf), NULL)
                for i in range(5):
                    prev = torch.randn(4, model.D, dtype=torch.float64) if i else None
                    both = prev.repeat(2, 1) if i else None
                    for live in (cache, original):
                        model.step_hidden(both, window.repeat(2, 1), live)
                    model.step_hidden(prev, window, request)
                    if not fade.done:
                        w = fade.step(model, cache, i, both, window)
                        if i == 2:
                            self.assertEqual(w.flatten().tolist(), [0.,.5,0.,.5] if paired else [.5]*4)
                            joined = fade.join(cache)
                            for layer, expected in zip(joined, request):
                                for k, v in layer.items():
                                    torch.testing.assert_close(v[8:], expected[k])
                        else:
                            self.assertIsNone(w)
                    self.assertEqual(fade.done, i >= 3)
                    for live, orig, req in zip(cache, original, request):
                        for k, value in live.items():
                            expected = orig[k].clone()
                            if i >= 3:
                                select = slice(1,None,2) if paired else slice(None)
                                expected[4:][select] = req[k][select]
                            torch.testing.assert_close(value, expected)

    def test_null_weight_and_constant_guidance(self):
        from tools.gen_song import sample_flow_block
        x = torch.zeros(3, 1)
        def graph(inputs, time):
            self.assertEqual(len(inputs), len(time))
            return torch.tensor([[4.]]*3 + [[2.]]*3 + [[0.]]*3)[:len(time)]
        for solver in ('euler', 'midpoint'):
            for weight, expected in [(None, [5.,5.,5.]), (torch.tensor([[0.],[.5],[1.]]), [5.,5.5,6.])]:
                copies = 2 if weight is None else 3
                result = sample_flow_block(x, torch.linspace(0,1,5), solver, None, graph, None, None, None,
                                           None, lambda a:a.repeat(copies,1), 1.5, weight)
                self.assertEqual(result.flatten().tolist(), expected)


class TestSongFade(unittest.TestCase):
    def test_post_bos_precision_and_row_isolation(self):
        from vae.cfg_null import NullFade
        class Model:
            def cache_init(self, n, device):
                return [dict(p1=torch.zeros(n,1,dtype=torch.bfloat16))]
        saved = torch.tensor([[1.0001]], dtype=torch.float32)
        fade = NullFade(Model(), 'cpu', [None, None], 60., 90., target=dict(cache=[dict(p1=saved)]))
        shift = fade.shadow[0]['p1']
        self.assertEqual(shift.dtype, torch.float32)
        shift[0].zero_()
        torch.testing.assert_close(shift[1:], saved)
        self.assertGreater(saved.item(), 1.)

    def test_per_take_cursor_and_duration(self):
        import numpy as np
        from vae.cfg_null import SongFade
        songs = [dict(ids=list(range(n)), NB=b) for n,b in [(100,500), (80,500), (0,375), (0,187), (6,500)]]
        schedule = SongFade(songs, 60., .32)
        cs = np.array([40, 60, 0, 0, 6])
        advance = np.array([0, 0, 0, 0, 0])
        self.assertIsNone(schedule.progress(187, cs, advance))
        p = schedule.progress(188, cs, advance)
        np.testing.assert_allclose(p, [0,0,.48/60,0,0])
        cs[:2] = [70, 79]
        advance[1] = 1
        p = schedule.progress(200, cs, advance)
        np.testing.assert_allclose(p, [.5,1,4.32/60,0,0])
        cs[1] += 1
        advance[1] = 0
        self.assertEqual(schedule.progress(202, cs, advance)[0], .5)
        advance[0] = 30
        np.testing.assert_allclose(schedule.progress(374, cs, advance), [1,1,1,0,0])
        self.assertEqual([s['null_fade_end'] for s in songs], [120.,64.32,120.,None,None])
        self.assertEqual([s['null_fade_mode'] for s in songs], ['cursor','cursor','duration','fixed','fixed'])

    def test_same_snapshot_history_and_paired_handoff(self):
        import numpy as np
        from vae.cfg_null import NullFade, SongFade
        class Model:
            def cache_init(self, n, device):
                return [dict(S=torch.zeros(n,1))]
            def step_hidden(self, prev, window, cache):
                assert prev is not None, 'extra BOS'
                cache[0]['S'].add_(prev)
        m = Model()
        target = dict(cache=[dict(S=torch.tensor([[16.]]))])
        songs = [dict(ids=list(range(10)), NB=100) for _ in range(4)]
        plan = SongFade(songs, 60., 1., pairs=True)
        fade = NullFade(m, 'cpu', [None]*4, 60., None, pairs=True, target=target, schedule=plan)
        cache = m.cache_init(8, 'cpu')
        cache[0]['S'][4:] = 96
        def step(i, pos, delta):
            prev = torch.arange(1.,5.)[:,None].repeat(2,1) if i else None
            return fade.step(m, cache, i, prev, None, block=i, cursor=np.array(pos), advance=np.array(delta))
        self.assertIsNone(step(0, [0]*4, [0]*4))
        for i in range(1,60):
            self.assertIsNone(step(i, [0]*4, [0]*4))
        w = step(60, [2]*4, [8,8,8,2])
        self.assertEqual(w.flatten().tolist(), [0,1,0,.15625])
        self.assertFalse(fade.done)
        self.assertIsNone(step(61, [10,10,10,4], [0,0,0,6]))
        self.assertTrue(fade.done)
        self.assertEqual(cache[0]['S'].flatten().tolist(), [0,0,0,0,96,16+2*61,96,16+4*61])
        self.assertEqual(float(target['cache'][0]['S'].item()),16.)

    def test_earlier_reference_rejects_unrelated_sources(self):
        from vae.cfg_null import load_earlier_reference
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            origin = dict(format='liubai-null-v1', step=480000, seed=480103, blocks=96, text_tokens=0,
                          checkpoint_sha256='ckpt', source_sha256='src', state_sha256='original')
            candidate = dict(origin, blocks=16, parent_sha256='original')
            def load(**changes):
                torch.save(dict(info=dict(candidate, **changes), cache=[]), path.with_suffix('.null-s16.pt'))
                return load_earlier_reference(path, dict(info=origin, cache=[]), 16)
            self.assertEqual(load()['info']['blocks'], 16)
            for key in ('source_sha256','parent_sha256','step','seed','blocks','text_tokens','checkpoint_sha256'):
                with self.assertRaises(ValueError):
                    load(**{key: 'different'})

    def test_long_instrumental_progress(self):
        import numpy as np
        from vae.cfg_null import SongFade
        blocks = 11_250_000_000
        songs = [dict(ids=[], NB=blocks)]
        plan = SongFade(songs, 60., .32)
        z = np.zeros(1, dtype=np.int64)
        self.assertAlmostEqual(plan.progress(blocks//2, z, z)[0], .5, places=7)
        self.assertEqual(plan.progress(blocks-1, z, z)[0], 1.)
        self.assertEqual(songs[0]['null_fade_end'], 3_600_000_000.)


class TestRepeatingNullFade(unittest.TestCase):
    def test_cfg_off_main_only_with_reseeding(self):
        import numpy as np
        from tools.gen_song import SnapshotReseeder, snapshot_fade, sample_fade_block

        class Model:
            @staticmethod
            def step_hidden(prev, window, cache):
                assert window.shape == prev.shape == (2,1)
                cache[0]['S'].add_(prev)

        class Graph:
            cache = [dict(S=torch.zeros(4,1))]
            def load(self, cache, window, advance, prev):
                assert len(window) == len(advance) == len(prev) == 4
                assert (window == 29).all() and not advance.any()
            def __call__(self, inputs, times):
                assert len(inputs) == len(times) == 4
                return self.cache[0]['S']

        songs = [dict(ids=[], NB=1875) for _ in range(2)]
        fade, info = snapshot_fade(Model, 'cpu', songs, None, None, None,
                                   fade_seconds=5., period=40., main_seconds=16.)
        self.assertIsNone(info['target'])
        self.assertEqual(fade.flow_copies, 2)
        gens = [torch.Generator().manual_seed(961033) for _ in songs]
        reseed = SnapshotReseeder(songs, gens, 1564488325, pairs=True)
        z = np.zeros(2, dtype=np.int64)
        window = torch.full((2,1), 29)
        prev = torch.tensor([[1.],[2.]])
        cache = [dict(S=torch.zeros(2,1))]
        for i in range(1875):
            if i:
                Model.step_hidden(prev, window, cache)
            w = fade.step(Model, cache, i*8/25, prev, None, block=i, cursor=z, advance=z, main_window=window)
            reseed.update(i)
            if i == 188:
                self.assertEqual(fade.shadow[0]['S'].flatten().tolist(), [51.,102.])
                for solver in ('euler','midpoint'):
                    x,_ = sample_fade_block(torch.zeros(2,1), torch.linspace(0,1,5), solver, Model, Graph(),
                                            cache, prev, window, torch.zeros(2), None, None, None, fade, w, True)
                    torch.testing.assert_close(x, torch.lerp(prev*188, prev*51, w))
            if i in (203,328):
                self.assertIsNone(w)
                torch.testing.assert_close(cache[0]['S'], prev * 66)
        self.assertEqual([s['main_fade_cycles'] for s in songs], [14,14])
        self.assertEqual(songs[1]['main_fade_end'], 585.28)
        self.assertNotIn('null_fade_cycles', songs[1])
        self.assertEqual([entry['block'] for entry in songs[1]['snapshot_seeds']], list(range(188,1875,125)))
        self.assertNotIn('snapshot_seeds', songs[0])

    def test_seed_changes_follow_real_fade_starts(self):
        import numpy as np
        from tools.gen_song import SnapshotReseeder
        from vae.cfg_null import RepeatingNullFade, SongFade

        class Model:
            @staticmethod
            def step_hidden(prev, window, cache):
                cache[0]['S'].add_(prev)

        def simulate(master):
            songs = [dict(ids=[], NB=n) for n in (1875, 1875, 1875, 180)]
            plan = SongFade(songs, 60., .32)
            target = dict(cache=[dict(S=torch.tensor([[16.]]))])
            fade = RepeatingNullFade(Model, 'cpu', target, plan, fade_seconds=5., period=40., main_seconds=16.)
            cache = [dict(S=torch.zeros(8, 1))]
            gens = [torch.Generator().manual_seed(961033) for _ in songs]
            reseed = SnapshotReseeder(songs, gens, master, pairs=True)
            z = np.zeros(4, dtype=np.int64)
            window = torch.zeros(4,1)
            samples = []
            for i in range(1875):
                fade.step(Model, cache, i*8/25, torch.ones(8,1), window, block=i,
                          cursor=z, advance=z, main_window=window)
                reseed.update(i)
                samples.append(torch.stack([torch.randn(2, generator=g) for g in gens]))
            self.assertNotIn('snapshot_seeds', songs[0])
            self.assertEqual(songs[3]['snapshot_seeds'], [])
            log = songs[1]['snapshot_seeds']
            self.assertEqual([r['block'] for r in log], list(range(188,1875,125)))
            self.assertEqual([r['seconds'] for r in log], [round(60.16 + 40*i, 2) for i in range(14)])
            self.assertEqual(len({961033} | {r['seed'] for r in log}), 15)
            samples = torch.stack(samples)
            self.assertTrue(torch.equal(samples[:188,0], samples[:188,1]))
            self.assertTrue(torch.equal(samples[:,0], samples[:,3]))
            for r in log:
                expected = torch.randn(2, generator=torch.Generator().manual_seed(r['seed']))
                self.assertTrue(torch.equal(samples[r['block'],1], expected))
            return samples

        first = simulate(123)
        self.assertTrue(torch.equal(first, simulate(123)))
        other = simulate(456)
        self.assertTrue(torch.equal(first[:,0], other[:,0]))
        self.assertFalse(torch.equal(first[188,1], other[188,1]))

    def test_main_snapshot_and_null_handoffs(self):
        import numpy as np
        from vae.cfg_null import RepeatingNullFade, SongFade

        class Model:
            @staticmethod
            def step_hidden(prev, window, cache):
                for v in cache[0].values():
                    v.add_(prev + window)

        for paired in (True, False):
            songs = [dict(ids=[], NB=12) for _ in range(2)]
            plan = SongFade(songs, 5., 1.)
            keys = ('S', 'p1', 'p2')
            target = dict(cache=[{k: torch.tensor([[16.]]) for k in keys}])
            fade = RepeatingNullFade(Model, 'cpu', target, plan, fade_seconds=2., period=4.,
                                     main_seconds=2., main_pairs=paired)
            cache = [{k: torch.tensor([[10.], [20.], [96.], [96.]]) for k in keys}]
            prev = torch.tensor([[1.], [2.], [1.], [2.]])
            window = torch.tensor([[3.], [4.], [0.], [0.]])
            z = np.zeros(2, dtype=np.int64)
            for i in range(12):
                if i:
                    Model.step_hidden(prev, window, cache)
                w = fade.step(Model, cache, i, prev, window[2:], block=i, cursor=z,
                              advance=z, main_window=window[:2])
                if i in (5, 9):
                    self.assertEqual(w.flatten().tolist(), [.5, .5])
                    self.assertEqual(fade.main_mask.flatten().tolist(), [0. if paired else 1., 1.])
                    self.assertEqual(fade.initial[0]['S'].flatten().tolist(), [18., 32., 16., 16.])
                    self.assertEqual(fade.shadow[0]['S'].flatten().tolist(), [22., 38., 17., 18.])
                    joined = fade.join(cache)
                    dest = [{k: torch.empty_like(v) for k,v in joined[0].items()}]
                    torch.testing.assert_close(fade.join(cache, dest), joined)
                else:
                    self.assertIsNone(w)
                if i in (6, 10):
                    for v in cache[0].values():
                        self.assertEqual(v.flatten().tolist(), [10.+4*i if paired else 26., 44., 18., 20.])
            self.assertEqual([s.get('main_snapshot_time') for s in songs], [None if paired else 2., 2.])
            self.assertEqual([s['null_fade_cycles'] for s in songs], [2, 2])
            self.assertTrue(fade.done)

    def test_dual_predictions_before_guidance(self):
        from tools.gen_song import sample_fade_block
        from vae.cfg_null import RepeatingNullFade, SongFade
        plan = SongFade([dict(ids=[], NB=200) for _ in range(2)], 60., 1.)
        target = dict(cache=[dict(S=torch.zeros(1, 1))])
        fade = RepeatingNullFade(None, 'cpu', target, plan, main_seconds=16., main_pairs=True)
        fade.shadow = [dict(S=torch.tensor([[8.], [8.], [0.], [0.]]))]
        live = [dict(S=torch.tensor([[4.], [4.], [2.], [2.]]))]
        cond = torch.tensor([[1], [2], [3], [4]])
        class Graph:
            cache = [dict(S=torch.zeros(8,1))]
            def load(self, cache, window, advance, prev):
                torch.testing.assert_close(window, cond.repeat(2, 1))
                torch.testing.assert_close(advance, cond.flatten().repeat(2))
                torch.testing.assert_close(prev, cond.repeat(2, 1))
            def __call__(self, inputs, times):
                assert len(inputs) == len(times) == 8
                return self.cache[0]['S']
        for solver in ('euler', 'midpoint'):
            x, _ = sample_fade_block(torch.zeros(2,1), torch.linspace(0,1,5), solver, None, Graph(),
                                     live, cond, cond, cond.flatten(), cond[2:], cond[2:].flatten(),
                                     1.5, fade, torch.full((2,1), .5), True)
            # Both nulls blend to 1. Only the second main blends from 4 to 6.
            self.assertEqual(x.flatten().tolist(), [5.5, 8.5])

    def test_fresh_history_and_mixed_endpoints(self):
        import numpy as np
        from vae.cfg_null import RepeatingNullFade, SongFade

        class Counter:
            @staticmethod
            def step_hidden(prev, window, cache):
                cache[0]['S'].add_(prev)

        songs = [dict(ids=[], NB=120), dict(ids=[], NB=120),
                 dict(ids=[1]*100, NB=190), dict(ids=[1]*100, NB=190)]
        plan = SongFade(songs, 60., 1., pairs=True)
        target = dict(cache=[dict(S=torch.tensor([[16.]]))])
        fade = RepeatingNullFade(Counter(), 'cpu', target, plan)
        cache = [dict(S=torch.tensor([[9.]]*4 + [[96.]]*4))]
        prev = torch.ones(8, 1)
        for i in range(170):
            cursor = np.array([0, 0, 0, max(0,i-70)])
            advance = np.array([0, 0, 0, int(i>=70)])
            w = fade.step(Counter(), cache, i, prev if i else None, None,
                          block=i, cursor=cursor, advance=advance)
            self.assertEqual(cache[0]['S'][:4].flatten().tolist(), [9.]*4)
            self.assertEqual(cache[0]['S'][4::2].flatten().tolist(), [96.,96.])
            if i<60:
                self.assertIsNone(w)
            if i==84:
                self.assertEqual(w.flatten().tolist(), [0,.5,0,.5])
            if i==109:
                self.assertEqual(cache[0]['S'][5::2].flatten().tolist(), [66.,66.])
            if i==110:
                self.assertEqual(fade.shadow[0]['S'][1].item(),17.)
            if i==114:
                self.assertAlmostEqual(w[1].item(),.5)
            if i>=119:
                self.assertEqual(cache[0]['S'][5].item(),26.)
        self.assertTrue(fade.done)
        self.assertEqual([s['null_fade_cycles'] for s in songs], [0,2,0,3])
        self.assertEqual([s['null_fade_end'] for s in songs], [None,120.,None,170.])
        self.assertEqual(target['cache'][0]['S'].item(),16.)

    def test_absolute_boundary_rounding_and_early_end(self):
        import numpy as np
        from vae.cfg_null import RepeatingNullFade, SongFade
        class Model:
            def step_hidden(self, prev, window, cache):
                cache[0]['p1'].add_(1.)
        model = Model()
        songs = [dict(ids=[1], NB=700), dict(ids=[], NB=700)]
        plan = SongFade(songs,60.,.32)
        fade = RepeatingNullFade(model,'cpu',dict(cache=[dict(p1=torch.zeros(1,1))]),plan)
        cache = [dict(p1=torch.ones(4,1)*96)]
        starts = []
        for i in range(700):
            old = fade.cycle
            fade.step(model,cache,i*8/25,torch.ones(4,1),None,block=i,
                      cursor=np.array([1,0]),advance=np.zeros(2,dtype=int))
            if fade.cycle != old:
                starts.append(i*8/25)
        self.assertEqual(starts, [60.16,110.08,160.,210.24])
        self.assertEqual(songs[0]['null_fade_mode'], 'fixed')
        self.assertEqual(cache[0]['p1'][2].item(),96.)
        self.assertEqual(songs[1]['null_fade_end'],224.)
        self.assertTrue(fade.done)

    def test_ten_second_blend_and_forty_second_hold(self):
        import numpy as np
        from vae.cfg_null import RepeatingNullFade, SongFade
        class Counter:
            calls = 0
            def step_hidden(self, prev, window, cache):
                self.calls += 1
                cache[0]['S'].add_(prev)
        m = Counter()
        songs = [dict(ids=[], NB=120), dict(ids=[], NB=120), dict(ids=[1], NB=150), dict(ids=[1], NB=150)]
        plan = SongFade(songs, 60., 1., pairs=True)
        fade = RepeatingNullFade(m, 'cpu', dict(cache=[dict(S=torch.tensor([[16.]]))]), plan, fade_seconds=10)
        cache = [dict(S=torch.full((8,1),96.))]
        prev = torch.ones(8,1)
        for i in range(120):
            cache[0]['S'].add_(1.)
            w = fade.step(m, cache, i, prev, None, block=i,
                          cursor=np.array([0,0,int(i>=90),int(i>=90)]),
                          advance=np.array([0,0,int(i==89),int(i==89)]))
            if i in (64,114):
                self.assertEqual(w[1].item(),.5)
            if 69 <= i < 110:
                self.assertIsNone(w)
                self.assertEqual(m.calls,10)
                self.assertEqual(cache[0]['S'][5].item(),26+i-69)
            if i==110:
                self.assertEqual(fade.shadow[0]['S'][1].item(),17.)
                self.assertEqual(w[3].item(),0.)
        self.assertTrue(fade.done)
        self.assertEqual(m.calls,20)
        self.assertEqual(cache[0]['S'].flatten().tolist(),[216.]*5+[26.,216.,76.])
        self.assertEqual([s['null_fade_cycles'] for s in songs], [0,2,0,1])
        self.assertEqual([s['null_fade_end'] for s in songs], [None,120.,None,70.])

    def test_five_seconds_every_forty_for_ten_minutes(self):
        import numpy as np
        from vae.cfg_null import RepeatingNullFade, SongFade

        class Counter:
            def step_hidden(self, prev, window, cache):
                cache[0]['S'].add_(prev)

        song = dict(ids=[], NB=1875)
        plan = SongFade([song], 60., .32)
        model = Counter()
        target = dict(cache=[dict(S=torch.tensor([[16.]]))])
        fade = RepeatingNullFade(model, 'cpu', target, plan, fade_seconds=5., period=40.)
        cache = [dict(S=torch.tensor([[1.], [96.]]))]
        z = np.zeros(1,dtype=np.int64)
        starts, ends = [], []
        for i in range(1875):
            before = fade.cycle
            last_end = song['null_fade_end']
            w = fade.step(model,cache,i*8/25,torch.ones(2,1),None,block=i,cursor=z,advance=z)
            if fade.cycle != before:
                starts.append(i*8/25)
                self.assertEqual(fade.shadow[0]['S'].item(),17.)
            if song['null_fade_end'] != last_end:
                ends.append(song['null_fade_end'])
            if i*8/25 < 60 or (i*8/25-60)%40 >= 5:
                self.assertIsNone(w)
        self.assertEqual(starts,[round(60.16+40*k,2) for k in range(14)])
        self.assertEqual(ends,[round(65.28+40*k,2) for k in range(14)])
        self.assertEqual(song['null_fade_cycles'],14)
        self.assertTrue(fade.done)
        for length, interval in [(5,4),(0,40),(5,float('inf'))]:
            with self.assertRaises(ValueError):
                RepeatingNullFade(model,'cpu',target,plan,fade_seconds=length,period=interval)
