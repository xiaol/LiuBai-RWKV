"""SongEval and AudioBox-Aesthetics scorers for tools/wsb/score.py (YuE2's WSB tables report both; the frozen bundle ships
neither). Each follows its official inference path:

SongEval  (github ASLP-lab/SongEval eval.py, CC BY-NC-SA 4.0): librosa 24 kHz mono -> MuQ-large-msd-iter hidden_states[6] ->
          Generator (5 outputs, tanh*2+3) -> Coherence, Musicality, Memorability, Clarity, Naturalness; avg = mean of 5.
          MuQ = the bundle's pinned MuQ-large-msd-iter copy (same weights the official code pulls from the hub).
AudioBox  (facebookresearch/audiobox-aesthetics infer.AesPredictor, CC-BY-4.0): mono 16 kHz, 10 s windows hop 10 s,
          zero-padded tail weighted by its length, axes CE / CU / PC / PQ; checkpoint.pt (hf facebook/audiobox-aesthetics).
          The official reader is torchaudio.load; here the MP3 is decoded by librosa (torchaudio 2.9 drops ffmpeg MP3 I/O).
"""
import os, sys
from pathlib import Path

EVALERS = Path(os.environ.get("WSB_BUNDLE", "/models/rwkv-music/evalers/wsb_metrics")).parent
SONGEVAL = EVALERS / "src/SongEval"
AUDIOBOX_SRC = EVALERS / "src/audiobox-aesthetics/src"
AUDIOBOX_CKPT = EVALERS / "audiobox/checkpoint.pt"
MUQ = EVALERS / "wsb_metrics/evaluation_models/hub/models--OpenMuQ--MuQ-large-msd-iter/snapshots/0562a57814f6f8bbd9fdea0a25921a2fce1a841a"
SE_DIMS = ("Coherence", "Musicality", "Memorability", "Clarity", "Naturalness")


class SongEvalM:
    def __init__(self, dev, args):
        import importlib.util, torch, yaml
        from muq import MuQ
        from safetensors.torch import load_file
        spec = importlib.util.spec_from_file_location("songeval_model", SONGEVAL / "model.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        cfg = yaml.safe_load((SONGEVAL / "config.yaml").read_text())["generator"]; cfg.pop("_target_")
        self.model = mod.Generator(**cfg)
        missing, unexpected = self.model.load_state_dict(load_file(str(SONGEVAL / "ckpt/model.safetensors"), device="cpu"), strict=False)
        if missing or unexpected: raise ValueError(f"SongEval weights do not match model.py: missing {missing[:5]} unexpected {unexpected[:5]}")
        self.model = self.model.to(dev).eval(); self.dev = dev
        self.muq = MuQ.from_pretrained(str(MUQ), local_files_only=True).to(dev).eval()

    def score_batch(self, rows):
        import librosa, torch
        out = []
        for r in rows:
            wav, _ = librosa.load(r["mp3"], sr=24000)
            with torch.no_grad():
                h = self.muq(torch.tensor(wav).unsqueeze(0).to(self.dev), output_hidden_states=True)["hidden_states"][6]
                s = self.model(h).squeeze(0).float().cpu().tolist()
            sc = dict(zip(SE_DIMS, s)); sc["avg"] = sum(s) / len(s)
            out.append(dict(status="complete", scores=sc))
        return out


class AudioBoxM:
    def __init__(self, dev, args):
        sys.path.insert(0, str(AUDIOBOX_SRC))
        if dev.startswith("cuda"):
            import torch; torch.cuda.set_device(dev)                             # AesPredictor uses the current cuda device
        from audiobox_aesthetics.infer import AesPredictor
        if not AUDIOBOX_CKPT.is_file(): raise FileNotFoundError(f"{AUDIOBOX_CKPT} missing (tools/wsb/fetch_extra.sh)")
        self.p = AesPredictor(checkpoint_pth=str(AUDIOBOX_CKPT), data_col="path")

    def score_batch(self, rows):
        import librosa, torch
        out = []
        for r in rows:
            y, sr = librosa.load(r["mp3"], sr=None, mono=True)
            res = self.p.forward([{"path": torch.from_numpy(y)[None], "sample_rate": sr}])[0]
            out.append(dict(status="complete", scores={k: float(v) for k, v in res.items()}))
        return out
