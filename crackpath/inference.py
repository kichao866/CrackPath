"""Run the published fourfold pipeline with local weights on CPU or CUDA."""

import json
from pathlib import Path
import cv2
import numpy as np
import torch

from .graph import PathGraph, BudgetNet
from .operations import apply, make_graph, budget_inputs
from .search import choose, to_inputs, ranked_value
from .segmenter import encode, load_segmenter
from .srvgg import SRVGGNetCompact
from .tiling import tiles, stitch


class CrackPath:
    """Restore a fixed fraction of tiles, then select signed connected regions."""

    def __init__(self, root=None, seed=42, device="cpu", batch_size=4, variant="full"):
        if seed not in (42, 3407, 2026) or batch_size < 1:
            raise ValueError("Use a released seed and a positive batch size")
        if variant not in ("full", "no_state", "no_graph", "no_I", "matched", "plain"):
            raise ValueError(f"Unknown graph variant {variant}")
        root = Path(root) if root else Path(__file__).resolve().parents[1]
        weights = root / "checkpoints"
        self.seed, self.batch, self.device = seed, batch_size, torch.device(device)
        self.segmenter, self.threshold = load_segmenter(weights, seed)
        self.segmenter.to(self.device)
        self.restorer = SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"
        )
        sr = torch.load(weights / "realesr-general-x4v3.pth", map_location="cpu", weights_only=True)
        self.restorer.load_state_dict(sr["params_ema"] if "params_ema" in sr else sr["params"])
        self.restorer.eval().to(self.device, memory_format=torch.channels_last)
        self.graph = PathGraph(
            state=variant not in ("plain", "no_state"),
            independent=variant in ("plain", "no_graph"),
            matched=variant == "matched",
        )
        self.policy = BudgetNet()
        state = torch.load(
            weights / "crackpath2" / str(seed) / variant / "joint.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.graph.load_state_dict(state["graph"])
        self.policy.load_state_dict(state["policy"])
        self.graph.eval()
        self.policy.eval()
        self.config = json.loads((root / "configs" / "search.json").read_text("utf8"))
        self.gate = json.loads((root / "configs" / "gate.json").read_text("utf8"))["weights"]

    def _segment(self, images, restore=False):
        probabilities, features = [], []
        for start in range(0, len(images), self.batch):
            batch = images[start : start + self.batch]
            if not restore:
                batch = np.stack(
                    [cv2.resize(x, (512, 512), interpolation=cv2.INTER_CUBIC) for x in batch]
                )
            x = torch.as_tensor(np.ascontiguousarray(batch), device=self.device)
            if restore:
                with torch.autocast("cuda", enabled=x.is_cuda, dtype=torch.float16):
                    y = self.restorer(x.permute(0, 3, 1, 2).float() / 255)
                x = y.float().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).contiguous()
            p, f = encode(self.segmenter, x)
            probabilities.append(p)
            features.append(f)
        return np.concatenate(probabilities), np.concatenate(features)

    @torch.inference_mode()
    def predict_tiles(self, images, quota=1.0, style="multi"):
        """Process an RGB uint8 batch with shape (N, 128, 128, 3)."""
        if images.dtype != np.uint8 or images.shape[1:] != (128, 128, 3) or not len(images):
            raise ValueError("Expected a non-empty N x 128 x 128 x 3 uint8 RGB batch")
        if not 0 <= quota <= 1 or style not in ("independent", "pair", "multi"):
            raise ValueError("Check quota and edit scoring rule")
        count = int(np.floor(quota * len(images) + 0.5))
        p0, f0 = self._segment(images)
        output = p0.copy()
        chosen = np.arange(count)
        actions = np.zeros(len(images), dtype=np.int64)
        if 0 < count < len(images):
            inputs = [budget_inputs(x, p, f, self.threshold) for x, p, f in zip(images, p0, f0)]
            pre, raw = [torch.from_numpy(np.stack(arr)) for arr in zip(*inputs)]
            scores = ranked_value(self.policy(pre, raw), self.gate).numpy()
            chosen = np.argsort(-scores, kind="stable")[:count]
        for start in range(0, count, self.batch):
            idx = chosen[start : start + self.batch]
            p1, f1 = self._segment(images[idx], restore=True)
            graphs, regions, bases = [], [], []
            for j, i in enumerate(idx):
                graph, ids, base, _ = make_graph(
                    p0[i], p1[j], f0[i], f1[j], images[i], self.threshold
                )
                graph.update(
                    pre=np.zeros((10, 32, 32), np.float32), global_x=np.zeros(20, np.float32)
                )
                graphs.append(graph)
                regions.append(ids)
                bases.append(base)
            flags, _ = choose(self.graph, to_inputs(graphs), self.config, style=style)
            for j, i in enumerate(idx):
                actions[i] = int(flags[j])
                edited = apply(bases[j], regions[j], actions[i])
                output[i] = np.where(edited != bases[j], p1[j], p0[i])
        return p0, output, chosen, actions

    def predict(self, rgb, quota=1.0, style="multi"):
        """Predict on the fourfold grid of one arbitrary-size low-resolution image."""
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected an H x W x 3 uint8 RGB image")
        batch, positions = tiles(rgb)
        before, after, selected, actions = self.predict_tiles(batch, quota, style)
        shape = tuple(4 * s for s in rgb.shape[:2])
        initial = stitch(before, positions, shape)
        final = stitch(after, positions, shape)
        details = dict(
            seed=self.seed,
            threshold=self.threshold,
            quota=quota,
            style=style,
            shape=list(shape),
            tiles=len(batch),
            restored=len(selected),
            selected_indices=selected.tolist(),
            origins_yx=positions,
            edit_bits=actions.tolist(),
        )
        return initial, final, details
