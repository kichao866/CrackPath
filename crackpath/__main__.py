"""Command line for a single photograph or an existing pair of masks."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .review_mask import locate


def read_image(path, rgb=False):
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR if rgb else cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f"Could not read {path}")
    if rgb:
        return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    if a.ndim != 2 or not np.isin(a, [0, 1, 255]).all():
        raise ValueError("Use single-channel masks saved with 0/1 or 0/255")
    return a > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="Segment a low-resolution photograph")
    p.add_argument("image", type=Path)
    p.add_argument("--seed", type=int, default=42, choices=[42, 3407, 2026])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--quota", type=float, default=1.0)
    p.add_argument("--style", default="multi", choices=["multi", "pair", "independent"])
    p.add_argument(
        "--variant",
        default="full",
        choices=["full", "no_I", "no_state", "matched", "plain", "no_graph"],
    )
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    r = sub.add_parser("review", help="Find review blocks in two existing masks")
    r.add_argument("base", type=Path)
    r.add_argument("edited", type=Path)
    for cmd in (p, r):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info = {}
    if args.command == "predict":
        import torch
        from .inference import CrackPath

        torch.set_num_threads(min(4, torch.get_num_threads()))
        model = CrackPath(args.root, args.seed, args.device, args.batch, args.variant)
        p0, p1, info = model.predict(read_image(args.image, True), args.quota, args.style)
        info["variant"] = args.variant
        base, chosen = p0 >= model.threshold, p1 >= model.threshold
    else:
        base, chosen = read_image(args.base), read_image(args.edited)
    overlay, review = locate(base, chosen)
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, im):
        ok, data = cv2.imencode(".png", im)
        if not ok:
            raise RuntimeError(name)
        data.tofile(args.output / name)

    for name, x in [("initial", base), ("selected", chosen), ("review", overlay)]:
        save(name + ".png", np.uint8(x) * 255)
    visual = np.full((*base.shape, 3), 250, dtype=np.uint8)
    visual[overlay] = (207, 231, 249)
    visual[base & chosen] = (72, 53, 24)
    visual[~base & chosen] = (119, 126, 8)
    visual[base & ~chosen] = (59, 74, 187)
    save("changes.png", visual)
    info.update(review)
    (args.output / "decisions.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(f"{len(review['review_blocks'])} of 64 blocks marked. Files in {args.output}")


if __name__ == "__main__":
    main()
