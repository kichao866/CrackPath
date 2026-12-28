"""SegFormer-B0 and four spatial summaries used for edit scoring."""

import types
import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def _attn(self, hidden_states, height, width, output_attentions=False):
    """Algebraically identical to the no-attention-output path in transformers 4.55.4."""
    assert not output_attentions
    B, N, C = hidden_states.shape

    def heads(x):
        return x.reshape(B, -1, self.num_attention_heads, self.attention_head_size).transpose(1, 2)

    q = heads(self.query(hidden_states))
    if self.sr_ratio > 1:
        x = self.sr(hidden_states.transpose(1, 2).reshape(B, C, height, width))
        hidden_states = self.layer_norm(x.flatten(2).transpose(1, 2))
    z = F.scaled_dot_product_attention(
        q,
        heads(self.key(hidden_states)),
        heads(self.value(hidden_states)),
        dropout_p=self.dropout.p if self.training else 0.0,
    )
    return (z.transpose(1, 2).reshape(B, N, C),)


def input_tensor(x):
    import torch

    x = x.permute(0, 3, 1, 2).float().mul_(1 / 255)
    return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]


def load_segmenter(folder, seed):
    cfg = SegformerConfig.from_pretrained(str(folder / "mit-b0"), local_files_only=True)
    cfg.num_labels = 1
    model = SegformerForSemanticSegmentation(cfg)
    for layer in model.modules():
        if type(layer).__name__ == "SegformerEfficientSelfAttention":
            layer.forward = types.MethodType(_attn, layer)
    state = torch.load(
        folder / "segformer" / str(seed) / "best.pt", weights_only=True, map_location="cpu"
    )
    model.load_state_dict(
        {k.removeprefix("net."): v for k, v in state["model"].items()}, strict=True
    )
    return model.eval(), int(state["thr"])


def encode(net, x):
    with torch.autocast("cuda", enabled=x.is_cuda, dtype=torch.bfloat16):
        pred = net(input_tensor(x), output_hidden_states=True)
        logits = F.interpolate(pred.logits, size=(512, 512), mode="bilinear", align_corners=False)
        f = pred.hidden_states[-1].float()
        features = torch.stack([f.mean(1), f.std(1), f.abs().amax(1), f.relu().mean(1)], 1)
        features = F.adaptive_avg_pool2d(features, (16, 16))
    return (
        logits[:, 0].float().sigmoid() * 255
    ).round().byte().cpu().numpy(), features.half().cpu().float().numpy()
