# PRUN Architecture

PRUN (Pyramid Residual U-Net) is a single-frame, multi-scale upscaler architecture for general image and video super-resolution at 1x, 2x, and 4x. PRUN Anime is an anime upscaler trained on this architecture.

## Network Shape

PRUN applies `pixel_unshuffle(x, 2)` to work on a half-resolution grid and adds its pixel-shuffled output delta to a nearest-neighbor upscale of the input frame. It pads inputs by border replication to a multiple of `2 ** len(W)` (8 px for this three-level pyramid) and crops back after the output head.

Every `Layer` in [arch.py](arch.py) runs a 3x3 convolution with padding 1 and per-channel PReLU slopes. Each residual block computes `prelu(conv(x) + 0.5 * x, slope)`.

```mermaid
flowchart LR
    In["Input RGB (H x W)"] --> Un["PixelUnshuffle 2x (H/2 x W/2 x 12)"]
    Un --> E0["Enc0: 48 ch, 1 block"]
    E0 --> P0["AvgPool 2x"] --> E1["Enc1: 64 ch, 2 blocks"]
    E1 --> P1["AvgPool 2x"] --> E2["Enc2: 64 ch, 6 blocks"]
    E2 --> Pr1["1x1 Proj + 2x Nearest"] --> D1["Dec1: 64 ch, 2 blocks"]
    E1 --> D1
    D1 --> Pr0["1x1 Proj + 2x Nearest"] --> D0["Dec0: 48 ch, 1 block"]
    E0 --> D0
    D0 --> H1["Head 1x (3x3 + Shuffle 2x)"]
    D0 --> H2["Head 2x (3x3 + Shuffle 4x)"]
    D0 --> H4["Head 4x (3x3 + Shuffle 8x)"]
```

## Parameter Counts

| Config | Widths `W` | Enc Blocks | Dec Blocks | Trunk Params | Head 1x / 2x / 4x | Total Params |
|---|---|---|---|---|---|---|
| PRUN (released) | `[48, 64, 64]` | `[1, 2, 6]` | `[1, 2]` | 546,736 | 5,196 / 20,784 / 83,136 | 655,852 |

One forward pass through the trunk produces features for all three scale heads (`1x`, `2x`, and `4x`). Each head uses a single 3x3 convolution into `12 * k * k` channels followed by `pixel_shuffle(2 * k)`.
