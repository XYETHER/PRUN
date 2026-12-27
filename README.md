# PRUN: Pyramid Residual U-Net

<img src="https://cdn.simpleicons.org/mistralai/FA520F" width="16" height="16" alt="Mistral AI" /> made with NemoCHONK nano

Regular upscalers are too slow for 4K video on a free Google Colab T4 GPU. PRUN (Pyramid Residual U-Net) is a general image and video upscaler architecture built for fast inference with reasonable quality on a T4.

**PRUN Anime** is an anime upscaler trained on PRUN, distilled from [Xyether Anime Upscaler (V5)](https://github.com/XYETHER/Xyether-Anime-Upscaler).

![PRUN Anime 2x output compared to nearest-neighbor input](assets/prun-showcase.png)

## Run on Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XYETHER/PRUN/blob/main/PRUN-T4.ipynb)

Open [PRUN-T4.ipynb](PRUN-T4.ipynb) on Google Colab, select a **T4 GPU** under Runtime > Change runtime type, and run the cell.

## Downloads

- [PRUN-Anime.safetensors](models/PRUN-Anime.safetensors): PyTorch model weights.
- [PRUN-Anime.xyether](models/PRUN-Anime.xyether): Colab T4 package.

## How PRUN Works

PRUN unshuffles the RGB input 2x to a half-resolution grid, passes it through a three-level Pyramid Residual U-Net trunk with per-channel PReLU activations, and adds the predicted 1x, 2x, or 4x delta onto a nearest-neighbor upscale of the input.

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

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full layer layout and parameter counts.

## License

Built and released by **xyether** under the MIT License in [LICENSE](LICENSE). Model provenance is listed in [NOTICE.md](NOTICE.md).
