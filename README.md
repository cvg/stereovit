<div align="center">
  <h1>StereoViT: Stereo Vision Transformer for Robust Robot Manipulation</h1>

  <p>
    <a href="https://kristen-z.github.io/">Dingxi Zhang</a><sup>1,2</sup> &nbsp;
    <a href="https://scholar.google.com/citations?user=BjEdv_AAAAAJ">Alexey Gavryushin</a><sup>1</sup> &nbsp;
    <a href="https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/people/bernt-schiele">Bernt Schiele</a><sup>2</sup> &nbsp;
    <a href="https://people.inf.ethz.ch/marc.pollefeys/">Marc Pollefeys</a><sup>1,3</sup> &nbsp;
    <a href="https://haofeixu.github.io/">Haofei Xu</a><sup>1,4</sup>
  </p>
  <p>
    <sup>1</sup>ETH Zurich &nbsp;
    <sup>2</sup>Max Planck Institute for Informatics, Saarland Informatics Campus<br>
    <sup>3</sup>Microsoft &nbsp;
    <sup>4</sup>KE:SAI
  </p>

  <p>
    <a href="https://arxiv.org/abs/2612.07985"><img src="https://img.shields.io/badge/arXiv-2612.07985-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
    <a href="https://kristen-z.github.io/projects/stereovit/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white" alt="Project page"></a>
    <a href="https://huggingface.co/spaces/Kristen-Z/StereoViT"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-yellow" alt="Demo"></a>
    <a href="https://huggingface.co/Kristen-Z/StereoViT"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-StereoViT-orange" alt="Models"></a>
  </p>
</div>

<p align="center">
  <img src="assets/teaser.jpg" alt="StereoViT teaser" width="100%">
</p>
<b>StereoViT</b> turns a stereo pair into accurate metric depth in a single fast forward pass, robust on glass and shiny metal,
and its features make robot policies generalize to unseen scenes.

## Installation

```bash
pip install git+https://github.com/cvg/stereovit.git
```

or, for training / evaluation / the bundled examples, from a clone:

```bash
git clone https://github.com/cvg/stereovit.git && cd stereovit
pip install -e .
```

Requirements: Python >= 3.10, PyTorch >= 2.4, a CUDA GPU with bfloat16 support.

## Models

Weights download from the [Hugging Face Hub](https://huggingface.co/Kristen-Z/StereoViT) on first use.

| Model | Params | Use |
|---|---|---|
| `stereovit-m` | 176 M | fast inference, robotics |
| `stereovit-l` | 474 M | highest quality: best zero-shot disparity and metric point clouds |
| `stereovit-l-bench` | 474 M | StereoViT-L fine-tuned on real data (Middlebury, KITTI, ...) for the stereo leaderboards |

## Quick start

```bash
python demo.py left.png right.png                                   # -> output/disp.png, output/disp.npy
python demo.py left.png right.png --fx 1050 --baseline 0.12          # + output/cloud.ply (metric point cloud)
python demo.py photo1.jpg photo2.jpg --baseline 0.08                 # two phone photos taken 8 cm apart

# example pairs in assets/examples with their camera intrinsics
python demo.py assets/examples/motorcycle/left.png assets/examples/motorcycle/right.png --fx 995 --baseline 0.193 --doffs 31.1
```

**Inputs:** two images of the same size, left view first.
- **A stereo camera pair:** the left and right images, rectified as the camera SDK outputs them. Add `--fx` / `--baseline`
  for a point cloud in metres.
- **Two photos**, e.g. from a phone: take a photo, move the camera 5-10 cm to the right and take a second one. They are
  aligned automatically; add `--baseline` (how far you moved) for a point cloud in metres.

```python
import numpy as np
from PIL import Image
from stereovit import StereoViT, disparity_to_depth

model = StereoViT.from_pretrained("stereovit-l")              # bfloat16 on CUDA
left = np.array(Image.open("left.png").convert("RGB"))        # rectified pair
right = np.array(Image.open("right.png").convert("RGB"))
disp = model.infer(left, right)                               # H x W disparity (px)
depth = disparity_to_depth(disp, fx=1050.0, baseline=0.12)    # metres
```

For video or many frames, `StereoViT.from_pretrained(..., compile=True)` is 1.3-1.7x faster on a GH200 after a one-off
1-4 minute compilation.

## Evaluation

Zero-shot results (trained on synthetic data only, all pixels) and inference cost on one GH200 (bfloat16, `compile=True`):

| Model | ETH3D BP-1 / EPE | Middlebury-Q BP-2 / EPE | KITTI 2012 D1 / EPE | KITTI 2015 D1 / EPE | Latency | Memory |
|---|---|---|---|---|---|---|
| `stereovit-m` | 0.54 / 0.14 | 2.05 / 0.36 | 2.57 / 0.71 | 2.97 / 0.89 | 31 ms | 0.7 GB |
| `stereovit-l` | 0.48 / 0.13 | 1.82 / 0.33 | 2.61 / 0.71 | 3.23 / 0.94 | 75 ms | 1.4 GB |

To reproduce, prepare the datasets as in [DATASETS.md](DATASETS.md), then

```bash
python scripts/evaluate.py --model stereovit-l --datasets eth3d middlebury_Q kitti2012 kitti2015
python scripts/evaluate.py --model stereovit-l --noc          # non-occluded pixels only
python scripts/benchmark.py --model stereovit-m --compile    # latency / memory
```

## Leaderboard submissions

```bash
python scripts/submission.py --model stereovit-l-bench --bench eth3d,kitti2012,kitti2015,middlebury,spring --out submissions
```

## Training

```bash
torchrun --nnodes 8 --nproc_per_node 4 ... scripts/train.py --config configs/stereovit_l.yaml --output_dir runs/L
torchrun --nnodes 8 --nproc_per_node 4 ... scripts/train.py --config configs/stereovit_l_bench.yaml --output_dir runs/L_bench \
    init_weights=runs/L/final
```

The configs reproduce the released runs: batch 128 for M / L and 32 for L-bench. With fewer GPUs, keep the batch with `optim.accum_iter` (e.g. 8 GPUs: `optim.accum_iter=8`).

## Acknowledgements

We thank the original authors of the following projects for their excellent open-source work: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2),
[FreeFlow](https://huggingface.co/a-yakovenko/FreeFlow-L-pretrain), [CroCo](https://github.com/naver/croco), [FoundationStereo](https://github.com/NVlabs/FoundationStereo/) and [WAFT-Stereo](https://github.com/princeton-vl/WAFT-Stereo).

## License

Code and weights: [CC BY-NC 4.0](LICENSE) (non-commercial use).

## Citation

```bibtex
@article{zhang2026stereovit,
  title   = {StereoViT: Stereo Vision Transformer for Robust Robot Manipulation},
  author  = {Zhang, Dingxi and Gavryushin, Alexey and Schiele, Bernt and Pollefeys, Marc and Xu, Haofei},
  journal = {arXiv preprint arXiv:2612.07985},
  year    = {2026}
}
```
