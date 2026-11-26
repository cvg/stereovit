# Datasets

Download the datasets you need and place (or symlink) them under `datasets/` as below; `--data_root` / `data.root=...`
points elsewhere. File patterns per dataset: `stereovit/data/eval_sets.py`, `stereovit/data/train_sets.py`.

**Evaluation:** [ETH3D](https://www.eth3d.net/datasets), [Middlebury](https://vision.middlebury.edu/stereo/data/),
[KITTI 2012](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo),
[KITTI 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo), [Spring](https://spring-benchmark.org).

**Training:** [FSD](https://github.com/NVlabs/FoundationStereo), [TartanAir v2](https://tartanair.org),
[TartanGround](https://tartanair.org/tartanground/), [CREStereo](https://github.com/megvii-research/CREStereo),
[WMGStereo](https://huggingface.co/datasets/princeton-vl/WMGStereo),
[SceneFlow](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html),
[Falling Things](https://research.nvidia.com/publication/2018-06_falling-things),
[Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/),
[UnrealStereo4K](https://huggingface.co/datasets/fabiotosi92/UnrealStereo4K), [Sintel Stereo](http://sintel.is.tue.mpg.de/stereo),
[InStereo2K](https://github.com/YuhuaXu/StereoDataset), [CARLA high-res](https://github.com/gengshan-y/high-res-stereo),
[Booster](https://cvlab-unibo.github.io/booster-web/).

```
datasets/
├── ETH3D/            two_view_training/, two_view_training_gt/, two_view_test/   (extract each .7z into its own folder)
├── Middlebury/       MiddEval3/{training,test}{Q,H,F}/ (data + GT0 zips), 2014/, 2021/, 2005/, 2006/
├── KITTI/            2012/{training,testing}/, 2015/{training,testing}/
├── spring/           train/, test/
├── FSD/
├── TartanAir_v2/
├── TartanGround/
├── CREStereo/        shapenet/, reflective/, tree/, hole/
├── WMGStereo/        release_subset/
├── sceneflow/        driving/, Monkaa/, FlyingThings3D/, each with frames_{clean,final}pass/ and disparity/
├── FallingThings/    fat/
├── VKITTI2/
├── UnrealStereo4K/
├── SintelStereo/     training/
├── InStereo2K/
├── HR-VS/            carla-highres/
└── Booster/          train/balanced/
```
