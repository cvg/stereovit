"""Initialisation for training from scratch: Depth Anything V2 encoder weights and the FreeFlow pretrain decoder.

Downloaded from the Hugging Face Hub into $STEREOVIT_CACHE (default ~/.cache/stereovit) on first use:
    depth-anything/Depth-Anything-V2-{Base,Large}   depth_anything_v2_{vitb,vitl}.pth
    a-yakovenko/FreeFlow-{M,L}-pretrain             model.safetensors (CroCo-style decoder pretrained on optical flow pairs)
The projection into the decoder (decoder.decoder_embed) and the disparity head start from scratch.
"""
import os

import torch
from huggingface_hub import hf_hub_download

from .stereovit import StereoViT, upsample_pos_embed

CACHE = os.path.expanduser(os.environ.get("STEREOVIT_CACHE", "~/.cache/stereovit"))
DAV2 = {"vitb": ("depth-anything/Depth-Anything-V2-Base", "depth_anything_v2_vitb.pth"),
        "vitl": ("depth-anything/Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth")}
FREEFLOW = {"vitb": "a-yakovenko/FreeFlow-M-pretrain", "vitl": "a-yakovenko/FreeFlow-L-pretrain"}


def build_from_pretrained_parts(**cfg):
    from safetensors.torch import load_file
    model = StereoViT(**cfg)
    arch = model.config["arch"]
    # encoder: Depth Anything V2 ViT, positional grid enlarged to pos_grid
    repo, fname = DAV2[arch]
    sd = torch.load(hf_hub_download(repo, fname, cache_dir=CACHE), map_location="cpu")
    vit = {k[len("pretrained."):]: v for k, v in sd.items() if k.startswith("pretrained.")}
    vit["pos_embed"] = upsample_pos_embed(vit["pos_embed"], model.config["pos_grid"])
    model.encoder.vit.load_state_dict(vit, strict=True)
    # decoder: FreeFlow pretrain (same architecture), except its input projection
    sd = load_file(hf_hub_download(FREEFLOW[arch], "model.safetensors", cache_dir=CACHE))
    dec = {k: v for k, v in sd.items() if k.startswith(("dec_blocks.", "decoder_feat_down.", "dec_norm."))}
    missing, unexpected = model.decoder.load_state_dict(dec, strict=False)
    assert not unexpected and set(missing) == {"decoder_embed.weight", "decoder_embed.bias"}, (missing[:5], unexpected[:5])
    torch.nn.init.xavier_uniform_(model.decoder.decoder_embed.weight)
    torch.nn.init.zeros_(model.decoder.decoder_embed.bias)
    return model
