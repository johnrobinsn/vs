"""USEF-TSE model loading and inference."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn

from vs.vendor.stft import STFT, iSTFT
from vs.vendor.tfgridnet import TF_gridnet_attentionblock
from vs.vendor.usef_tfgridnet import Tar_Model

# Model configuration for USEF-TFGridNet (wsj0-2mix checkpoint)
MODEL_CONFIG = {
    "n_fft": 128,
    "hop_length": 64,
    "win_length": 128,
    "emb_dim": 128,
    "n_freqs": 65,  # n_fft // 2 + 1
    "n_head": 4,
    "approx_qk_dim": 512,
    "hidden_channels": 256,
    "emb_ks": 1,
    "emb_hs": 1,
    "num_layers": 6,
}

HF_REPO_ID = "ZBang/USEF-TSE"
HF_CHECKPOINT_PATH = "chkpt/USEF-TFGridNet/wsj0-2mix/temp_best.pth.tar"


def _build_model() -> Tar_Model:
    """Construct the USEF-TFGridNet model with the correct architecture."""
    cfg = MODEL_CONFIG
    stft = STFT(n_fft=cfg["n_fft"], hop_length=cfg["hop_length"], win_length=cfg["win_length"])
    istft = iSTFT(n_fft=cfg["n_fft"], hop_length=cfg["hop_length"], win_length=cfg["win_length"])
    real_att = TF_gridnet_attentionblock(
        emb_dim=cfg["emb_dim"],
        n_freqs=cfg["n_freqs"],
        n_head=cfg["n_head"],
        approx_qk_dim=cfg["approx_qk_dim"],
    )
    model = Tar_Model(
        stft=stft,
        istft=istft,
        real_att=real_att,
        n_freqs=cfg["n_freqs"],
        hidden_channels=cfg["hidden_channels"],
        n_head=cfg["n_head"],
        emb_dim=cfg["emb_dim"],
        emb_ks=cfg["emb_ks"],
        emb_hs=cfg["emb_hs"],
        num_layers=cfg["num_layers"],
    )
    return model


def _load_checkpoint(model: Tar_Model, ckpt_path: str | Path) -> Tar_Model:
    """Load pretrained weights into the model."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = OrderedDict()
    for k, v in ckpt["model_state_dict"].items():
        name = k.replace("module.", "").replace("convolution_", "convolution_module.")
        state_dict[name] = v
    model.load_state_dict(state_dict)
    return model


def download_weights(quiet: bool = False) -> Path:
    """Download model weights from HuggingFace, return local path."""
    from huggingface_hub import hf_hub_download  # pragma: no cover

    if not quiet:  # pragma: no cover
        import sys
        print("Downloading USEF-TSE model weights (first run only)...", file=sys.stderr)

    path = hf_hub_download(  # pragma: no cover
        repo_id=HF_REPO_ID,
        filename=HF_CHECKPOINT_PATH,
    )
    return Path(path)  # pragma: no cover


def load_model(device: str = "cpu", weights_path: str | Path | None = None) -> Tar_Model:
    """Build and load the pretrained USEF-TSE model.

    Args:
        device: torch device string ("cpu", "cuda", "cuda:0", etc.)
        weights_path: Path to checkpoint file. If None, downloads from HuggingFace.

    Returns:
        Loaded model in eval mode on the specified device.
    """
    model = _build_model()

    if weights_path is None:
        weights_path = download_weights()  # pragma: no cover
    else:
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

    _load_checkpoint(model, weights_path)
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def extract_speaker(
    model: Tar_Model,
    mixture: torch.Tensor,
    enrollment: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """Run target speaker extraction.

    Args:
        model: Loaded USEF-TSE model.
        mixture: 1D mixture waveform at 8kHz.
        enrollment: 1D enrollment/reference waveform at 8kHz.
        device: Device to run inference on.

    Returns:
        1D extracted waveform at 8kHz, same length as mixture.
    """
    mix = mixture.unsqueeze(0).to(device)  # [1, L]
    enr = enrollment.unsqueeze(0).to(device)  # [1, L_aux]

    extracted = model(mix, enr)  # [1, L]
    return extracted.squeeze(0).cpu()  # [L]
