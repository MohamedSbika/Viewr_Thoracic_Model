import numpy as np
import torch
import torchxrayvision as xrv
import torchvision
from typing import Union


def preprocess_cxr(
    image: Union[np.ndarray, torch.Tensor],
    return_original_size: bool = False,
) -> torch.Tensor:
    """
    Pre-process a chest-X-ray for TorchXRayVision DenseNet-121
    (densenet121-res224-all).

    Steps
    -----
      1. RGB → mono, np.float32
      2. TorchXRayVision HU-style normalisation
      3. Add channel dim  → (1,H,W)
      4. Centre-crop & resize to 224
      5. Tensor shape     → (1,1,224,224)

    Args
    ----
    image : np.ndarray | torch.Tensor
        2-D (H,W) or 3-D (H,W,3) uint8/float32 image.
    return_original_size : bool
        If True, skip crop/resize and return (1,H,W).

    Returns
    -------
    torch.Tensor
    """

    # ---- to numpy ----------------------------------------------------------
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()

    # ---- RGB → grayscale ---------------------------------------------------
    if image.ndim == 3 and image.shape[2] == 3:
        r, g, b = image[..., 0], image[..., 1], image[..., 2]
        image = 0.299 * r + 0.587 * g + 0.114 * b
    elif image.ndim == 3:                  # e.g. (H,W,1)
        image = image[..., 0]

    image = image.astype(np.float32)       # keep 0-255 range

    # ---- TorchXRayVision normalisation -------------------------------------
    # Scales to roughly [-1024 … +1024] the way the model was trained.
    image = xrv.datasets.normalize(image, 255)

    # ---- return full-res if requested --------------------------------------
    if return_original_size:
        return torch.from_numpy(image)#.unsqueeze(0).float()   # (1,H,W)

    # ---- add channel dim BEFORE transforms ---------------------------------
    image = np.expand_dims(image, axis=0)                     # (1,H,W)

    # ---- centre-crop + resize to 224 ---------------------------------------
    transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    image = transform(image)

    # image = xrv.datasets.XRayCenterCrop()(image)              # (1,cc,cc)
    # image = xrv.datasets.XRayResizer(224)(image)              # (1,224,224)

    # ---- to tensor (1,1,224,224) -------------------------------------------
    return torch.from_numpy(image)#.unsqueeze(0).float()
