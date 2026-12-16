"""Model code copied from ALMA_Disk.ipynb."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from astropy.io import fits
from astropy.visualization import ZScaleInterval


def load_fits_image(fp, layer: int = 0) -> np.ndarray:
    with fits.open(fp, memmap=False) as hdul:
        # Try each HDU until we find one with 2D+ data
        data = None
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                data = hdu.data
                break
        if data is None:
            raise ValueError(f"No valid data found in any HDU")

        # Squeeze all length-1 axes (handles (1,1,4,600,600) etc.)
        data = np.squeeze(data)

        if data.ndim == 2:
            return data.astype(np.float32)          # already 2D
        elif data.ndim == 3:
            return data[layer].astype(np.float32)   # (layers, H, W)
        elif data.ndim == 4:
            return data[0, layer].astype(np.float32)
        else:
            raise ValueError(f"Unexpected data shape after squeeze: {data.shape}")


def normalize_image(img: np.ndarray, method: str = 'zscale') -> np.ndarray:
    """
    Normalize a 2-D image to [0, 1].

    Parameters
    ~~~~~~~~~~~
    img    : 2-D float32 array
    method : 'zscale' (astronomical ZScale — contrast-preserving)
             'minmax' (simple global min–max)
             'percentile' (1st–99th percentile clip then rescale)
    """
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

    if method == 'zscale':
        interval = ZScaleInterval(contrast=0.25)
        vmin, vmax = interval.get_limits(img)
    elif method == 'percentile':
        vmin, vmax = np.percentile(img, [1, 99])
    else:  # minmax
        vmin, vmax = img.min(), img.max()

    if vmax == vmin:
        return np.zeros_like(img)
    img = np.clip(img, vmin, vmax)
    return (img - vmin) / (vmax - vmin)


def preprocess_image(img: np.ndarray, target_size: int = 128) -> np.ndarray:
    """
    Full preprocessing pipeline for a single disk image:
      1. ZScale normalization
      2. Centre-crop / resize to target_size × target_size
      3. Gaussian background subtraction (optional — removes smooth background)

    Returns float32 array in [0,1].
    """
    from scipy.ndimage import gaussian_filter

    img = normalize_image(img, method='zscale')

    # Soft background subtraction
    # To suppress large-scale smooth emission and enhance substructure.

    bg = gaussian_filter(img, sigma=target_size // 4)
    img = np.clip(img - bg * 0.5, 0, None)

    # Re-normalise after background subtraction

    if img.max() > 0:
        img /= img.max()

    # Resize using torch for speed

    t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(target_size, target_size),
                      mode='bilinear', align_corners=False)
    return t.squeeze().numpy()


class ConvBlock(nn.Module):
    """Convolution → BatchNorm → LeakyReLU."""
    def __init__(self, in_ch, out_ch, kernel=3, stride=2, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): return self.block(x)


class ConvTBlock(nn.Module):
    """ConvTranspose → BatchNorm → ReLU (+ optional Sigmoid at final layer)."""
    def __init__(self, in_ch, out_ch, kernel=4, stride=2, padding=1, final=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel, stride, padding, bias=False),
        ]
        if not final:
            layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        else:
            layers += [nn.Sigmoid()]
        self.block = nn.Sequential(*layers)
    def forward(self, x): return self.block(x)


class DiskAutoEncoder(nn.Module):
    """
    Convolutional Autoencoder tailored for 128×128 single-channel disk images.

    The encoder compresses (1,128,128) → latent_dim.
    The decoder reconstructs latent_dim → (1,128,128).

    Spatial resolution ladder:
      128 → 64 → 32 → 16 → 8   (encoder)
        8 → 16 → 32 → 64 → 128  (decoder)
    """

    def __init__(self, latent_dim: int = 128, img_size: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size   = img_size

        # ~~ Encoder ~~
        self.enc = nn.Sequential(
            ConvBlock(1,   32),    # 128→64
            ConvBlock(32,  64),    # 64→32
            ConvBlock(64, 128),    # 32→16
            ConvBlock(128, 256),   # 16→8
        )
        self.bottleneck_hw = img_size // 16
        flat_dim = 256 * self.bottleneck_hw ** 2

        self.fc_enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, latent_dim),
        )

        # ~~ Decoder ~~
        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, flat_dim),
            nn.ReLU(),
        )

        self.dec = nn.Sequential(
            ConvTBlock(256, 128),          # 8→16
            ConvTBlock(128,  64),          # 16→32
            ConvTBlock(64,   32),          # 32→64
            ConvTBlock(32,    1, final=True),  # 64→128
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map an image batch to latent vectors."""
        h = self.enc(x)
        return self.fc_enc(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct images from latent vectors."""
        h = self.fc_dec(z)
        h = h.view(-1, 256, self.bottleneck_hw, self.bottleneck_hw)
        return self.dec(h)

    def forward(self, x: torch.Tensor):
        z    = self.encode(x)
        recon = self.decode(z)
        return recon, z


def compute_morphological_features(img: np.ndarray) -> dict:
    """
    Compute a set of interpretable morphological features from a disk image.

    Features:
      - total_flux      : sum of all pixel values (total emission)
      - peak_flux       : maximum pixel value
      - central_flux    : mean flux in central 20% radius
      - ring_fraction   : fraction of flux in 30–70% radial annulus
      - outer_fraction  : fraction of flux in >70% radial annulus
      - n_bright_regions: rough count of bright blobs (gap/ring proxy)
      - radial_std      : std of radial brightness profile (structure proxy)
      - asymmetry       : L–R intensity asymmetry (spiral proxy)
    """
    H, W = img.shape
    cy, cx = H / 2, W / 2
    Y, X   = np.ogrid[:H, :W]
    r      = np.sqrt((X - cx)**2 + (Y - cy)**2) / (min(H, W) / 2)  # normalised radius

    total_flux      = img.sum()
    peak_flux       = img.max()
    central_flux    = img[r < 0.20].mean() if (r < 0.20).any() else 0
    ring_flux       = img[(r >= 0.30) & (r < 0.70)].sum()
    outer_flux      = img[r >= 0.70].sum()
    ring_fraction   = ring_flux / (total_flux + 1e-10)
    outer_fraction  = outer_flux / (total_flux + 1e-10)

    # Radial profile std (measures how structured the emission is)
    n_rbins = 20
    r_edges = np.linspace(0, 1, n_rbins + 1)
    radial_prof = [img[(r >= r_edges[i]) & (r < r_edges[i+1])].mean()
                   for i in range(n_rbins)
                   if (r >= r_edges[i]).any() and (r < r_edges[i+1]).any()]
    radial_std = np.std(radial_prof) if radial_prof else 0

    # Left–Right asymmetry
    left  = img[:, :W//2].sum()
    right = img[:, W//2:].sum()
    asymmetry = abs(left - right) / (left + right + 1e-10)

    # Bright blob count via simple thresholding
    from scipy.ndimage import label as sp_label
    thresh = img.max() * 0.5
    labeled, n_blobs = sp_label(img > thresh)

    return dict(
        total_flux=total_flux,
        peak_flux=peak_flux,
        central_flux=central_flux,
        ring_fraction=ring_fraction,
        outer_fraction=outer_fraction,
        radial_std=radial_std,
        asymmetry=asymmetry,
        n_bright_regions=n_blobs,
    )
