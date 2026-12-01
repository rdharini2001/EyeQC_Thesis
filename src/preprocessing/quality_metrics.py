"""Handcrafted fundus quality metrics (thesis Section 3.3, Tables 3.2-3.3).

Every function takes a preprocessed RGB image (uint8) and its retinal mask, as produced by
fundus_prep.process_without_gb, and returns values computed inside the mask.
"""

import numpy as np
import cv2 as cv
from skimage import exposure


def to_gray(img):
    """Convert RGB image to float32 grayscale in [0, 1]."""
    if img.ndim == 3:
        gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    else:
        gray = img
    gray = gray.astype(np.float32)
    gray -= gray.min()
    if gray.max() > 0:
        gray /= gray.max()
    return gray


def shannon_entropy(gray, num_bins=256):
    hist, _ = np.histogram(gray.ravel(), bins=num_bins, range=(0.0, 1.0), density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist))


def rms_contrast(gray):
    mu = gray.mean()
    sigma = gray.std()
    eps = 1e-6
    return float(sigma / (mu + eps))


def illumination_nonuniformity(gray, mask=None, grid_size=8):
    """Coefficient of variation of coarse patch-wise mean intensities."""
    if mask is not None:
        gray = np.where(mask > 0, gray, np.nan)

    H, W = gray.shape
    hs, ws = H // grid_size, W // grid_size
    patch_means = []
    for i in range(grid_size):
        for j in range(grid_size):
            patch = gray[i * hs : (i + 1) * hs, j * ws : (j + 1) * ws]
            if mask is not None:
                patch = patch[~np.isnan(patch)]
            if patch.size > 0:
                patch_means.append(patch.mean())
    patch_means = np.array(patch_means)
    if patch_means.size == 0:
        return np.nan
    mu_global = gray[~np.isnan(gray)].mean()
    return float(patch_means.std() / (mu_global + 1e-6))


def radial_vignetting(gray, mask=None, num_bins=10):
    """Difference between central (r<=0.3) and peripheral (r>=0.7) mean brightness."""
    H, W = gray.shape
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H / 2.0, W / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_norm = rr / rr.max()

    if mask is not None:
        m = mask > 0
    else:
        m = np.ones_like(gray, dtype=bool)

    center_region = (r_norm <= 0.3) & m
    edge_region = (r_norm >= 0.7) & m

    if center_region.sum() == 0 or edge_region.sum() == 0:
        return np.nan

    mu_center = gray[center_region].mean()
    mu_edge = gray[edge_region].mean()
    return float(mu_center - mu_edge)


def tenengrad_focus(gray):
    """Tenengrad focus measure: mean squared Sobel gradient magnitude."""
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3)
    g2 = gx**2 + gy**2
    return float(g2.mean())


def laplacian_variance(gray):
    lap = cv.Laplacian(gray, cv.CV_32F, ksize=3)
    return float(lap.var())


def edge_density(gray, mask=None, low=50, high=150):
    edges = cv.Canny((gray * 255).astype(np.uint8), low, high)
    if mask is not None:
        edges = np.where(mask > 0, edges, 0)
        denom = (mask > 0).sum()
    else:
        denom = gray.size
    if denom == 0:
        return np.nan
    return float((edges > 0).sum() / denom)


def saturation_fraction(img, mask=None, sat_thresh_low=0.01, sat_thresh_high=0.99):
    """Fraction of pixels near 0 or max intensity in any channel."""
    img_f = img.astype(np.float32) / 255.0
    if mask is not None:
        m = mask > 0
        if img_f.ndim == 3:
            m = np.repeat(m[..., None], 3, axis=2)
        vals = img_f[m]
    else:
        vals = img_f
    if vals.size == 0:
        return np.nan
    return float(((vals <= sat_thresh_low) | (vals >= sat_thresh_high)).mean())


def fundus_fill_ratio(mask):
    """Fraction of non-zero pixels in mask."""
    if mask is None:
        return np.nan
    return float((mask > 0).sum() / mask.size)


def dark_border_ratio(gray, mask=None, frac=0.05, thresh=0.1):
    """Fraction of dark pixels in an outer border band."""
    H, W = gray.shape
    bw = max(1, int(W * frac))
    bh = max(1, int(H * frac))

    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    if mask is not None:
        border_mask &= mask > 0

    vals = gray[border_mask]
    if vals.size == 0:
        return np.nan
    return float((vals < thresh).mean())


def compute_glcm_simple(gray, distances=[1], angles=[0], levels=8):
    """Simple NumPy-based GLCM (0 deg, unit offset, 8 grey levels; thesis Table 3.3)."""
    g = (gray * (levels - 1)).astype(np.uint8)
    H, W = g.shape

    glcm = np.zeros((levels, levels), dtype=np.float32)

    for d in distances:
        for angle in angles:
            dy = int(np.round(np.sin(angle)))
            dx = int(np.round(np.cos(angle)))
            for i in range(H - d * abs(dy)):
                for j in range(W - d * abs(dx)):
                    i2 = i + dy * d
                    j2 = j + dx * d
                    p1 = g[i, j]
                    p2 = g[i2, j2]
                    glcm[p1, p2] += 1

    glcm /= glcm.sum() + 1e-8
    return glcm


def glcm_features_numpy(gray, mask=None):
    """Haralick contrast / energy / homogeneity / correlation on a 64x64 downsample."""
    g = cv.resize(gray, (64, 64), interpolation=cv.INTER_AREA)

    if mask is not None:
        m = cv.resize(mask.astype(np.uint8), (64, 64)) > 0
        g = np.where(m, g, 0)

    glcm = compute_glcm_simple(g)

    i, j = np.meshgrid(np.arange(glcm.shape[0]), np.arange(glcm.shape[1]))
    diff = (i - j) ** 2

    contrast = np.sum(diff * glcm)
    energy = np.sum(glcm**2)
    homogeneity = np.sum(glcm / (1 + np.abs(i - j)))
    mean_i = np.sum(i * glcm)
    mean_j = np.sum(j * glcm)
    std_i = np.sqrt(np.sum((i - mean_i) ** 2 * glcm))
    std_j = np.sqrt(np.sum((j - mean_j) ** 2 * glcm))
    correlation = np.sum((i - mean_i) * (j - mean_j) * glcm / (std_i * std_j + 1e-6))

    return {
        "glcm_contrast_mean": float(contrast),
        "glcm_energy_mean": float(energy),
        "glcm_homogeneity_mean": float(homogeneity),
        "glcm_correlation_mean": float(correlation),
    }


def compute_quality_metrics(rgb_img, mask=None):
    """
    Compute the full handcrafted quality metric suite on a preprocessed
    RGB fundus image + optional mask. Returns a flat dict (thesis Table 3.2).
    """
    if rgb_img.dtype != np.uint8:
        rgb = exposure.rescale_intensity(rgb_img, out_range=(0, 255)).astype(np.uint8)
    else:
        rgb = rgb_img

    gray = to_gray(rgb)

    if mask is not None and mask.ndim == 3:
        mask_gray = cv.cvtColor(mask, cv.COLOR_RGB2GRAY)
    else:
        mask_gray = mask

    metrics = {}

    if mask_gray is not None:
        vals = gray[mask_gray > 0]
    else:
        vals = gray.ravel()

    if vals.size == 0:
        vals = gray.ravel()

    metrics["intensity_mean"] = float(vals.mean())
    metrics["intensity_std"] = float(vals.std())
    metrics["rms_contrast"] = rms_contrast(
        gray if mask_gray is None else np.where(mask_gray > 0, gray, np.nan)
    )

    metrics["illumination_nonuniformity"] = illumination_nonuniformity(gray, mask_gray)
    metrics["radial_vignetting"] = radial_vignetting(gray, mask_gray)

    metrics["tenengrad"] = tenengrad_focus(gray)
    metrics["laplacian_var"] = laplacian_variance(gray)
    metrics["edge_density"] = edge_density(gray, mask_gray)

    metrics["saturation_fraction"] = saturation_fraction(rgb, mask_gray)

    r, g, b = [rgb[..., i].astype(np.float32) / 255.0 for i in range(3)]
    if mask_gray is not None:
        m = mask_gray > 0
        r_vals = r[m]
        g_vals = g[m]
        b_vals = b[m]
    else:
        r_vals = r.ravel()
        g_vals = g.ravel()
        b_vals = b.ravel()

    metrics["r_mean"] = float(r_vals.mean())
    metrics["g_mean"] = float(g_vals.mean())
    metrics["b_mean"] = float(b_vals.mean())
    metrics["color_cast_rg"] = float(metrics["r_mean"] - metrics["g_mean"])
    metrics["color_cast_rb"] = float(metrics["r_mean"] - metrics["b_mean"])

    metrics["fundus_fill_ratio"] = fundus_fill_ratio(mask_gray)
    metrics["dark_border_ratio"] = dark_border_ratio(gray, mask_gray)

    metrics["entropy"] = shannon_entropy(
        gray if mask_gray is None else np.where(mask_gray > 0, gray, 0)
    )

    try:
        glcm_feats = glcm_features_numpy(gray, mask_gray)
        metrics.update(glcm_feats)
    except Exception as e:
        print("GLCM failed:", e)

    return metrics
