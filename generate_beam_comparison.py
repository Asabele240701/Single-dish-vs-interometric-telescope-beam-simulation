"""
Generates: single_dish_vs_interferometer_beams.png
Six-panel figure (2 rows x 3 columns):
  Row 0 — Single dish:    Aperture | UV coverage | Beam (Airy disk)
  Row 1 — Interferometer: Antenna layout | UV coverage (Earth-rotation arcs) | Dirty beam
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle
from matplotlib.colors import PowerNorm
from scipy.ndimage import zoom

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── Grid parameters ───────────────────────────────────────────────────────────
N = 512          # FFT grid size (pixels)
HALF = N // 2

# ── Plotting style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
})

CMAP_UV   = "inferno"
CMAP_BEAM = "inferno"
CMAP_APT  = "Blues"

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  SINGLE DISH
# ═══════════════════════════════════════════════════════════════════════════════

# — Aperture: filled circle ——————————————————————————————————————————————————
R_dish = int(N * 0.18)          # dish radius in pixels
yy, xx = np.ogrid[-HALF:HALF, -HALF:HALF]
single_aperture = (xx**2 + yy**2 <= R_dish**2).astype(float)

# — Beam: |FFT(aperture)|² → Airy disk ———————————————————————————————————————
ft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(single_aperture)))
single_beam = np.abs(ft)**2
single_beam /= single_beam.max()

# — UV coverage: autocorrelation of aperture ——————————————————————————————————
# autocorr = IFFT( |FFT(aperture)|² ) — result is a filled disk, broader than aperture
ac = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(single_aperture))**2)).real
ac = np.clip(ac, 0, None)
single_uv = ac / ac.max()

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  INTERFEROMETER
# ═══════════════════════════════════════════════════════════════════════════════

# — Antenna layout: dense core + sparser arms ————————————————————————————————
def ring_antennas(n, radius, offset_angle=0.0):
    angles = np.linspace(offset_angle, offset_angle + 2 * np.pi, n, endpoint=False)
    return radius * np.cos(angles), radius * np.sin(angles)

# Core cluster (6 antennas, small radius)
cx1, cy1 = ring_antennas(6, 0.08)
# Mid ring (9 antennas)
cx2, cy2 = ring_antennas(9, 0.22, np.pi / 9)
# Outer arm (6 antennas, three arms of 2)
arm_angles = np.array([0, np.pi * 2 / 3, np.pi * 4 / 3])
r_outer = np.array([0.45, 0.65])
cx3 = np.concatenate([r * np.cos(arm_angles) for r in r_outer])
cy3 = np.concatenate([r * np.sin(arm_angles) for r in r_outer])

ant_x = np.concatenate([[0.0], cx1, cx2, cx3])   # include central antenna
ant_y = np.concatenate([[0.0], cy1, cy2, cy3])
N_ant = len(ant_x)

# — UV coverage via Earth-rotation synthesis —————————————————————————————————
# For source at declination δ, hour angle h, projected baseline (u,v):
#   u(h) =  bx · sin(h)  +  by · cos(h)
#   v(h) = (bx · cos(h)  −  by · sin(h)) · sin(δ)
# We sample h over [-4h, +4h] (typical MeerKAT track)

DECL   = np.radians(45)          # source declination
H      = np.linspace(-np.pi / 2, np.pi / 2, 400)  # ±4h → ±π/2 rad
SCALE  = HALF * 0.72             # map physical baseline → pixel

# Build UV grid and record track pixels
uv_grid = np.zeros((N, N), dtype=float)

for i in range(N_ant):
    for j in range(i + 1, N_ant):
        bx = ant_x[i] - ant_x[j]
        by = ant_y[i] - ant_y[j]

        u_track =  bx * np.sin(H) + by * np.cos(H)
        v_track = (bx * np.cos(H) - by * np.sin(H)) * np.sin(DECL)

        # Pixel coordinates (both baseline and conjugate baseline)
        for sign in [1, -1]:
            up = np.round(sign * u_track * SCALE + HALF).astype(int)
            vp = np.round(sign * v_track * SCALE + HALF).astype(int)
            mask = (0 <= up) & (up < N) & (0 <= vp) & (vp < N)
            uv_grid[vp[mask], up[mask]] += 1.0

# Smooth slightly so individual tracks are visible but not single-pixel thin
from scipy.ndimage import gaussian_filter
uv_grid_smooth = gaussian_filter(uv_grid, sigma=0.8)
uv_grid_smooth /= uv_grid_smooth.max()

# — Dirty beam: FFT of UV sampling function ———————————————————————————————————
sampling = (uv_grid > 0).astype(float)
db_ft  = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(sampling)))
dirty_beam = np.abs(db_ft)**2
dirty_beam /= dirty_beam.max()

# ═══════════════════════════════════════════════════════════════════════════════
# 3.  FIGURE
# ═══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(13, 8.5))
gs  = gridspec.GridSpec(2, 3, figure=fig,
                        hspace=0.38, wspace=0.30,
                        left=0.05, right=0.97,
                        top=0.91, bottom=0.06)

axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]

# Helper: zoom window centred on (HALF, HALF)
def crop(img, half_w):
    c = HALF
    return img[c - half_w: c + half_w, c - half_w: c + half_w]

BEAM_ZOOM = 40    # ±40 px around centre for beam panels
UV_ZOOM   = HALF  # full UV plane

# ── Row 0: Single dish ────────────────────────────────────────────────────────

# Panel 0,0 — Aperture
ax = axes[0][0]
apt_crop = crop(single_aperture, int(R_dish * 1.7))
ax.imshow(apt_crop, cmap=CMAP_APT, origin="lower", vmin=0, vmax=1)
circ = Circle((apt_crop.shape[1] / 2, apt_crop.shape[0] / 2),
              R_dish, color="steelblue", fill=True, linewidth=0)
ax.add_patch(circ)
ax.set_title("(a) Single-dish aperture\n(uniformly filled)", pad=5)
ax.set_xlabel("Antenna plane $x$")
ax.set_ylabel("Antenna plane $y$")
ax.set_xticks([]); ax.set_yticks([])

# Panel 0,1 — UV coverage
ax = axes[0][1]
uv_crop = crop(single_uv, UV_ZOOM)
im = ax.imshow(uv_crop, cmap=CMAP_UV, origin="lower",
               norm=PowerNorm(gamma=0.4, vmin=0, vmax=1))
ax.set_title("(b) Single-dish $u$-$v$ coverage\n(fully filled — no missing spacings)", pad=5)
ax.set_xlabel("$u$ (E–W spatial frequency)")
ax.set_ylabel("$v$ (N–S spatial frequency)")
ax.set_xticks([]); ax.set_yticks([])
# Mark centre
ax.axhline(UV_ZOOM, color="white", lw=0.4, alpha=0.4)
ax.axvline(UV_ZOOM, color="white", lw=0.4, alpha=0.4)

# Panel 0,2 — Beam
ax = axes[0][2]
b_crop = crop(single_beam, BEAM_ZOOM)
ax.imshow(b_crop, cmap=CMAP_BEAM, origin="lower",
          norm=PowerNorm(gamma=0.35, vmin=0, vmax=1))
ax.set_title("(c) Single-dish primary beam\n(smooth Airy disk, low sidelobes)", pad=5)
ax.set_xlabel("Angular offset $l$")
ax.set_ylabel("Angular offset $m$")
ax.set_xticks([]); ax.set_yticks([])

# ── Row 1: Interferometer ────────────────────────────────────────────────────

# Panel 1,0 — Antenna layout
ax = axes[1][0]
ax.set_facecolor("#f0f4f8")
ax.scatter(ant_x, ant_y, s=28, color="steelblue",
           edgecolors="navy", linewidths=0.5, zorder=3)
# Draw a few baselines to illustrate sampling
rng = np.random.default_rng(7)
pairs = rng.choice(N_ant, size=(14, 2), replace=True)
for i, j in pairs:
    if i != j:
        ax.plot([ant_x[i], ant_x[j]], [ant_y[i], ant_y[j]],
                color="steelblue", lw=0.5, alpha=0.35, zorder=2)
ax.set_xlim(-0.80, 0.80); ax.set_ylim(-0.80, 0.80)
ax.set_aspect("equal")
ax.set_title("(d) Interferometer antenna layout\n(discrete positions — gaps everywhere)", pad=5)
ax.set_xlabel("East–West position")
ax.set_ylabel("North–South position")
ax.set_xticks([]); ax.set_yticks([])

# Panel 1,1 — UV coverage (Earth-rotation arcs)
ax = axes[1][1]
ax.imshow(uv_grid_smooth, cmap=CMAP_UV, origin="lower",
          norm=PowerNorm(gamma=0.5, vmin=0, vmax=1))
ax.set_title("(e) Interferometer $u$-$v$ coverage\n(elliptical arcs; central void = missing spacings)", pad=5)
ax.set_xlabel("$u$ (E–W spatial frequency)")
ax.set_ylabel("$v$ (N–S spatial frequency)")
ax.set_xticks([]); ax.set_yticks([])
# Annotate central void
ax.annotate("missing\nspacings",
            xy=(HALF, HALF), xytext=(HALF + 60, HALF + 60),
            color="white", fontsize=7.5, ha="center",
            arrowprops=dict(arrowstyle="->", color="white", lw=0.8),
            xycoords="data", textcoords="data")

# Panel 1,2 — Dirty beam
ax = axes[1][2]
db_crop = crop(dirty_beam, BEAM_ZOOM)
ax.imshow(db_crop, cmap=CMAP_BEAM, origin="lower",
          norm=PowerNorm(gamma=0.30, vmin=0, vmax=1))
ax.set_title('(f) Interferometer "dirty beam" (PSF)\n(high-res core + strong sidelobe rings)', pad=5)
ax.set_xlabel("Angular offset $l$")
ax.set_ylabel("Angular offset $m$")
ax.set_xticks([]); ax.set_yticks([])

# ── Row labels ────────────────────────────────────────────────────────────────
fig.text(0.005, 0.73, "Single\ndish", va="center", ha="left",
         fontsize=10, fontweight="bold", color="#1a3a5c",
         rotation=90, transform=fig.transFigure)
fig.text(0.005, 0.27, "Inter-\nferometer", va="center", ha="left",
         fontsize=10, fontweight="bold", color="#1a3a5c",
         rotation=90, transform=fig.transFigure)

# ── Column arrows ──────────────────────────────────────────────────────────────
for col, label in enumerate(["Aperture / antenna layout",
                              "$u$-$v$ coverage",
                              "Resulting beam"]):
    x_centre = 0.05 + col * (0.92 / 3) + (0.92 / 6)
    fig.text(x_centre, 0.955, label,
             ha="center", va="center", fontsize=9.5,
             fontweight="bold", color="#333333")

fig.text(0.5, 0.995,
         "From aperture to beam: the causal chain for a single dish and an interferometric array",
         ha="center", va="top", fontsize=11.5, fontweight="bold")

# ── Save ───────────────────────────────────────────────────────────────────────
out = "/home/asabele/Downloads/single_dish_vs_interferometer_beams.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved → {out}")
plt.close()
