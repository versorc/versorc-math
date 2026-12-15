#!/usr/bin/env python3
"""Generate three clean, white-background Matplotlib diagrams for versorc-math v0.2.1.

Pure programmatic Python + Matplotlib (zero generative AI). Produces:
  1. examples/plots/07_v0_2_1_math_milestones.png
       Visual 2x2 mathematical intuition panels (FWHT outlier spreading,
       448-bit VrcQuire64 vs 53-bit f64 window, Cl3Rotor + 3-sphere CGA meet,
       Niklasson SP2 step convergence + BCSR sparsity spy plot).
  2. examples/plots/08_v0_2_1_hardware_orchestration.png
       Left-to-right silicon execution swimlanes across 4 hardware stages
       (RAM/L2 -> L1 64B -> AVX2/SWAR/SPA -> Hardened Output/FFI/Vulkan).
  3. examples/plots/09_v0_2_1_empirical_verification.png
       Empirical verification dashboard with real Matplotlib plots from
       `cargo run --release --example release_showcase`, `test_rotor_audit`,
       and downstream `mopac-rs v0.3.0` runs.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


BG = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"


def configure_style() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#94A3B8"
    plt.rcParams["axes.linewidth"] = 1.0
    plt.rcParams["mathtext.default"] = "regular"


def draw_rich_line(
    fig,
    ax,
    x: float,
    y: float,
    segments: list,
    fontsize: float = 8.6,
    va: str = "center",
    zorder: int = 6,
) -> float:
    """Render inline mixed-style text with pixel-accurate underlines on key terms.

    Each entry in `segments` is a tuple:
        (text, color, bold, underline)
    Returns the final x coordinate in axis-data units.
    """
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    cur_x = x
    for text, color, bold, underline in segments:
        t = ax.text(
            cur_x,
            y,
            text,
            color=color,
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            va=va,
            ha="left",
            zorder=zorder,
        )
        bbox = t.get_window_extent(renderer=renderer)
        p0 = inv.transform((bbox.x0, bbox.y0))
        p1 = inv.transform((bbox.x1, bbox.y1))
        if underline:
            uy = p0[1] - 0.0018
            ax.plot(
                [p0[0], p1[0]],
                [uy, uy],
                color=color,
                linewidth=1.15,
                solid_capstyle="round",
                zorder=zorder + 1,
            )
        cur_x = p1[0]
    return cur_x


def draw_header(fig, ax, badge: str, title: str, subtitle_segments: list, accent: str) -> None:
    ax.plot([0.025, 0.975], [0.892, 0.892], color="#E2E8F0", linewidth=1.4, zorder=1)
    pill = FancyBboxPatch(
        (0.025, 0.928),
        0.132,
        0.036,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=accent,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(pill)
    ax.text(
        0.091,
        0.946,
        badge,
        color="#FFFFFF",
        fontsize=9.5,
        fontweight="bold",
        va="center",
        ha="center",
        zorder=4,
    )
    ax.text(
        0.172,
        0.960,
        title,
        color=TEXT_DARK,
        fontsize=16.8,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=4,
    )
    draw_rich_line(fig, ax, 0.172, 0.914, subtitle_segments, fontsize=9.8, va="center", zorder=4)


def draw_footer(ax, text: str) -> None:
    bar = FancyBboxPatch(
        (0.025, 0.016),
        0.950,
        0.040,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(bar)
    ax.text(
        0.50,
        0.036,
        text,
        color="#1E293B",
        fontsize=8.9,
        fontfamily="DejaVu Sans Mono",
        va="center",
        ha="center",
        zorder=3,
    )


def draw_section_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    category_label: str,
    accent: str,
    tint: str,
) -> None:
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor=tint,
        edgecolor=accent,
        linewidth=1.6,
        zorder=1,
    )
    ax.add_patch(outer)
    hdr = FancyBboxPatch(
        (x + 0.010, y + h - 0.044),
        w - 0.020,
        0.034,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=accent,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w * 0.5,
        y + h - 0.027,
        category_label,
        color="#FFFFFF",
        fontsize=9.6,
        fontweight="bold",
        va="center",
        ha="center",
        zorder=3,
    )


def draw_inner_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    module: str,
    bullets: list,
    accent: str,
) -> None:
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.003,rounding_size=0.010",
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=1.1,
        zorder=3,
    )
    ax.add_patch(card)
    bar = FancyBboxPatch(
        (x + 0.003, y + 0.008),
        0.0055,
        h - 0.016,
        boxstyle="round,pad=0.0,rounding_size=0.002",
        facecolor=accent,
        edgecolor="none",
        zorder=4,
    )
    ax.add_patch(bar)
    ax.text(
        x + 0.018,
        y + h - 0.016,
        title,
        color=TEXT_DARK,
        fontsize=10.2,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=5,
    )
    ax.text(
        x + 0.018,
        y + h - 0.044,
        module,
        color=accent,
        fontsize=8.3,
        fontfamily="DejaVu Sans Mono",
        fontweight="bold",
        va="top",
        ha="left",
        zorder=5,
    )
    body_top = y + h - 0.076
    body_h = h - 0.088
    step = body_h / max(len(bullets), 1)
    for idx, line in enumerate(bullets):
        ax.text(
            x + 0.018,
            body_top - idx * step,
            line,
            color="#334155",
            fontsize=8.5,
            va="top",
            ha="left",
            zorder=5,
        )


def draw_arrow(ax, p0, p1, color="#475569", lw=1.8):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=color,
        linewidth=lw,
        zorder=6,
    )
    ax.add_patch(arr)


def fwht_inplace(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform matching DyadicWalshVersor."""
    a = x.astype(np.float64).copy()
    n = len(a)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            u = a[i : i + h].copy()
            v = a[i + h : i + 2 * h].copy()
            a[i : i + h] = u + v
            a[i + h : i + 2 * h] = u - v
        h *= 2
    a /= np.sqrt(n)
    return a


# =============================================================================
# DIAGRAM 1: VISUAL MATHEMATICAL MILESTONES (2x2 REAL MATPLOTLIB PLOTS)
# =============================================================================
def generate_diagram_1_math(out_path: str) -> None:
    fig = plt.figure(figsize=(15.5, 9.5), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    draw_header(
        fig,
        ax,
        "1 / 3  ·  v0.2.1",
        "versorc-math v0.2.1 -- Visual Mathematical Milestones",
        [
            ("Four visual transformations across ", TEXT_MUTED, False, False),
            ("Conway-Sloane E8", "#1D4ED8", True, True),
            (" · ", TEXT_MUTED, False, False),
            ("VrcQuire64", "#047857", True, True),
            (" · ", TEXT_MUTED, False, False),
            ("Cl3Rotor / CgaSphere64", "#6D28D9", True, True),
            (" · ", TEXT_MUTED, False, False),
            ("Niklasson SP2", "#BE123C", True, True),
        ],
        "#1D4ED8",
    )

    # 2x2 Subcategory Frames
    draw_section_box(
        ax, 0.025, 0.495, 0.462, 0.378,
        "A. AI & LLM GEOMETRY: FWHT OUTLIER SPREADING + E8 LATTICE & YaRN",
        "#1D4ED8", "#F8FAFC",
    )
    draw_section_box(
        ax, 0.513, 0.495, 0.462, 0.378,
        "B. EXACT ARITHMETIC: 448-BIT VrcQuire64 vs 53-BIT IEEE-754 f64",
        "#047857", "#F8FAFC",
    )
    draw_section_box(
        ax, 0.025, 0.078, 0.462, 0.395,
        "C. 3D & CONFORMAL GA: Cl3Rotor SOUTH POLE + Cl(4,1) TRIPLE SPHERE",
        "#6D28D9", "#F8FAFC",
    )
    draw_section_box(
        ax, 0.513, 0.078, 0.462, 0.395,
        "D. QUANTUM CHEMISTRY O(N): NIKLASSON SP2 STEP & BCSR SPARSITY",
        "#BE123C", "#F8FAFC",
    )

    # =========================================================================
    # PANEL A: REAL BEFORE vs AFTER DyadicWalshVersor (FWHT) ON HEAVY-TAILED WEIGHTS
    # =========================================================================
    rng = np.random.default_rng(2026021)
    n_w = 1024
    w_raw = rng.normal(0.0, 0.08, size=n_w)
    spike_idx = np.arange(0, n_w, 128)
    w_raw[spike_idx] *= 9.0
    signs = rng.choice([-1.0, 1.0], size=n_w)
    w_rot = fwht_inplace(w_raw * signs)

    ax_a1 = fig.add_axes([0.068, 0.592, 0.162, 0.205], facecolor="#FFFFFF")
    ax_a1.plot(np.arange(n_w), w_raw, color="#DC2626", linewidth=0.75, alpha=0.88)
    ax_a1.scatter(spike_idx, w_raw[spike_idx], color="#991B1B", s=16, zorder=4)
    ax_a1.set_title("Before: Raw Weights (9x Spikes)", fontsize=8.3, fontweight="bold", color="#B91C1C", pad=5)
    ax_a1.set_ylim(-1.05, 1.05)
    ax_a1.set_xlim(0, n_w)
    ax_a1.set_xticks([0, 512, 1024])
    ax_a1.tick_params(labelsize=7.3, colors="#334155")
    ax_a1.set_ylabel("Weight Value", fontsize=7.6, color="#334155")
    ax_a1.grid(True, color="#E2E8F0", linestyle=":", linewidth=0.7)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.annotate("Outliers clip\nscalar INT4", (spike_idx[1], w_raw[spike_idx[1]]),
                   xytext=(240, 0.62), fontsize=7.0, fontweight="bold", color="#B91C1C",
                   arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9))

    # Transformation arrow between ax_a1 and ax_a2
    draw_arrow(ax, (0.236, 0.694), (0.283, 0.694), color="#1D4ED8", lw=2.2)
    ax.text(0.2595, 0.722, "FWHT", color="#1D4ED8", fontsize=8.0, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(0.2595, 0.674, "O(N log N)", color="#475569", fontsize=7.0, ha="center", va="top", zorder=7)

    ax_a2 = fig.add_axes([0.296, 0.592, 0.174, 0.205], facecolor="#FFFFFF")
    ax_a2.plot(np.arange(n_w), w_rot, color="#1D4ED8", linewidth=0.75, alpha=0.90)
    for lvl in [-0.24, -0.08, 0.08, 0.24]:
        ax_a2.axhline(lvl, color="#60A5FA", linestyle="--", linewidth=0.75, alpha=0.8)
    ax_a2.set_title("After: Isotropic (E8 / INT4 Ready)", fontsize=8.3, fontweight="bold", color="#1D4ED8", pad=5)
    ax_a2.set_ylim(-1.05, 1.05)
    ax_a2.set_xlim(0, n_w)
    ax_a2.set_xticks([0, 512, 1024])
    ax_a2.set_yticklabels([])
    ax_a2.tick_params(labelsize=7.3, colors="#334155")
    ax_a2.grid(True, color="#E2E8F0", linestyle=":", linewidth=0.7)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.text(512, 0.68, "No spikes -> packs cleanly\nE8 (2.25 bpw, 14.22x)\nClifford4 (4.25 bpw, cos 0.995)",
               fontsize=7.0, fontweight="bold", color="#1E3A8A", ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8))

    # Emphasized underlined takeaway lines inside Panel A
    draw_rich_line(
        fig, ax, 0.042, 0.544,
        [
            ("Orthogonal ", "#334155", False, False),
            ("DyadicWalshVersor", "#1D4ED8", True, True),
            (" preserves <W, x> exactly for ", "#334155", False, False),
            ("Conway-Sloane E8", "#1D4ED8", True, True),
            (" & ", "#334155", False, False),
            ("TurboQuant64", "#1D4ED8", True, True),
            (".", "#334155", False, False),
        ],
        fontsize=7.9,
    )
    draw_rich_line(
        fig, ax, 0.042, 0.514,
        [
            ("Long context: ", "#334155", False, False),
            ("PlanarSpinorBank", "#1D4ED8", True, True),
            (" (", "#334155", False, False),
            ("YaRN", "#1D4ED8", True, True),
            (" 4K->32K) + ", "#334155", False, False),
            ("Partial-NeoX", "#1D4ED8", True, True),
            (" (tail err ", "#334155", False, False),
            ("0.00e0", "#0F172A", True, False),
            (").", "#334155", False, False),
        ],
        fontsize=7.9,
    )

    # =========================================================================
    # PANEL B: VISUAL BIT-WINDOW DIAGRAM (53-BIT f64 vs 448-BIT VrcQuire64)
    # =========================================================================
    ax_b = fig.add_axes([0.538, 0.614, 0.422, 0.200], facecolor="#FFFFFF")
    ax_b.set_xlim(-145, 335)
    ax_b.set_ylim(0.05, 3.40)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_yticks([])
    ax_b.set_xticks([-128, -20, 66, 192, 319])
    ax_b.set_xticklabels(["2^-128", "1e-6 / 1.0", "1e20 (2^66)", "2^192", "2^+319"], fontsize=7.3, color=TEXT_DARK)
    ax_b.tick_params(axis="x", pad=3)

    # Track 1 (Top): IEEE-754 f64 narrow 53-bit sliding window
    ax_b.text(-135, 3.08, "IEEE-754 f64 (53-bit sliding mantissa window)", fontsize=8.0, fontweight="bold", color="#B91C1C", va="center")
    ax_b.add_patch(Rectangle((-128, 2.26), 447, 0.52, facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.0, ls="--", zorder=2))
    ax_b.add_patch(Rectangle((14, 2.24), 54, 0.56, facecolor="#DC2626", edgecolor="#7F1D1D", lw=1.2, alpha=0.92, zorder=3))
    ax_b.text(41, 2.52, "53b", color="#FFFFFF", fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=4)
    ax_b.scatter([66], [2.52], color="#FEF08A", edgecolor="#7F1D1D", s=45, zorder=5)
    ax_b.scatter([-20, 0], [2.52, 2.52], marker="x", color="#B91C1C", s=42, lw=1.8, zorder=5)
    ax_b.text(-78, 2.52, "LOST!", color="#B91C1C", fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=5)
    ax_b.text(200, 2.52, "1e20 + 1 + 1e-6 - 1e20 = 0.000000", color="#B91C1C", fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=5)

    # Track 2 (Bottom): VrcQuire64 continuous 448-bit fixed super-accumulator
    ax_b.text(-135, 1.56, "VrcQuire64 (448-bit fixed register = 7 x u64 in 64 B)", fontsize=8.0, fontweight="bold", color="#047857", va="center")
    ax_b.add_patch(Rectangle((-128, 0.72), 447, 0.56, facecolor="#D1FAE5", edgecolor="#047857", lw=1.5, zorder=2))
    for wx in range(-64, 319, 64):
        ax_b.plot([wx, wx], [0.72, 1.28], color="#34D399", lw=0.9, ls=":", zorder=3)
    ax_b.scatter([-20, 0, 66], [1.00, 1.00, 1.00], color="#047857", edgecolor="#FFFFFF", s=50, zorder=5)
    ax_b.text(198, 1.00, "Exact = 1.000001 (bit-identical)", color="#065F46", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=5)

    # Subtle vertical alignment guides for the 3 active exponent positions
    for gx in [-20, 0, 66]:
        ax_b.plot([gx, gx], [0.12, 2.24], color="#94A3B8", lw=0.75, ls=":", zorder=1)
    ax_b.text(-24, 0.34, "2^-20", fontsize=6.6, color="#047857", fontweight="bold", ha="right", va="center")
    ax_b.text(4, 0.34, "2^0", fontsize=6.6, color="#047857", fontweight="bold", ha="left", va="center")

    draw_rich_line(
        fig, ax, 0.530, 0.544,
        [
            ("VrcQuire64", "#047857", True, True),
            (" (", "#334155", False, False),
            ("sum_f64_exact", "#047857", True, False),
            (" / ", "#334155", False, False),
            ("dot_f32_exact", "#047857", True, False),
            ("): ", "#334155", False, False),
            ("order-independent", "#0F172A", True, True),
            (" exact reductions.", "#334155", False, False),
        ],
        fontsize=7.9,
    )
    draw_rich_line(
        fig, ax, 0.530, 0.514,
        [
            ("Also hardened: ", "#334155", False, False),
            ("EisensteinA3Lattice", "#047857", True, True),
            (" exact CVP & ", "#334155", False, False),
            ("CkPlane3D", "#047857", True, True),
            (" dual reflections.", "#334155", False, False),
        ],
        fontsize=7.9,
    )

    # =========================================================================
    # PANEL C: Cl3Rotor SOUTH-POLE CONTINUITY + Cl(4,1) TRIPLE SPHERE MEET
    # =========================================================================
    # Left sub-plot: Exact verbatim values from `cargo run --release --example release_showcase`
    ax_c1 = fig.add_axes([0.062, 0.185, 0.175, 0.210], facecolor="#FFFFFF")
    dxs = np.array([1e-5, 1e-6, 1e-7, 1e-8, 1e-9])
    naive_real = np.array([5.03e-6, 1.12e-3, 3.39e-1, 4.70e-1, 5.43e-3])
    cl3_l2 = np.array([1.11e-16, 4.44e-16, 7.77e-16, 3.33e-16, 4.44e-16])
    # Cl3 L=1 is literally 0.00e0 at dx=1e-5 (and dx=0.0); plot exact non-zero points on log axis
    dxs_l1_nz = np.array([1e-6, 1e-7, 1e-8, 1e-9])
    cl3_l1_nz = np.array([4.44e-16, 5.55e-16, 2.22e-16, 2.22e-16])

    ax_c1.loglog(dxs, naive_real, color="#DC2626", ls="--", marker="^", ms=4.5, lw=1.6, label="Naive 1/(1+uz) f64")
    ax_c1.loglog(dxs, cl3_l2, color="#6D28D9", marker="s", ms=4.5, lw=1.9, label="Cl3Rotor L=2 (d)")
    ax_c1.loglog(dxs_l1_nz, cl3_l1_nz, color="#059669", marker="o", ms=4.5, lw=1.8, label="Cl3Rotor L=1 (p)")
    ax_c1.scatter([1e-5], [5.5e-17], color="#059669", marker="v", s=26, zorder=5)
    ax_c1.text(7.5e-6, 5.5e-17, "0.0", color="#059669", fontsize=6.4, fontweight="bold", va="center", ha="left")
    ax_c1.annotate("dx=0: NaN!", (1e-9, 5.43e-3), xytext=(3e-8, 1.8e-4), fontsize=6.5, fontweight="bold", color="#B91C1C",
                   arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.9))
    ax_c1.invert_xaxis()
    ax_c1.set_ylim(2.5e-17, 5.0)
    ax_c1.set_title("South-Pole Sweep (u_z -> -1)", fontsize=8.2, fontweight="bold", color="#5B21B6", pad=5)
    ax_c1.set_xlabel("dx -> 0 (Angstrom)", fontsize=7.4, color="#334155")
    ax_c1.set_ylabel("||R*R^T - I||_inf", fontsize=7.4, color="#334155")
    ax_c1.tick_params(labelsize=7.0, colors="#334155")
    ax_c1.grid(True, which="major", color="#E2E8F0", ls=":", lw=0.7)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.legend(loc="center left", fontsize=6.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Right sub-plot: Real Cl(4,1) 3-sphere intersection (XY projection of s1, s2, s3)
    ax_c2 = fig.add_axes([0.285, 0.185, 0.185, 0.210], facecolor="#FFFFFF")
    s_centers = [(0.0, 0.0, "#2563EB", "S1"), (2.0, 0.0, "#059669", "S2"), (1.0, np.sqrt(3.0), "#D97706", "S3")]
    for sx, sy, col, lbl in s_centers:
        ax_c2.add_patch(Circle((sx, sy), 2.0, facecolor=col, alpha=0.10, edgecolor=col, lw=1.4))
        ax_c2.scatter([sx], [sy], color=col, s=16, zorder=4)
        off_y = -0.35 if sy == 0.0 else 0.35
        ax_c2.text(sx, sy + off_y, lbl, color=col, fontsize=7.4, fontweight="bold", ha="center", va="center")
    # Radical intersection chord between S1 and S2 (x = 1.0)
    ax_c2.plot([1.0, 1.0], [-np.sqrt(3.0), np.sqrt(3.0)], color="#7C3AED", ls="--", lw=1.2, alpha=0.8)
    # Exact triple points projected to XY: (1.0, 0.5774, +/-1.6330)
    ax_c2.scatter([1.0], [1.0 / np.sqrt(3.0)], color="#BE123C", edgecolor="#FFFFFF", s=65, marker="*", zorder=6)
    ax_c2.annotate(
        "2 Triple Points\nz = +/-1.633 A\n|P.S| = 2.2e-16",
        (1.0, 1.0 / np.sqrt(3.0)),
        xytext=(2.15, 2.15),
        fontsize=6.8,
        fontweight="bold",
        color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#BE123C", lw=1.0),
    )
    ax_c2.set_aspect("equal")
    ax_c2.set_xlim(-2.3, 4.4)
    ax_c2.set_ylim(-2.3, 4.0)
    ax_c2.set_title("Cl(4,1) CgaSphere64 3-Sphere Meet", fontsize=8.2, fontweight="bold", color="#5B21B6", pad=5)
    ax_c2.tick_params(labelsize=6.8, colors="#334155")
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    draw_rich_line(
        fig, ax, 0.042, 0.130,
        [
            ("Cl3Rotor", "#6D28D9", True, True),
            (": zero-", "#334155", False, False),
            ("sin/cos/sqrt", "#0F172A", True, False),
            (" L=1/L=2 frames, ", "#334155", False, False),
            ("1 ULP median", "#6D28D9", True, True),
            (" vs OpenMOPAC.", "#334155", False, False),
        ],
        fontsize=7.9,
    )
    draw_rich_line(
        fig, ax, 0.042, 0.098,
        [
            ("CgaSphere64", "#6D28D9", True, True),
            (" solves exact ", "#334155", False, False),
            ("COSMO", "#6D28D9", True, True),
            (" molecular cavity triple vertices in ", "#334155", False, False),
            ("Cl(4,1)", "#0F172A", True, False),
            (".", "#334155", False, False),
        ],
        fontsize=7.9,
    )

    # =========================================================================
    # PANEL D: NIKLASSON SP2 POLYNOMIAL STEP PROJECTION + BCSR SPARSITY SPY PLOT
    # =========================================================================
    # Left sub-plot: Real iterative SP2 polynomial mapping x -> {x^2, 2x - x^2}
    ax_d1 = fig.add_axes([0.552, 0.185, 0.180, 0.210], facecolor="#FFFFFF")
    x_eigs = np.linspace(0.0, 1.0, 300)
    # Alternating SP2 steps around half-filling (mu = 0.5)
    y = x_eigs.copy()
    curves = {0: y.copy()}
    for step in range(1, 14):
        if step % 2 == 1:
            y = y * y
        else:
            y = 2.0 * y - y * y
        if step in (3, 7, 13):
            curves[step] = y.copy()

    ax_d1.plot(x_eigs, curves[0], color="#94A3B8", ls=":", lw=1.3, label="Iter 0 (X0)")
    ax_d1.plot(x_eigs, curves[3], color="#FB7185", ls="--", lw=1.5, label="Iter 3")
    ax_d1.plot(x_eigs, curves[7], color="#E11D48", ls="-.", lw=1.7, label="Iter 7")
    ax_d1.plot(x_eigs, curves[13], color="#881337", lw=2.3, label="Iter 13 (P/2)")
    ax_d1.axvline(0.5, color="#64748B", ls=":", lw=0.9)
    ax_d1.text(0.18, 0.85, "Virtual -> 0\nOccupied -> 1", fontsize=6.7, fontweight="bold", color="#881337",
               bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.7))
    ax_d1.set_title("SP2 Spectral Projection (No EVD)", fontsize=8.2, fontweight="bold", color="#9F1239", pad=5)
    ax_d1.set_xlabel("Normalized Fock Eigenvalue", fontsize=7.4, color="#334155")
    ax_d1.set_ylabel("Density X = P / 2", fontsize=7.4, color="#334155")
    ax_d1.tick_params(labelsize=7.0, colors="#334155")
    ax_d1.grid(True, color="#E2E8F0", ls=":", lw=0.7)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)
    ax_d1.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Right sub-plot: Real converged Niklasson SP2 atomic-block matrix (128 atoms = 512 orbs, tau=1e-9)
    # Computed directly from the exact same `build_gapped_chain_fock(128)` Hamiltonian as release_showcase.rs
    ax_d2 = fig.add_axes([0.778, 0.185, 0.175, 0.210], facecolor="#FFFFFF")
    n_at = 128
    dim_a = 4
    n_orb = n_at * dim_a
    fock = np.zeros((n_orb, n_orb), dtype=np.float64)
    diag_vals = [-1.4, -1.0, 1.0, 1.4]
    for a in range(n_at):
        ba = a * dim_a
        for i in range(dim_a):
            fock[ba + i, ba + i] = diag_vals[i]
        for delta in range(1, 5):
            if a + delta < n_at:
                bb = (a + delta) * dim_a
                decay = 0.14 * np.exp(-0.9 * (delta - 1.0))
                for i in range(dim_a):
                    for j in range(dim_a):
                        sgn = 1.0 if (i + j) % 2 == 0 else -0.5
                        val = decay * sgn / (1 + i + j)
                        fock[ba + i, bb + j] = val
                        fock[bb + j, ba + i] = val
    # Gershgorin spectral bounds + exact Niklasson SP2 iterations matching Rust
    row_rad = np.sum(np.abs(fock), axis=1) - np.abs(np.diag(fock))
    e_min = float(np.min(np.diag(fock) - row_rad))
    e_max = float(np.max(np.diag(fock) + row_rad))
    x_mat = (e_max * np.eye(n_orb) - fock) / (e_max - e_min)
    n_occ = n_orb / 2.0
    for _ in range(13):
        x2 = x_mat @ x_mat
        if np.trace(x_mat) >= n_occ:
            x_mat = x2
        else:
            x_mat = 2.0 * x_mat - x2
    # Compute 4x4 atomic block Frobenius norms and exact tau=1e-9 pruning ratio
    p_mat = 2.0 * x_mat
    blk_norms = np.linalg.norm(p_mat.reshape(n_at, dim_a, n_at, dim_a), axis=(1, 3))
    kept_mask = blk_norms >= 1e-9
    blk_nnz_pct = 100.0 * float(np.mean(kept_mask))
    pruned_pct = 100.0 - blk_nnz_pct
    vis_mat = np.where(kept_mask, np.log10(np.maximum(blk_norms, 1e-9)) + 9.0, 0.0)
    ax_d2.imshow(vis_mat, cmap="Reds", interpolation="nearest", vmin=0.0, vmax=9.5)
    ax_d2.set_title("Real SP2 BCSR (128 Atoms, tau=1e-9)", fontsize=7.9, fontweight="bold", color="#9F1239", pad=5)
    ax_d2.set_xlabel("Atom Block Column j", fontsize=7.4, color="#334155")
    ax_d2.set_ylabel("Atom Block Row i", fontsize=7.4, color="#334155")
    ax_d2.set_xticks([0, 64, 127])
    ax_d2.set_yticks([0, 64, 127])
    ax_d2.tick_params(labelsize=7.0, colors="#334155")
    ax_d2.text(85, 28, f"{pruned_pct:.1f}% pruned\n({blk_nnz_pct:.1f}% BlkNNZ)", fontsize=6.7, fontweight="bold", color="#64748B", ha="center",
               bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.8))

    draw_rich_line(
        fig, ax, 0.530, 0.130,
        [
            ("Niklasson SP2", "#BE123C", True, True),
            (" replaces O(N^3) EVD with ", "#334155", False, False),
            ("O(N) sparse BCSR", "#BE123C", True, True),
            (" (", "#334155", False, False),
            ("1x1, 4x4, 9x9", "#0F172A", True, False),
            (").", "#334155", False, False),
        ],
        fontsize=7.9,
    )
    draw_rich_line(
        fig, ax, 0.530, 0.098,
        [
            ("At ", "#334155", False, False),
            ("2,048 orbitals", "#0F172A", True, True),
            (": ", "#334155", False, False),
            ("20.3 ms", "#BE123C", True, False),
            (", |Tr(P)-2N| = ", "#334155", False, False),
            ("2.73e-11", "#0F172A", True, False),
            (", ||P^2-2P||_F = ", "#334155", False, False),
            ("6.88e-8", "#0F172A", True, False),
            (".", "#334155", False, False),
        ],
        fontsize=7.9,
    )

    draw_footer(
        ax,
        "Reproduce all 4 visual panels locally (< 0.3 s):   cargo run --release --example release_showcase   |   github.com/versorc/versorc-math",
    )
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


# =============================================================================
# DIAGRAM 2: HARDWARE ORCHESTRATION -- LEFT-TO-RIGHT SILICON SWIMLANES
# =============================================================================
def draw_stage_node(
    fig,
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title_segs: list,
    body_lines: list,
    accent: str,
    fill: str = "#FFFFFF",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=fill,
        edgecolor=accent,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(box)
    # Top accent line inside node
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.006, y + h - 0.006),
            w - 0.012,
            0.0045,
            boxstyle="round,pad=0.0,rounding_size=0.001",
            facecolor=accent,
            edgecolor="none",
            zorder=4,
        )
    )
    draw_rich_line(fig, ax, x + 0.010, y + h - 0.024, title_segs, fontsize=8.8, va="center", zorder=5)
    top_y = y + h - 0.052
    avail = h - 0.062
    step = avail / max(len(body_lines), 1)
    for idx, segs in enumerate(body_lines):
        draw_rich_line(fig, ax, x + 0.010, top_y - idx * step, segs, fontsize=7.9, va="center", zorder=5)


def generate_diagram_2_hardware(out_path: str) -> None:
    fig = plt.figure(figsize=(15.5, 9.5), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    draw_header(
        fig,
        ax,
        "2 / 3  ·  v0.2.1",
        "versorc-math v0.2.1 -- Hardware Orchestration & Silicon Dataflow",
        [
            ("Left-to-right hot-path execution from ", TEXT_MUTED, False, False),
            ("RAM / L2", "#0369A1", True, True),
            (" -> ", TEXT_MUTED, False, False),
            ("L1 64-Byte Cache Line", "#1D4ED8", True, True),
            (" -> ", TEXT_MUTED, False, False),
            ("AVX2 / FMA / SWAR", "#6D28D9", True, True),
            (" -> ", TEXT_MUTED, False, False),
            ("Zero-Copy FFI & Vulkan", "#047857", True, True),
        ],
        "#047857",
    )

    # 4 Vertical Silicon-Stage Swimcolumns
    stage_x0 = 0.025
    stage_gap = 0.018
    stage_w = (0.950 - 3 * stage_gap) / 4.0
    stages = [
        ("STAGE 1: INPUT / RAM", "Host Buffers & Bounds", "#475569", "#F8FAFC"),
        ("STAGE 2: L1 CACHE (64 B)", "Zero-Padding DOP & BCSR", "#0369A1", "#F0F9FF"),
        ("STAGE 3: SIMD & CORES", "AVX2 256b · SWAR · SPA", "#6D28D9", "#F5F3FF"),
        ("STAGE 4: SAFE OUTPUT", "assert! · FFI · Vulkan", "#047857", "#ECFDF5"),
    ]
    col_xs = []
    for i, (st_title, st_sub, st_col, st_bg) in enumerate(stages):
        cx = stage_x0 + i * (stage_w + stage_gap)
        col_xs.append(cx)
        ax.add_patch(
            FancyBboxPatch(
                (cx, 0.072),
                stage_w,
                0.800,
                boxstyle="round,pad=0.002,rounding_size=0.012",
                facecolor=st_bg,
                edgecolor="#E2E8F0",
                linewidth=1.1,
                zorder=0,
            )
        )
        # Stage top pill
        ax.add_patch(
            FancyBboxPatch(
                (cx + 0.008, 0.822),
                stage_w - 0.016,
                0.042,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=st_col,
                edgecolor="none",
                zorder=2,
            )
        )
        ax.text(cx + stage_w * 0.5, 0.848, st_title, color="#FFFFFF", fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)
        ax.text(cx + stage_w * 0.5, 0.830, st_sub, color="#E2E8F0", fontsize=7.2, ha="center", va="center", zorder=3)

    # Helper for horizontal lane banner with dynamic width
    def draw_lane_tag(y_top: float, label: str, accent: str, width: float) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (0.032, y_top),
                width,
                0.028,
                boxstyle="round,pad=0.002,rounding_size=0.006",
                facecolor=accent,
                edgecolor="none",
                zorder=4,
            )
        )
        ax.text(0.042, y_top + 0.014, label, color="#FFFFFF", fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=5)

    nw = stage_w - 0.018
    nh = 0.168

    # =========================================================================
    # PIPELINE 1 (TOP): QUANTIZED LLM INFERENCE (BLUE)
    # =========================================================================
    y1 = 0.608
    draw_lane_tag(y1 + nh + 0.009, "PIPELINE 1: LOW-BIT LLM MATVEC (E8 / CLIFFORD4)", "#1D4ED8", 0.345)
    draw_stage_node(
        fig, ax, col_xs[0] + 0.009, y1, nw, nh,
        [("FP32 Weights", "#1D4ED8", True, True), (" (512 B/128w)", "#475569", False, False)],
        [
            [("Heavy-tailed matrix + ", "#334155", False, False), ("9x spikes", "#B91C1C", True, False)],
            [("Pre-rotated via ", "#334155", False, False), ("DyadicWalshVersor", "#1D4ED8", True, True)],
            [("Activation Q8: ", "#334155", False, False), ("PreparedClifford4", "#0F172A", True, False)],
        ],
        "#1D4ED8",
    )
    draw_stage_node(
        fig, ax, col_xs[1] + 0.009, y1, nw, nh,
        [("Packed Blocks", "#1D4ED8", True, True), (" (Zero-LUT)", "#475569", False, False)],
        [
            [("E8Dp4aPair128", "#1D4ED8", True, True), (": ", "#334155", False, False), ("36 B", "#0F172A", True, False), (" (14.22x)", "#334155", False, False)],
            [("Clifford4Dp4a", "#1D4ED8", True, True), (": ", "#334155", False, False), ("68 B", "#0F172A", True, False), (" (7.53x)", "#334155", False, False)],
            [("Exact ", "#334155", False, False), ("IEEE FP16", "#0F172A", True, True), (" RNE scales", "#334155", False, False)],
        ],
        "#1D4ED8",
    )
    draw_stage_node(
        fig, ax, col_xs[2] + 0.009, y1, nw, nh,
        [("AVX2 DP4A", "#6D28D9", True, True), (" Fused Kernel", "#475569", False, False)],
        [
            [("256-bit ", "#334155", False, False), ("vpmaddubsw / vpmaddwd", "#6D28D9", True, False)],
            [("SWAR nibble unpack -> INT8 dot", "#334155", False, False)],
            [("Runtime ", "#334155", False, False), ("*_auto", "#0F172A", True, True), (" + scalar fallback", "#334155", False, False)],
        ],
        "#6D28D9",
    )
    draw_stage_node(
        fig, ax, col_xs[3] + 0.009, y1, nw, nh,
        [("Verified Output", "#047857", True, True), (" (13.8 us)", "#0F172A", True, False)],
        [
            [("Runtime ", "#334155", False, False), ("assert!", "#B91C1C", True, True), (" before unsafe AVX2", "#334155", False, False)],
            [("512x1024 C4: ", "#334155", False, False), ("13.8 us", "#047857", True, False), (" (cos 0.995)", "#334155", False, False)],
            [("KV-Cache: ", "#334155", False, False), ("TurboQuant64", "#1D4ED8", True, True), (" / ", "#334155", False, False), ("KvQ8", "#1D4ED8", True, True)],
        ],
        "#047857",
    )
    for k, lbl in enumerate(["FWHT", "L1 load", "assert!"]):
        x_from = col_xs[k] + stage_w - 0.008
        x_to = col_xs[k + 1] + 0.008
        ym = y1 + nh * 0.5
        draw_arrow(ax, (x_from, ym), (x_to, ym), color="#1D4ED8", lw=2.0)
        ax.text((x_from + x_to) * 0.5, ym + 0.014, lbl, color="#1D4ED8", fontsize=6.9, fontweight="bold", ha="center", va="bottom", zorder=7)

    # =========================================================================
    # PIPELINE 2 (MIDDLE): O(N) QUANTUM SP2 PURIFICATION (CRIMSON)
    # =========================================================================
    y2 = 0.362
    draw_lane_tag(y2 + nh + 0.009, "PIPELINE 2: O(N) QUANTUM SP2 PURIFICATION (BCSR + SPA)", "#BE123C", 0.375)
    draw_stage_node(
        fig, ax, col_xs[0] + 0.009, y2, nw, nh,
        [("Dense Fock F", "#BE123C", True, True), (" (Symmetric)", "#475569", False, False)],
        [
            [("O(N^2) ", "#334155", False, False), ("Gershgorin", "#BE123C", True, True), (" spectral bounds", "#334155", False, False)],
            [("Linear map ", "#334155", False, False), ("X0 = (e_max I - F)/dE", "#0F172A", True, False)],
            [("No O(N^3) eigensolver needed", "#334155", False, False)],
        ],
        "#BE123C",
    )
    draw_stage_node(
        fig, ax, col_xs[1] + 0.009, y2, nw, nh,
        [("AlignedVec64", "#BE123C", True, True), (" Atomic BCSR", "#475569", False, False)],
        [
            [("64-byte aligned ", "#334155", False, False), ("1x1 / 4x4 / 9x9", "#0F172A", True, False)],
            [("Dynamic Frobenius prune ", "#334155", False, False), ("tau", "#BE123C", True, False)],
            [("6.3% BlkNNZ", "#BE123C", True, True), (" at 2,048 orbitals", "#334155", False, False)],
        ],
        "#BE123C",
    )
    draw_stage_node(
        fig, ax, col_xs[2] + 0.009, y2, nw, nh,
        [("Gustavson SPA", "#6D28D9", True, True), (" + AVX2 FMA", "#475569", False, False)],
        [
            [("Thread-local epoch ", "#334155", False, False), ("WorkerSpa", "#6D28D9", True, True)],
            [("std::thread::scope", "#0F172A", True, False), (" + ", "#334155", False, False), ("Barrier", "#0F172A", True, False)],
            [("0-malloc", "#BE123C", True, True), (" upper-tri mirror loop", "#334155", False, False)],
        ],
        "#6D28D9",
    )
    draw_stage_node(
        fig, ax, col_xs[3] + 0.009, y2, nw, nh,
        [("Idempotent P", "#047857", True, True), (" (20.3 ms)", "#0F172A", True, False)],
        [
            [("Workspace ", "#334155", False, False), ("assert!", "#B91C1C", True, True), (" before SendPtr", "#334155", False, False)],
            [("2,048 orbs: ", "#334155", False, False), ("20.3 ms", "#047857", True, False), (" (4.3x / 4x N)", "#334155", False, False)],
            [("Ala180 (4,506 orbs): ", "#334155", False, False), ("11.10x vs faer", "#047857", True, True)],
        ],
        "#047857",
    )
    for k, lbl in enumerate(["BCSR", "j >= i", "prune"]):
        x_from = col_xs[k] + stage_w - 0.008
        x_to = col_xs[k + 1] + 0.008
        ym = y2 + nh * 0.5
        draw_arrow(ax, (x_from, ym), (x_to, ym), color="#BE123C", lw=2.0)
        ax.text((x_from + x_to) * 0.5, ym + 0.014, lbl, color="#BE123C", fontsize=6.9, fontweight="bold", ha="center", va="bottom", zorder=7)

    # =========================================================================
    # PIPELINE 3 (BOTTOM): 64-BYTE DOP BYTE-MAP -> SWAR -> FFI / VULKAN (EMERALD)
    # =========================================================================
    y3 = 0.095
    nh3 = 0.190
    draw_lane_tag(y3 + nh3 + 0.009, "PIPELINE 3: 64-BYTE DOP CORE (VrcLine64 / VrcQuire64) & ZERO-COPY BOUNDARIES", "#047857", 0.495)

    # Wide Stage 1+2 container showing the actual 64-byte cache-line byte map!
    wide_w = (col_xs[1] + stage_w - 0.009) - (col_xs[0] + 0.009)
    wx0 = col_xs[0] + 0.009
    ax.add_patch(
        FancyBboxPatch(
            (wx0, y3),
            wide_w,
            nh3,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor="#FFFFFF",
            edgecolor="#047857",
            linewidth=1.5,
            zorder=3,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (wx0 + 0.006, y3 + nh3 - 0.006),
            wide_w - 0.012,
            0.0045,
            boxstyle="round,pad=0.0,rounding_size=0.001",
            facecolor="#047857",
            edgecolor="none",
            zorder=4,
        )
    )
    draw_rich_line(
        fig, ax, wx0 + 0.012, y3 + nh3 - 0.024,
        [
            ("VrcLine64", "#047857", True, True),
            ("  (#[repr(C, align(64))], ", "#475569", False, False),
            ("exactly 64 bytes = 1 L1 cache line", "#0F172A", True, True),
            (", 0 B pad):", "#475569", False, False),
        ],
        fontsize=8.5,
    )
    # 64-byte visual memory blocks
    seg_x = wx0 + 0.012
    seg_w_tot = wide_w - 0.024
    seg_y = y3 + 0.068
    seg_h = 0.078
    segs_64 = [
        ("scales\n16 B (i16x8)", 16, "#1D4ED8", "#DBEAFE"),
        ("blades\n8 B (SWAR)", 8, "#6D28D9", "#EDE9FE"),
        ("payload: 32 B (u32x8)\nQ2.30 fixed-point (~31.6 bits)", 32, "#047857", "#D1FAE5"),
        ("meta\n8 B", 8, "#B45309", "#FEF3C7"),
    ]
    for lbl, nb, ec, fc in segs_64:
        sw = seg_w_tot * (nb / 64.0)
        ax.add_patch(
            FancyBboxPatch(
                (seg_x, seg_y), sw - 0.003, seg_h,
                boxstyle="round,pad=0.001,rounding_size=0.005",
                facecolor=fc, edgecolor=ec, lw=1.3, zorder=4,
            )
        )
        ax.text(seg_x + (sw - 0.003) * 0.5, seg_y + seg_h * 0.5, lbl, color=TEXT_DARK, fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=5)
        seg_x += sw

    draw_rich_line(
        fig, ax, wx0 + 0.012, y3 + 0.032,
        [
            ("Companion 64 B / SoA: ", "#334155", False, False),
            ("VrcQuire64", "#047857", True, True),
            (" (448-bit)  ·  ", "#334155", False, False),
            ("True-SoA", "#0369A1", True, True),
            (" align_z_to_vec (", "#334155", False, False),
            ("7.28 ns/pair", "#0F172A", True, False),
            (")", "#334155", False, False),
        ],
        fontsize=7.9,
    )

    # Stage 3 of Pipeline 3: SWAR + AVX2
    draw_stage_node(
        fig, ax, col_xs[2] + 0.009, y3, nw, nh3,
        [("u64 SWAR", "#6D28D9", True, True), (" + AVX2", "#0F172A", True, False)],
        [
            [("8 Clifford products in ", "#334155", False, False), ("1 u64 reg", "#6D28D9", True, True)],
            [("Branchless metric & reverse", "#334155", False, False)],
            [("Sticky ", "#334155", False, False), ("VRC_META", "#B45309", True, False), (" audit flags", "#334155", False, False)],
            [("448-bit exact carry-free sum", "#334155", False, False)],
        ],
        "#6D28D9",
    )

    # Stage 4 of Pipeline 3: Zero-Copy Interop & Vulkan
    draw_stage_node(
        fig, ax, col_xs[3] + 0.009, y3, nw, nh3,
        [("Zero-Copy FFI", "#047857", True, True), (" & GPU", "#047857", True, True)],
        [
            [("bytemuck::Pod", "#047857", True, True), (" + ", "#334155", False, False), ("serde", "#047857", True, True)],
            [("PyO3 PEP 3118", "#047857", True, True), (" (NumPy, 26 tests)", "#334155", False, False)],
            [("8 ", "#334155", False, False), ("Vulkan 1.1 SPIR-V", "#047857", True, True), (" (spirv-val)", "#334155", False, False)],
            [("SECURITY.md", "#0F172A", True, True), (" + ", "#334155", False, False), ("CodeQL CI", "#0F172A", True, True)],
        ],
        "#047857",
    )

    # Arrows for Pipeline 3
    ym3 = y3 + nh3 * 0.5
    draw_arrow(ax, (col_xs[1] + stage_w - 0.008, ym3), (col_xs[2] + 0.008, ym3), color="#047857", lw=2.0)
    ax.text((col_xs[1] + stage_w + col_xs[2]) * 0.5, ym3 + 0.014, "64 B", color="#047857", fontsize=6.9, fontweight="bold", ha="center", va="bottom", zorder=7)
    draw_arrow(ax, (col_xs[2] + stage_w - 0.008, ym3), (col_xs[3] + 0.008, ym3), color="#047857", lw=2.0)
    ax.text((col_xs[2] + stage_w + col_xs[3]) * 0.5, ym3 + 0.015, "0-copy", color="#047857", fontsize=6.8, fontweight="bold", ha="center", va="bottom", zorder=7)

    draw_footer(
        ax,
        "Zero required runtime deps  |  Safe *_auto CPU dispatch  |  cargo clippy --all-targets --features serde,vulkan -- -D warnings (0 warns)",
    )
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


# =============================================================================
# DIAGRAM 3: EMPIRICAL VERIFICATION DASHBOARD (KEPT CLEAN & INTACT)
# =============================================================================
def generate_diagram_3_verification(out_path: str) -> None:
    fig = plt.figure(figsize=(15.5, 9.2), dpi=200, facecolor=BG)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    draw_header(
        fig,
        ax_bg,
        "3 / 3  ·  v0.2.1",
        "versorc-math v0.2.1 -- Empirical Verification Dashboard (Measured Data)",
        [
            ("Standalone reproducible runs (", TEXT_MUTED, False, False),
            ("release_showcase", "#BE123C", True, True),
            (" + ", TEXT_MUTED, False, False),
            ("test_rotor_audit", "#BE123C", True, True),
            (") & downstream ", TEXT_MUTED, False, False),
            ("mopac-rs v0.3.0", "#B45309", True, True),
            (" validation", TEXT_MUTED, False, False),
        ],
        "#BE123C",
    )

    draw_section_box(ax_bg, 0.025, 0.495, 0.462, 0.378, "A. LLM QUANTIZATION (SYNTHETIC 512x1024 + 9x SPIKES)", "#1D4ED8", "#F8FAFC")
    draw_section_box(ax_bg, 0.513, 0.495, 0.462, 0.378, "B. O(N) SP2 SCALING (SYNTHETIC GAPPED CHAIN) vs O(N^3)", "#BE123C", "#F8FAFC")
    draw_section_box(ax_bg, 0.025, 0.085, 0.462, 0.388, "C. NUMERICAL INVARIANTS & PRECISION GATES (LOG10 ERROR)", "#047857", "#F8FAFC")
    draw_section_box(ax_bg, 0.513, 0.085, 0.462, 0.388, "D. STANDALONE CI & DOWNSTREAM PRODUCTION VALIDATION", "#B45309", "#FFFBEB")

    ax_a = fig.add_axes([0.072, 0.545, 0.345, 0.255], facecolor="#FFFFFF")
    codecs = ["KvQ8\n(8.50 bpw)", "TurboQuant64\n(4.50 bpw)", "Clifford4-DP4A\n(4.25 bpw)", "E8-DP4A\n(2.25 bpw)"]
    ratios = [3.76, 7.11, 7.53, 14.22]
    cosines = [0.999979, 0.994973, 0.995179, 0.934714]
    colors_a = ["#64748B", "#0EA5E9", "#1D4ED8", "#7C3AED"]

    x_pos = np.arange(len(codecs))
    bars = ax_a.bar(x_pos, ratios, width=0.52, color=colors_a, alpha=0.88, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(codecs, fontsize=8.1, color=TEXT_DARK)
    ax_a.set_ylabel("Compression vs FP32 (x)", fontsize=8.6, color="#1D4ED8", fontweight="bold")
    ax_a.set_ylim(0, 17.5)
    ax_a.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.8, zorder=0)
    ax_a.spines["top"].set_visible(False)

    for b, r_val in zip(bars, ratios):
        ax_a.text(b.get_x() + b.get_width() * 0.5, r_val + 0.35, f"{r_val:.2f}x", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=TEXT_DARK)

    ax_a2 = ax_a.twinx()
    ax_a2.plot(x_pos, cosines, color="#BE123C", marker="D", markersize=6.5, linewidth=2.0, label="Cosine similarity", zorder=5)
    ax_a2.set_ylabel("Cosine Similarity", fontsize=8.5, color="#BE123C", fontweight="bold", labelpad=6)
    ax_a2.set_ylim(0.90, 1.018)
    ax_a2.tick_params(axis="y", colors="#BE123C", labelsize=8.0)
    ax_a2.spines["top"].set_visible(False)
    for xv, cv in zip(x_pos, cosines):
        if xv == 3:
            ax_a2.annotate(
                f"{cv:.4f}", (xv, cv), textcoords="offset points", xytext=(0, -14), ha="center",
                fontsize=7.8, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#BE123C", edgecolor="none"), zorder=6,
            )
        else:
            off_y = -13 if xv == 0 else 7
            ax_a2.annotate(f"{cv:.4f}", (xv, cv), textcoords="offset points", xytext=(0, off_y), ha="center", fontsize=7.8, fontweight="bold", color="#BE123C", zorder=6)

    ax_b = fig.add_axes([0.562, 0.545, 0.348, 0.255], facecolor="#FFFFFF")
    orbs = np.array([256, 512, 1024, 2048], dtype=float)
    sp2_ms = np.array([2.69, 4.67, 9.77, 20.28], dtype=float)
    blk_nnz = np.array([44.92, 24.12, 12.48, 6.34], dtype=float)
    on3_ms = 4.67 * (orbs / 512.0) ** 3

    l1 = ax_b.plot(orbs, sp2_ms, marker="o", linewidth=2.4, markersize=6.8, color="#BE123C", label="BCSR SP2 measured (ms)", zorder=4)
    l2 = ax_b.plot(orbs[:3], on3_ms[:3], linestyle="--", linewidth=1.6, color="#64748B", label="O(N^3) ref from 512 orbs", zorder=3)
    offsets_b = [(-2, 8), (12, -13), (14, -14), (-10, 8)]
    for xv, yv, off in zip(orbs, sp2_ms, offsets_b):
        ax_b.annotate(f"{yv:.1f} ms", (xv, yv), textcoords="offset points", xytext=off, ha="center", fontsize=8.0, fontweight="bold", color="#BE123C")
    ax_b.annotate(
        "O(N^3): 64x at 2048\n(~299 ms vs 20.3 ms)", (920, 28.0), textcoords="offset points",
        xytext=(-14, 10), ha="right", fontsize=7.5, color="#475569", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0),
    )
    ax_b.set_xticks(orbs)
    ax_b.set_xticklabels(["256", "512", "1024", "2048"], fontsize=8.3, color=TEXT_DARK)
    ax_b.set_xlabel("Atomic Orbitals (N)", fontsize=8.6, color=TEXT_DARK, labelpad=3)
    ax_b.set_ylabel("Solve Time (ms)", fontsize=8.6, color="#BE123C", fontweight="bold")
    ax_b.tick_params(axis="y", colors="#BE123C", labelsize=8.2)
    ax_b.set_ylim(0, 48)
    ax_b.grid(True, color="#E2E8F0", linestyle=":", linewidth=0.9)
    ax_b.spines["top"].set_visible(False)

    ax_b2 = ax_b.twinx()
    l3 = ax_b2.plot(orbs, blk_nnz, marker="s", linewidth=1.9, markersize=5.2, linestyle="-.", color="#0284C7", label="BlkNNZ density (%)", zorder=3)
    ax_b2.set_ylabel("BlkNNZ (%)", fontsize=8.6, color="#0284C7", fontweight="bold")
    ax_b2.tick_params(axis="y", colors="#0284C7", labelsize=8.2)
    ax_b2.set_ylim(0, 56)
    ax_b2.spines["top"].set_visible(False)
    lns = l1 + l2 + l3
    ax_b.legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    ax_c = fig.add_axes([0.190, 0.135, 0.275, 0.265], facecolor="#FFFFFF")
    checks = [
        "IEEE f64 (1e20+1-1e20)", "YaRN rel. inv (30K)", "SP2 ||P^2 - 2P||_F",
        "SP2 |Tr(P) - 2*N_occ|", "Cl3Rotor L=2 (south pole)", "Cl3Rotor L=1 (south pole)",
        "CgaSphere64 |P . S|", "VrcQuire64 exact sum",
    ]
    errs = [1.0, 8.41e-6, 6.88e-8, 2.73e-11, 7.77e-16, 5.55e-16, 2.22e-16, 1.0e-17]
    bar_cols = ["#DC2626", "#2563EB", "#E11D48", "#BE123C", "#059669", "#047857", "#0284C7", "#15803D"]
    y_idx = np.arange(len(checks))
    ax_c.barh(y_idx, errs, height=0.62, color=bar_cols, alpha=0.88, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(1e-18, 25.0)
    ax_c.set_yticks(y_idx)
    ax_c.set_yticklabels(checks, fontsize=8.0, color=TEXT_DARK)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Measured Residual / Error (lower is better)", fontsize=8.3, color=TEXT_DARK)
    ax_c.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.8, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    labels_c = ["1.0 (FAIL)", "8.4e-6", "6.9e-8", "2.7e-11", "7.8e-16", "5.6e-16", "2.2e-16", "0.0 (exact)"]
    for yi, ev, txt in zip(y_idx, errs, labels_c):
        ax_c.text(ev * 1.65, yi, txt, va="center", ha="left", fontsize=7.6, fontweight="bold", color="#DC2626" if "FAIL" in txt else TEXT_DARK)

    draw_inner_card(
        ax_bg, 0.528, 0.264, 0.432, 0.150,
        "Standalone versorc-math v0.2.1 (Reproducible Here)",
        "Zero external data · Zero GPU required",
        [
            "- 256-bit oracles: Cl3Rotor 1 ULP; Poincare <=5e-6 up to 0.99999.",
            "- CI: 0 warns; 27 unit + 33 int (1,024 proptest) + 26 Py + 8 SPIR-V.",
        ],
        "#B45309",
    )
    draw_inner_card(
        ax_bg, 0.528, 0.102, 0.432, 0.150,
        "Downstream Production Validation (mopac-rs v0.3.0)",
        "Converged Molecular & Polyalanine Oracles",
        [
            "- Oxytocin (136 at): Cl(4,1) COSMO 665.616397 A^2; FD4 ~3e-8..5e-7.",
            "- Ala180 (4,506 orbs): SP2 11.10x vs faer (|dE|/at<=1.4e-9); d-orb 3.77x.",
        ],
        "#D97706",
    )

    draw_footer(ax_bg, "Verify locally:   cargo run --release --example release_showcase   |   cargo test --release --features audit --test test_rotor_audit -- --nocapture")
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    configure_style()
    os.makedirs("examples/plots", exist_ok=True)
    generate_diagram_1_math("examples/plots/07_v0_2_1_math_milestones.png")
    generate_diagram_2_hardware("examples/plots/08_v0_2_1_hardware_orchestration.png")
    generate_diagram_3_verification("examples/plots/09_v0_2_1_empirical_verification.png")


if __name__ == "__main__":
    main()
