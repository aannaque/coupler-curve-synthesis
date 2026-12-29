"""
Generates the three explanatory figures of the paper that are not produced
by the other scripts:

  fig_linkage_schematic.png  - geometry and notation used throughout (Sec. 2.1)
  fig_pipeline.png           - fit -> seed -> polish -> classify workflow (Sec. 4)
  fig_rerank.png             - fit quality vs. practicality of the six candidates
                               of the noise-free demonstration (Sec. 5.1)

The first two are pure drawings. The third re-runs the noise-free
demonstration of precision_point_synthesis.py (same ground truth, same
25 sampled points) and plots the result, so it takes about as long as that
demonstration (one to two minutes).
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Arc

plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm"})


# ---------------------------------------------------------------------------
# 1. Linkage schematic
# ---------------------------------------------------------------------------
def linkage_schematic(fname="fig_linkage_schematic.png"):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))

    th = np.deg2rad(8.0)
    Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    m, h, l3 = 1.6, 1.5, 4.1
    P = np.array([2.7, 4.7])
    A = P + Q @ np.array([-m, -h])
    D = P + Q @ np.array([l3 - m, -h])
    F = P + Q @ np.array([0.0, -h])          # foot of the perpendicular from P on AD
    B = np.array([0.3, 0.0])
    C = np.array([5.9, 0.0])

    # coupler triangle
    ax.add_patch(Polygon([A, D, P], closed=True, facecolor="#bfe9f2", edgecolor="k", lw=1.6, zorder=2))
    # links
    ax.plot(*zip(B, A), "k-", lw=2.4, zorder=3)
    ax.plot(*zip(C, D), "k-", lw=2.4, zorder=3)
    ax.plot(*zip(B, C), color="crimson", ls="--", lw=1.6, zorder=1)

    # ground hatching under B and C
    for X in (B, C):
        ax.plot([X[0] - 0.35, X[0] + 0.35], [X[1] - 0.18, X[1] - 0.18], "k-", lw=1.4)
        for dx in np.linspace(-0.3, 0.3, 5):
            ax.plot([X[0] + dx, X[0] + dx - 0.14], [X[1] - 0.18, X[1] - 0.36], "k-", lw=1)

    for X, lab, off in ((A, "$A$", (-0.35, 0.05)), (D, "$D$", (0.12, 0.05)),
                        (B, "$B(b_1,b_2)$", (-1.45, 0.25)), (C, "$C(c_1,c_2)$", (0.15, 0.25))):
        ax.plot(*X, "o", mfc="white", mec="k", ms=8, zorder=5)
        ax.text(X[0] + off[0], X[1] + off[1], lab, fontsize=11, zorder=6)
    ax.plot(*P, "o", mfc="#e63946", mec="k", ms=9, zorder=5)
    ax.text(P[0] - 1.55, P[1] + 0.05, "$P(x,y)$", fontsize=11)

    # h (perpendicular) and m (along AD from A to the foot F, drawn offset below AD)
    ax.plot(*zip(P, F), "k:", lw=1.3, zorder=4)
    u = (D - A) / np.linalg.norm(D - A)           # unit vector along AD
    nrm = np.array([u[1], -u[0]])                 # unit normal pointing below AD
    off = 0.38 * nrm
    for X in (A, F):                              # extension lines
        ax.plot(*zip(X, X + off * 1.15), color="0.45", lw=0.8, zorder=1)
    ax.annotate("", xy=F + off, xytext=A + off,
                arrowprops=dict(arrowstyle="<->", color="0.2", lw=1.1, shrinkA=0, shrinkB=0), zorder=4)
    mid_AF = (A + F) / 2 + off
    ax.text(mid_AF[0] - 0.08, mid_AF[1] - 0.38, "$m$", fontsize=11)
    mid_PF = (P + F) / 2
    ax.text(mid_PF[0] + 0.12, mid_PF[1] - 0.05, "$h$", fontsize=11)
    ax.text((A[0] + D[0]) / 2 + 0.35, (A[1] + D[1]) / 2 - 0.45, "$l_3$", fontsize=11)
    ax.text(B[0] + 0.02, (B[1] + A[1]) / 2, "$l_2$", fontsize=11, ha="right")
    ax.text(C[0] + 0.25, (C[1] + D[1]) / 2, "$l_4$", fontsize=11)
    ax.text((B[0] + C[0]) / 2, -0.55, "$l_1=|BC|$ (frame)", color="crimson", fontsize=10, ha="center")

    # moving frame P-xy
    ex = Q @ np.array([1.5, 0.0]); ey = Q @ np.array([0.0, 1.0])
    for v, lab in ((ex, "$x$"), (ey, "$y$")):
        ax.add_patch(FancyArrowPatch(P, P + v, arrowstyle="-|>", mutation_scale=11, color="#1d3557", lw=1.4, zorder=4))
        ax.text(P[0] + v[0] * 1.12 + 0.05, P[1] + v[1] * 1.12 + 0.05, lab, color="#1d3557", fontsize=11)
    ax.text(P[0] + 0.25, P[1] + 1.25, "{P-xy}", color="#1d3557", fontsize=9)
    ax.add_patch(Arc(P, 1.5, 1.5, theta1=0, theta2=8, color="#1d3557", lw=1))
    ax.plot([P[0], P[0] + 1.0], [P[1], P[1]], color="#1d3557", lw=0.8, ls=":")
    ax.text(P[0] + 1.08, P[1] - 0.22, r"$\theta$", color="#1d3557", fontsize=10)

    # fixed frame O-XY
    O = np.array([-1.7, -1.3])
    for v, lab in ((np.array([1.1, 0]), "$X$"), (np.array([0, 1.1]), "$Y$")):
        ax.add_patch(FancyArrowPatch(O, O + v, arrowstyle="-|>", mutation_scale=11, color="0.3", lw=1.3))
        ax.text(O[0] + v[0] * 1.1 + 0.05, O[1] + v[1] * 1.1 + 0.05, lab, color="0.3", fontsize=11)
    ax.text(O[0] - 0.5, O[1] - 0.2, "{O-XY}", color="0.3", fontsize=9)

    ax.text(-1.75, 6.0,
            r"$A=(-m,-h)$,  $D=(l_3-m,-h)$ in $\{P\text{-}xy\}$" "\n"
            r"(the $x$-axis is parallel to $AD$)", fontsize=9, va="top")

    ax.set_xlim(-2.4, 7.4); ax.set_ylim(-1.9, 6.4)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.savefig(fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)
    print("saved", fname)


# ---------------------------------------------------------------------------
# 2. Pipeline flow chart
# ---------------------------------------------------------------------------
def pipeline_chart(fname="fig_pipeline.png"):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 48); ax.axis("off")

    boxes = [
        (0.5, "Task points\n$(x_i,y_i)$,\n$i=1,\\ldots,N$\n$N\\geq 15$", "#f1f1f1"),
        (20.9, "Linear\nleast-squares fit\nof $k_1,\\ldots,k_{15}$\n(Eq. 1 is linear\nin the $k_i$)", "#dbe9f6"),
        (41.3, "Exact solver of\nWu et al.:\nup to six\nseed linkages", "#dbe9f6"),
        (61.7, "Geometric polish\nof every seed\n(point-to-curve\nleast squares)", "#dbe9f6"),
        (82.1, "Rank by RMS;\nGrashof and\ntransmission-angle\nclassifier", "#e4f3e1"),
    ]
    w, y0, hgt = 16.2, 24, 20
    for x0, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x0, y0), w, hgt, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=col, ec="k", lw=1.2))
        ax.text(x0 + w / 2, y0 + hgt / 2, txt, ha="center", va="center", fontsize=7.6)
    for i in range(len(boxes) - 1):
        x_from = boxes[i][0] + w + 0.4
        x_to = boxes[i + 1][0] - 0.4
        ax.add_patch(FancyArrowPatch((x_from, y0 + hgt / 2), (x_to, y0 + hgt / 2),
                                     arrowstyle="-|>", mutation_scale=13, lw=1.4, color="k"))

    # validity certificate branching off the fit
    cx0, cw = 14.5, 44
    ax.add_patch(FancyBboxPatch((cx0, 2), cw, 11, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#fdf1d6", ec="k", lw=1.2))
    ax.text(cx0 + cw / 2, 7.5,
            "Validity certificate (diagnostic): six residuals\n"
            "$k_{11},\\,k_{13},\\,k_{14},\\,k_{15},\\,k_6{-}k_9,\\,k_{10}{+}k_{12}$",
            ha="center", va="center", fontsize=7.8)
    ax.add_patch(FancyArrowPatch((29, y0 - 0.4), (29, 13.8), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.2, color="0.35", ls="--"))

    ax.add_patch(FancyArrowPatch((90.2, y0 - 0.4), (90.2, 12.5), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.2, color="0.35"))
    ax.text(90.2, 7.5, "short list of\nranked candidates", ha="center", va="center", fontsize=7.8,
            style="italic")
    fig.tight_layout(); fig.savefig(fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)
    print("saved", fname)


# ---------------------------------------------------------------------------
# 3. Re-ranking visualisation (re-runs the noise-free demonstration)
# ---------------------------------------------------------------------------
def rerank_figure(fname="fig_rerank.png"):
    from coupler_curve_synthesis import trace_linkage
    from precision_point_synthesis import synthesize_from_points

    truth = dict(m=0.12, h=0.22, b1=0.05, b2=-0.03, c1=0.31, c2=0.02, l2=0.28, l3=0.33, l4=0.19)
    branch0 = trace_linkage(truth, n=4000)[0]
    rng = np.random.default_rng(7)
    pts = branch0[rng.choice(len(branch0), size=25, replace=False)]
    results = synthesize_from_points(pts, verbose=False)   # sorted by RMS

    best = results[0]["rms"]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for rank, r in enumerate(results, 1):
        q = r["quality"]
        crank = q["l2_is_crank"]
        ax.scatter(r["rms"] / best, q["worst_transmission_deviation_deg"],
                   s=90, marker="o" if crank else "s",
                   c="#2a9d8f" if crank else "#e76f51", edgecolor="k", zorder=3)
        dx, dy = {1: (-13, -15), 2: (7, 6), 3: (-14, 8), 4: (7, 8)}.get(rank, (8, 5))
        ax.annotate(str(rank), (r["rms"] / best, q["worst_transmission_deviation_deg"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=9)
    ax.set_ylim(78.5, 91.5)
    ax.axvline(1.2, color="0.4", ls="--", lw=1)
    ax.text(1.23, 85.0, "tie window:\nRMS $\\leq 1.2\\times$ best\n(left of the dashed line)", fontsize=8, color="0.3", va="center")
    ax.scatter([], [], marker="o", c="#2a9d8f", edgecolor="k", s=70, label="input link $AB$ is a true crank")
    ax.scatter([], [], marker="s", c="#e76f51", edgecolor="k", s=70, label="not a crank (rocks only)")
    ax.set_xlabel("geometric RMS fit error / best RMS  (rank by fit shown on each marker)")
    ax.set_ylabel("worst $|90^\\circ-\\mu|$ over the cycle (deg)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)
    print("saved", fname)
    for i, r in enumerate(results, 1):
        print(i, f"rms={r['rms']:.5f}", r["quality"])


if __name__ == "__main__":
    linkage_schematic()
    pipeline_chart()
    rerank_figure()
