#!/usr/bin/env python3
"""Step 8 (host or container, CPU): figures and table snippets for the paper, from aggregate results only.

Reads pilot/results/pilot01/*.json (no per-image data) and writes figures (PNG 300 dpi + PDF) and a Markdown
file of tables in the ODT builder's `::: table` syntax.

    __PIXTRA_USER_PROFILE_20E8F54168B1__\\.venvs\\cxr-paper\\Scripts\\python.exe pilot/steps/s08_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "pilot" / "results" / "pilot01"
FIG = RES / "figures"
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B", "red_strong": "#B64342",
           "neutral": "#CFCECE", "teal": "#42949E", "violet": "#9A4D8E", "orange": "#D55E00"}
BLOCK_COLOR = {"A": PALETTE["blue_main"], "B": PALETTE["violet"], "C": PALETTE["orange"], "D": PALETTE["teal"]}
TEXT_W_IN = 15.8 / 2.54
PRETTY = {"box_n": "box count", "box_union_fraction": "box union area", "box_centroid_x": "centroid x",
          "box_centroid_y": "centroid y", "box_span_width": "span width", "box_span_height": "span height",
          "box_band_top_fraction": "upper-band area", "box_band_middle_fraction": "middle-band area",
          "box_band_bottom_fraction": "lower-band area", "box_band_count": "band count",
          "mask_lung_area_fraction": "lung area (mask)", "mask_opacity_lung_fraction": "lung-normalized extent",
          "mask_opacity_lung_fraction_left": "extent, left lung", "mask_opacity_lung_fraction_right": "extent, right lung",
          "mask_zone_count": "mask zone count", "core_zone_count": "reported zone count",
          "aux_hemidiaphragm_elevation": "hemidiaphragm elev.", "aux_vertebral_degenerative_changes": "vertebral degen.",
          "aux_vascular_hilar_enlargement": "vascular hilar enl.", "aux_aortic_atheromatosis": "aortic atheromatosis",
          "device_central_venous_catheter": "central venous cath.", "support_devices_any": "any support device",
          "mask_box_side_left": "mask side left", "mask_box_side_right": "mask side right",
          "mask_box_bilateral": "mask bilateral", "aux_hyperinflated_lung": "hyperinflated lung",
          "device_electrical": "electrical device", "device_nsg_tube": "nasogastric tube", "device_endotracheal_tube": "endotracheal tube",
          "core_lobe_rul": "right upper lobe", "core_lobe_rml": "right middle lobe", "core_lobe_rll": "right lower lobe",
          "core_lobe_lul": "left upper lobe", "core_lobe_lll": "left lower lobe", "core_zone_upper": "upper zone",
          "core_zone_middle": "middle zone", "core_zone_lower": "lower zone", "core_zone_hilar": "hilar zone",
          "core_left": "core, left", "core_right": "core, right", "core_bilateral": "core, bilateral",
          "opacity_core": "core opacity"}
PRETTY.update({"aux_hemidiaphragm_elevation": "hemidiaphragm elevation", "aux_vertebral_degenerative_changes": "vertebral degeneration",
               "aux_vascular_hilar_enlargement": "hilar vascular enlargement", "device_central_venous_catheter": "central venous catheter"})


def style() -> None:
    for f in Path("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts").glob("LibertinusSans-*.ttf") if Path("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts").exists() else []:
        font_manager.fontManager.addfont(str(f))
    fams = {f.name for f in font_manager.fontManager.ttflist}
    fam = "Libertinus Sans" if "Libertinus Sans" in fams else "DejaVu Sans"
    plt.rcParams.update({"font.family": fam, "font.size": 7.5, "axes.linewidth": 0.7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "xtick.major.width": 0.7,
                         "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "savefig.dpi": 300, "pdf.fonttype": 42, "axes.titlesize": 8, "axes.labelsize": 7.5,
                         "axes.unicode_minus": True, "svg.fonttype": "path", "svg.hashsalt": "tmxr"})


def load(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def block_of(feat: str, fam: dict) -> str:
    return {"finding_assertion": "A", "anatomy_location": "B", "box_geometry": "C", "mask_geometry": "D"}.get(fam.get(feat, ""), "?")


def pretty(n: str) -> str:
    if n in PRETTY:
        return PRETTY[n]
    n = n.replace("aux_", "").replace("mask_zone_frac_", "mask zone ").replace("core_lobe_", "lobe ").replace("core_zone_", "zone ")
    n = n.replace("mask_box_", "mask ").replace("device_", "").replace("central_venous_catheter", "central venous cath.")
    return n.replace("_", " ")


def save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):   # svg: vector figure for the ODT (text as outlines)
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fmt(x, d=3):
    return "NE" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def fmt_ci(ci, d=3):
    if not ci or ci[0] is None or not np.isfinite(ci[0]):
        return "NE"
    return f"{ci[0]:.{d}f}, {ci[1]:.{d}f}"


def fig_reconstruction(tm, fam) -> None:
    rows = [r for r in tm["per_feature"] if r.get("status") == "ESTIMATED"]
    cont = [r for r in rows if not r["is_bool"] and np.isfinite(r.get("rho_ridge_vs_mean", np.nan))
            and not r["feature"].startswith("mask_zone_frac")]
    boo = [r for r in rows if r["is_bool"] and r.get("auroc") is not None and np.isfinite(r["auroc"])]
    cont.sort(key=lambda r: r["rho_ridge_vs_mean"]); boo.sort(key=lambda r: r["auroc"])
    fig = plt.figure(figsize=(TEXT_W_IN, 3.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.56, 0.56], wspace=1.3)
    a1 = fig.add_subplot(gs[0])
    y = np.arange(len(cont))
    for i, r in enumerate(cont):
        c = BLOCK_COLOR.get(block_of(r["feature"], fam), "k")
        lo, hi = r.get("rho_ci") or [np.nan, np.nan]
        a1.plot([lo, hi], [i, i], color=c, lw=1.0)
        a1.plot(r["rho_ridge_vs_mean"], i, "o", ms=3.0, color=c, zorder=3)
        a1.plot(1 - r["rmse_ridge"] / r["rmse_mean"], i, "D", ms=2.6, mfc="white", mec=c, mew=0.8, zorder=3)
        a1.plot(1 - r["mae_mlp"] / r["mae_mean"], i, "|", ms=5.5, color="0.3", mew=0.9, zorder=3)
    a1.axvline(0, color="0.5", lw=0.6, ls=":"); a1.axvline(0.10, color="0.5", lw=0.6, ls="--")
    a1.set_yticks(y); a1.set_yticklabels([pretty(r["feature"]) for r in cont], fontsize=6.6)
    a1.set_ylim(-0.7, len(cont) - 0.3); a1.set_xlim(-0.5, 0.55)
    a1.set_xlabel("relative error reduction vs training mean")
    a1.set_title("(a) continuous and count targets", loc="left", fontsize=7.5)
    half = (len(boo) + 1) // 2
    for k, (sub, title) in enumerate(((boo[half:], "(b) Boolean targets, AUROC"), (boo[:half], ""))):
        ax = fig.add_subplot(gs[1 + k])
        for i, r in enumerate(sub):
            c = BLOCK_COLOR.get(block_of(r["feature"], fam), "k")
            lo, hi = r.get("auroc_ci") or [np.nan, np.nan]
            ax.plot([lo, hi], [i, i], color=c, lw=1.0)
            ax.plot(r["auroc"], i, "o", ms=3.0, color=c, zorder=3)
        ax.axvline(0.5, color="0.5", lw=0.6, ls=":")
        ax.set_yticks(range(len(sub))); ax.set_yticklabels([pretty(r["feature"]) for r in sub], fontsize=6.6)
        ax.set_ylim(-0.7, len(sub) - 0.3); ax.set_xlim(0.15, 1.02)
        ax.set_xlabel("held-out AUROC")
        if title:
            ax.set_title(title, loc="left", fontsize=7.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=3.2, label=f"block {b}") for b, c in BLOCK_COLOR.items()]
    handles += [plt.Line2D([], [], marker="o", ls="", color="0.2", ms=3.2, label="ridge, MAE (95 % CI)"),
                plt.Line2D([], [], marker="D", ls="", mfc="white", mec="0.2", ms=3, label="ridge, RMSE"),
                plt.Line2D([], [], marker="|", ls="", color="0.3", ms=6, label="MLP, MAE")]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.075), fontsize=6.5,
               handletextpad=0.3, columnspacing=1.0)
    save(fig, "fig2_reconstruction")
    # support of every displayed target (linked from the caption)
    lines = ["feature,label,block,n_obs_images,n_patients,n_positive,n_negative,auroc,auroc_ci_lo,auroc_ci_hi,rho_mae,rho_ci_lo,rho_ci_hi"]
    for r in cont + boo:
        b = r["is_bool"]
        npos = int(round(r["prevalence"] * r["n_obs"])) if b and r.get("prevalence") is not None else ""
        nneg = r["n_obs"] - npos if npos != "" else ""
        ac = r.get("auroc_ci") or [None, None]
        rc_ = r.get("rho_ci") or [None, None]
        vals = (r["feature"], '"' + pretty(r["feature"]) + '"', block_of(r["feature"], fam), r["n_obs"], r.get("n_patients"),
                npos, nneg, r.get("auroc", "") if b else "", ac[0] if b else "", ac[1] if b else "",
                "" if b else r["rho_ridge_vs_mean"], "" if b else rc_[0], "" if b else rc_[1])
        lines.append(",".join("" if v is None else str(v) for v in vals))
    (FIG / "fig2_support_counts.csv").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def fig_localisation(lm, opt, ctl) -> None:
    fig = plt.figure(figsize=(TEXT_W_IN, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.75, 1.2, 1.25], wspace=0.55)
    a1 = fig.add_subplot(gs[0])
    gc = ctl["gradcam_controls"]
    lm = dict(lm)
    lm["err_centre"] = {"mean": gc["err_centre"]["patient_weighted"], "ci": gc["err_centre"]["ci"]}
    keys = [("err_centroid_mean", "mean", PALETTE["neutral"]), ("err_centre", "center", "#E6E6E6"),
            ("err_centroid_transition", "transition", PALETTE["blue_main"]),
            ("err_centroid_gradcam", "Grad-CAM", PALETTE["red_strong"])]
    for i, (k, lab, c) in enumerate(keys):
        m, (lo, hi) = lm[k]["mean"], lm[k]["ci"]
        a1.bar(i, m, color=c, width=0.62)
        a1.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="k", capsize=1.8, lw=0.7)
        a1.text(i, hi + 0.008, f"{m:.2f}", ha="center", va="bottom", fontsize=6.3)
    a1.set_xticks(range(len(keys))); a1.set_xticklabels([k[1] for k in keys], fontsize=6.5, rotation=35)
    a1.set_ylabel("centroid error"); a1.set_ylim(0, 0.47)
    a1.set_title(f"(a) centroid, n = {lm['n_images']}", loc="left", fontsize=7.5)
    a2 = fig.add_subplot(gs[1])
    lat = lm["laterality"]
    cats = [k for k in ("core_left", "core_right", "mask_left", "mask_right") if lat.get(k, {}).get("status") != "NE"]
    x = np.arange(len(cats))
    for off, key, lab, c in ((-0.19, "auroc_transition", "transition", PALETTE["blue_main"]),
                             (0.19, "auroc_gradcam", "Grad-CAM", PALETTE["red_strong"])):
        vals = [lat[k][key] for k in cats]; cis = [lat[k][key + "_ci"] for k in cats]
        a2.bar(x + off, vals, width=0.36, color=c, label=lab)
        for xi, v, ci in zip(x + off, vals, cis):
            a2.errorbar(xi, v, yerr=[[v - ci[0]], [ci[1] - v]], color="k", capsize=1.5, lw=0.6)
    a2.axhline(0.5, color="0.5", lw=0.6, ls=":")
    labs = {"core_left": "left, labels", "core_right": "right, labels", "mask_left": "left, mask", "mask_right": "right, mask"}
    a2.set_xticks(x)
    a2.set_xticklabels([labs[k].replace(", ", ",\n") + f"\n{lat[k]['n_pos']}/{lat[k]['n']}" for k in cats], fontsize=6.3)
    a2.set_ylim(0.3, 0.95); a2.set_ylabel("AUROC")
    a2.set_title("(b) laterality", loc="left", fontsize=7.5)
    a2.legend(loc="upper right", fontsize=6.2, ncol=1, handlelength=1.0)
    a3 = fig.add_subplot(gs[2])
    med = {(r["target"], r["metric"]): r for r in opt["median_over_folds"]}
    items = [("classifier_core_head", "AUROC", "classifier, core"), ("opacity_core", "AUROC", "opacity core"),
             ("pleural_effusion", "AUROC", "pleural effusion"), ("core_left", "AUROC", "core left"),
             ("box_union_fraction", "rho_MAE", "union area ρ"), ("box_n", "rho_MAE", "box count ρ"),
             ("box_centroid_x", "rho_MAE", "centroid x ρ")]
    for i, (t, m, lab) in enumerate(items):
        r = med[(t, m)]
        a3.plot([r["heldout"], r["fit_rows"]], [i, i], color="0.6", lw=0.9)
        a3.plot(r["fit_rows"], i, "o", mfc="white", mec=PALETTE["violet"], ms=3.4, mew=0.9)
        a3.plot(r["heldout"], i, "o", color=PALETTE["blue_main"], ms=3.4)
    a3.set_yticks(range(len(items))); a3.set_yticklabels([it[2] for it in items], fontsize=6.3)
    a3.invert_yaxis(); a3.set_xlim(-0.15, 1.05)
    a3.set_xlabel("AUROC or ρ (fold medians; compare within a row)")
    a3.set_title("(c) encoder-training optimism", loc="left", fontsize=7.5)
    a3.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec=PALETTE["violet"], ms=3.4, label="fit rows (inner OOF)"),
                       plt.Line2D([], [], marker="o", ls="", color=PALETTE["blue_main"], ms=3.4, label="held-out patients")],
              loc="upper left", fontsize=6.0, handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig3_localisation_optimism")


CASE_TITLE = {"A": "Normal study", "B": "Opacity on one side, missed by the classifier",
              "C": "Opacity on both sides", "D": "Support device, no opacity reported",
              "E": "Opacity reported but not boxed", "F": "Positive classifier call without reported opacity"}
C_REF, C_TR, C_MEAN = "#1B9CC6", "#D55E00", "#6E6E6E"
VERDICT = {"faithful_correct": ("accepted: faithful and correct", "#2E8B57"),
           "faithful_wrong": ("accepted: faithful to a miss", "#C98B00"),
           "contradicted": ("accepted: contradicts classifier", "#B64342"),
           "abstain": ("abstained", "#7A7A7A")}


def rule_text(t: str) -> str:
    """'box_span_height (-inf, 0.0436]' -> 'span height <= 0.044'."""
    import re
    m = re.match(r"^(\S+) (.*)$", t)
    if not m:
        return t
    feat, cond = m.group(1), m.group(2)
    name = pretty(feat)
    m2 = re.match(r"^\(-inf, ([-0-9.e]+)\]$", cond)
    if m2:
        return f"{name} ≤ {float(m2.group(1)):.2g}"
    m2 = re.match(r"^\(([-0-9.e]+), inf\]$", cond)
    if m2:
        return f"{name} > {float(m2.group(1)):.3g}"
    return f"{name} {cond}"


def verdict_of(c: dict) -> str:
    rt = c["routes"]["original:primary_shared_geometry"]
    if rt["route"] != "EXACT_ACCEPT":
        return "abstain"
    if rt["consequent"] != c["d_model"]:
        return "contradicted"
    return "faithful_correct" if rt["consequent"] == c["y_core"] else "faithful_wrong"


def reference_text(c: dict) -> str:
    oc = c["opacity_core"]
    if c["y_core"] == 1:
        lab = " and ".join(c["core_labels"]) or "core opacity"
        side = c["side"]
        sides = [s for s in ("left", "right") if (side[s].get("value") or 0) == 1]
        where = "both sides" if len(sides) == 2 else (f"{sides[0]} side" if sides else "side not stated")
        box = f"{len(c['boxes'])} box{'es' if len(c['boxes']) != 1 else ''}" if c["boxes"] else "no box drawn"
        return f"{lab}, {where}, {box}"
    if oc["state"] == "OBSERVED":
        return "normal study, no opacity"
    if (c["support_devices_any"].get("value") or 0) == 1:
        return "device reported, opacity not mentioned"
    return "abnormal report, opacity not mentioned"


def outline(ax, grid, asp, **kw):
    g = np.asarray(grid, dtype=float)
    ys = (np.arange(g.shape[0]) + 0.5) / g.shape[0] * asp
    xs = (np.arange(g.shape[1]) + 0.5) / g.shape[1]
    ax.contour(xs, ys, g, levels=[0.5], **kw)


def fig_cases(vc) -> None:
    cases = [c for c in vc["cases"] if c.get("status") != "EMPTY_STRATUM"]
    order = ["A", "B", "C", "D", "E", "F"]
    cases.sort(key=lambda c: order.index(c["role"]))
    H = 4.4
    fig = plt.figure(figsize=(TEXT_W_IN, H))
    gs = fig.add_gridspec(3, 4, width_ratios=[1.0, 1.72, 1.0, 1.72], wspace=0.08, hspace=0.16,
                          left=0.0, right=1.0, top=0.995, bottom=0.075)
    for k, c in enumerate(cases):
        r, q = divmod(k, 2)
        ax, at = fig.add_subplot(gs[r, 2 * q]), fig.add_subplot(gs[r, 2 * q + 1])
        asp = c["frame_aspect_h_over_w"]
        ax.add_patch(plt.Rectangle((0, 0), 1, asp, facecolor="#1E1E24", edgecolor="0.4", lw=0.6, zorder=0))
        g = np.asarray(c["gradcam"]["grid"])
        ax.imshow(g, extent=(0, 1, asp, 0), cmap="inferno", vmin=0, vmax=1, interpolation="bilinear", alpha=0.85, zorder=1)
        if c.get("outlines"):
            for part in ("left", "right"):
                outline(ax, c["outlines"][part], asp, colors="#E8E8E8", linewidths=0.8, zorder=2)
            outline(ax, c["outlines"]["heart"], asp, colors="#E8E8E8", linewidths=0.6, linestyles="dotted", zorder=2)
        else:
            ax.text(0.5, asp - 0.06, "lung outline unavailable", ha="center", va="bottom", fontsize=5.6, color="#DDDDDD", zorder=5)
        for x0, y0, x1, y1 in c["boxes"] or []:
            ax.add_patch(plt.Rectangle((x0, y0 * asp), x1 - x0, (y1 - y0) * asp, fill=False, edgecolor="#39D0FF", lw=1.3, zorder=3))
        if c["ref_centroid"]:
            ax.plot(c["ref_centroid"][0], c["ref_centroid"][1] * asp, "o", color="#39D0FF", ms=4.2, mec="white", mew=0.6, zorder=4)
        mx, my = c["mean_centroid"]
        ax.plot(mx, my * asp, "s", color="#BDBDBD", ms=3.4, mec="k", mew=0.4, zorder=4)
        tx, ty = c["transition"]["centroid"]
        ax.plot(tx, ty * asp, "X", color="#FF8C3A", ms=5.2, mec="k", mew=0.5, zorder=5)
        gx, gy = c["gradcam"]["argmax"]
        ax.plot(gx, gy * asp, "+", color="white", ms=6.5, mew=1.4, zorder=5)
        ax.set_xlim(0, 1); ax.set_ylim(asp, 0); ax.set_aspect("equal"); ax.axis("off")
        ax.text(0.03, 0.03, c["role"], color="white", fontsize=9, fontweight="bold", va="top", ha="left", zorder=6)
        # --- card text
        at.axis("off"); at.set_xlim(0, 1); at.set_ylim(0, 1)
        at.text(0.02, 0.98, CASE_TITLE[c["role"]], fontsize=7.4, fontweight="bold", va="top")
        rt = c["routes"]["original:primary_shared_geometry"]
        dec = "positive" if c["d_model"] == 1 else "negative"
        cmp = "≥" if c["d_model"] == 1 else "<"
        ref_ext, rec_ext = c["ref_union"], max(c["transition"]["union"], 0.0)
        ext = (f"extent {100 * rec_ext:.1f}% (reference {100 * ref_ext:.1f}%)" if ref_ext is not None
               else f"extent {100 * rec_ext:.1f}% (no reference box)")
        lines = [("Reference", reference_text(c)),
                 ("Classifier", f"{dec}, p = {c['p_core']:.2f} {cmp} {c['t_model']:.2f}"),
                 ("Transition", ext)]
        if rt["route"] == "EXACT_ACCEPT":
            r0 = max(rt.get("rules", []), key=lambda z: z["gate_wilson_lower"] or 0)
            lines += [("Rule", f"{rule_text(r0['antecedents'][0])} ⇒ negative"),
                      ("Gate", f"{r0['gate_faithful']} of {r0['gate_matched_patients']} anchors faithful")]
        else:
            lines += [("Rule", "no rule matched")]
        import textwrap
        y = 0.815
        for head, txt in lines:
            wrapped = textwrap.wrap(txt, width=34) or [""]
            at.text(0.02, y, head, fontsize=6.3, fontweight="bold", color="0.25", va="top")
            at.text(0.268, y, "\n".join(wrapped), fontsize=6.3, va="top", linespacing=1.1)
            y -= 0.079 * len(wrapped) + 0.03
        vlab, vcol = VERDICT[verdict_of(c)]
        at.text(0.02, 0.07, vlab, fontsize=6.5, color="white", fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.28", fc=vcol, ec="none"))
        at.text(0.99, 0.07, f"{c['eligible_patients']} eligible", fontsize=5.9, color="0.4", va="center", ha="right")
    handles = [plt.Line2D([], [], color="#39D0FF", lw=1.3, label="released box"),
               plt.Line2D([], [], marker="o", ls="", color="#39D0FF", mec="k", mew=0.4, ms=4.2, label="reference centroid"),
               plt.Line2D([], [], marker="X", ls="", color="#FF8C3A", mec="k", mew=0.5, ms=5.2, label="transition centroid"),
               plt.Line2D([], [], marker="s", ls="", color="#BDBDBD", mec="k", mew=0.4, ms=3.4, label="population mean"),
               plt.Line2D([], [], marker="P", ls="", color="k", ms=5, label="Grad-CAM maximum"),
               plt.Line2D([], [], color="#9A9A9A", lw=0.8, label="lung and heart outline")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=6.3, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=0.9)
    save(fig, "fig4_case_traces")


def tables(tm, lm, sm, fam, rc, ctl, smr) -> str:
    out = []
    prim = ["box_union_fraction", "box_centroid_x", "box_centroid_y", "box_band_top_fraction",
            "box_band_middle_fraction", "box_band_bottom_fraction"]
    per = {r["feature"]: r for r in tm["per_feature"]}
    gb = ctl["geometry_baselines"]["per_target"]
    rows = []
    for t in prim:
        r, g = per[t], gb[t]
        h = 100.0
        rows.append(f"| {pretty(t)} | {r['n_obs']} | {h * r['mae_mean']:.2f} | {h * g['median']['mae']:.2f} | "
                    f"{h * g['ols_pca']['mae']:.2f} | {h * r['mae_mlp']:.2f} | {h * r['mae_ridge']:.2f} | "
                    f"{r['rho_ridge_vs_mean']:+.3f} [{fmt_ci(r['rho_ci'], 3)}] |")
    pr = tm["primary"]
    el = rc["eligible_only_primary"]
    out.append("::: table {#tab:primary caption=\"Held-out reconstruction of the six primary geometry targets: images with a reference (n; the areas, 3,115 patients, include inventory zeros; the centroids cover 216 boxed positives of 210 patients), patient-weighted MAE × 100 in fractions of the image frame for the mean, median (Med.), least squares in the ridge's PCA space (OLS), MLP and ridge, and ρ of ridge over the mean with its 95 % patient-bootstrap interval. The raw-space pseudoinverse is reported in the text.\" widths=\"3.2,1.2,1.3,1.3,1.5,1.3,1.3,3.9\"}\n"
               "| Target | n | Mean | Med. | OLS | MLP | Ridge | ρ [95 % CI] |\n|:---|---:|---:|---:|---:|---:|---:|---:|\n"
               + "\n".join(rows) +
               f"\n| ρ, all six (pre-run) | | | | | | | {pr['rho']:+.3f} [{fmt_ci(pr['rho_ci'], 3)}] |"
               f"\n| ρ, eligible (post hoc) | | | | | | | {el['rho']:+.3f} [{fmt_ci(el['ci'], 3)}] |\n:::\n")
    books = [("primary_shared_geometry", "primary, WEDD (Gaussian)"), ("primary_wedd_uniform_mm_v1", "primary, WEDD (uniform)"),
             ("primary_entropy_only_v1", "primary, entropy-only"), ("primary_three_quantile_v1", "primary, 3-quantile"),
             ("internal_rich", "internal rich"), ("label_companion_shared_geometry", "label companion, geometry"),
             ("label_companion_internal_rich", "label companion, rich"), ("measured_oracle_model", "measured-B oracle")]
    rows = []
    for b, lab in books:
        m = sm["pooled"][b]
        if b in ("primary_wedd_uniform_mm_v1", "primary_entropy_only_v1", "primary_three_quantile_v1"):
            prof = b.replace("primary_", "")
            n_el = sum((d.get(prof, {}).get("summary") or {}).get("n_eligible") or 0 for d in sm["discretizers_per_fold"])
        else:
            n_el = sum((pf.get(b) or {}).get("n_eligible") or 0 for pf in sm["per_fold_counts"])
        tax = (m.get("audit_tax") or {}).get("audit_tax")
        pc = rc["per_class_coverage"][b]
        rows.append(f"| {lab} | {n_el} | {m['coverage']:.3f} | {pc['coverage_model_negative']:.3f} | "
                    f"{pc['coverage_model_positive']:.3f} | {m['fid_cov']:.3f} | {m['coverage'] * m['fid_cov']:.3f} | "
                    f"{m['acc_cov']:.3f} | {tax:+.3f} |")
    ra = ctl["rule_accounting"]
    rows.append("| gate replay: primary | 0 | 0.000 | 0.000 | 0.000 | NE | 0.000 | NE | NE |")
    ir, mi = ra["gate_replay:internal_rich"], smr["pooled"]["internal_rich"]
    n_el = sum((pf.get("internal_rich") or {}).get("n_eligible") or 0 for pf in smr["per_fold_counts"])
    rows.append(f"| gate replay: internal rich | {n_el} | {mi['coverage']:.3f} | {ir['accepted_model_negative'] / ir['model_negative']:.3f} | "
                f"{ir['accepted_model_positive'] / ir['model_positive']:.3f} | {mi['fid_cov']:.3f} | {mi['coverage'] * mi['fid_cov']:.3f} | "
                f"{mi['acc_cov']:.3f} | {mi['audit_tax']['audit_tax']:+.3f} |")
    out.append("::: table {#tab:rules caption=\"Pooled held-out audit of the rulebooks over five folds (3,185 images; 2,947 negative and 238 positive model decisions): eligible rules summed over the five fold-specific books, accepted coverage overall (Cov) and among negative (Cov−) and positive (Cov+) model decisions, covered fidelity to the model decision (Fid), faithful coverage of all images (F-cov), covered accuracy against the core label (Acc) and audit tax. Every accepted consequent was negative, so no positive decision was faithfully covered; a constant-negative rule reaches a fidelity of 0.925 on all images and equals each book on its accepted subset. The last two rows use the replayed reconstruction gate.\" widths=\"4.3,1.2,1.3,1.3,1.3,1.3,1.4,1.3,1.4\"}\n"
               "| Rulebook | Rules | Cov | Cov− | Cov+ | Fid | F-cov | Acc | Tax |\n|:---|---:|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n:::\n")
    return "\n".join(out)


def main() -> None:
    style()
    reg = __import__("yaml").safe_load((REPO / "pilot" / "configs" / "registry_pilot01.yaml").read_text(encoding="utf-8"))
    fam = {f["name"]: f["family"] for f in reg["features"]}
    tm, lm, sm, opt = load("transition_metrics.json"), load("localization_metrics.json"), load("semtra_metrics.json"), load("optimism.json")
    fig_reconstruction(tm, fam)
    ctl = load("review_controls.json")
    fig_localisation(lm, opt, ctl)
    fig_cases(load("visual_cases.json"))
    rc = load("review_checks.json")
    txt = tables(tm, lm, sm, fam, rc, ctl, load("gate_replay/semtra_metrics.json"))
    for a, b in ((" -0.", " −0."), ("[-0.", "[−0."), (", -0.", ", −0."), ("| -0.", "| −0.")):
        txt = txt.replace(a, b)
    (RES / "paper_tables.md").write_text(txt, encoding="utf-8")
    print("font:", plt.rcParams["font.family"], "; figures in", FIG)


if __name__ == "__main__":
    sys.exit(main())
