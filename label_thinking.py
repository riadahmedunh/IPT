#!/usr/bin/env python3
"""
label_thinking.py
=================
Two-pass workflow: human-label robot states, then check if the policy's
SAE neurons fire consistently for the same state across different demos.

═══════════════════════════════════════════════════════════════════
PASS 1 — Label mode  (run once per episode, label as many frames as you like)
═══════════════════════════════════════════════════════════════════

  python label_thinking.py --mode label \\
      --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \\
      --zarr /media/.../pouring_cereal_dual_view.zarr \\
      --episode 0 --n-frames 20 \\
      --label-file my_labels.json

Interactive window
──────────────────
  • AgentView 3D (left) + Eye-in-Hand 3D (right)
  • Middle row  – active neurons as chips:  ID | activation value
  • Bottom      – text box: type a state label, press Enter to SAVE
  • ← → arrow keys / slider to navigate frames
  • Already-saved labels are shown in the title bar and pre-filled

Saved data format (JSON):
  [
    { "episode": 0, "step": 45, "label": "hand above bowl",
      "neurons": {"1234": 0.92, "5678": 0.45, ...} },
    ...
  ]

═══════════════════════════════════════════════════════════════════
PASS 2 — Compare mode  (run after labelling multiple episodes)
═══════════════════════════════════════════════════════════════════

  python label_thinking.py --mode compare --label-file my_labels.json

For every unique state label you typed:
  • Which neuron IDs fired
  • In how many episodes they fired  (consistency %)
  • Heatmap: neuron × episode, colour = mean activation
  • Bar chart: top-N most consistent neurons

Only runs matplotlib — no policy or zarr needed in compare mode.
"""

from __future__ import annotations

import sys, os, argparse, pathlib, json
import numpy as np
import torch
import zarr

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Slider, Button

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

# ─────────────────────────────────────────────────────────────────────────────
# Env-aware zarr helpers (set _ENV_CFG from main() via --env-type)
# ─────────────────────────────────────────────────────────────────────────────

_ENV_CFG: dict = {
    "zarr_keys": {
        "point_cloud":             "agentview_point_cloud",
        "eye_in_hand_point_cloud": "eye_in_hand_point_cloud",
        "state":  "state",
        "action": "action",
    },
    "gripper_cmd_action_index": 6,
}


def _zarr_ag(z, t, To):
    key = _ENV_CFG["zarr_keys"]["point_cloud"]
    return np.array(z["data"][key][t: t + To])


def _zarr_eih(z, t, To):
    key = _ENV_CFG["zarr_keys"].get("eye_in_hand_point_cloud")
    if key is None or key not in z["data"]:
        key = _ENV_CFG["zarr_keys"]["point_cloud"]
    return np.array(z["data"][key][t: t + To])


def _zarr_state(z, t, To):
    key = _ENV_CFG["zarr_keys"]["state"]
    return np.array(z["data"][key][t: t + To])


def _stack_ag(z, ep_s, steps, To) -> np.ndarray:
    key = _ENV_CFG["zarr_keys"]["point_cloud"]
    return np.stack([z["data"][key][ep_s + s: ep_s + s + To]
                     for s in steps], axis=0).astype(np.float32)


def _stack_eih(z, ep_s, steps, To) -> np.ndarray:
    key = _ENV_CFG["zarr_keys"].get("eye_in_hand_point_cloud")
    if key is None or key not in z["data"]:
        key = _ENV_CFG["zarr_keys"]["point_cloud"]
    return np.stack([z["data"][key][ep_s + s: ep_s + s + To]
                     for s in steps], axis=0).astype(np.float32)


def _stack_state(z, ep_s, steps, To) -> np.ndarray:
    key = _ENV_CFG["zarr_keys"]["state"]
    return np.stack([z["data"][key][ep_s + s: ep_s + s + To]
                     for s in steps], axis=0).astype(np.float32)


def _obs_dict(pc_ag, pc_eih, state, device) -> dict:
    """Build single-sample obs dict for policy.predict_action()."""
    d = {
        "point_cloud": torch.from_numpy(pc_ag.astype(np.float32)
                          ).unsqueeze(0).to(device),
        "agent_pos":   torch.from_numpy(state.astype(np.float32)
                          ).unsqueeze(0).to(device),
    }
    eih_k = _ENV_CFG["zarr_keys"].get("eye_in_hand_point_cloud")
    if eih_k is not None:
        d["eye_in_hand_point_cloud"] = torch.from_numpy(
            pc_eih.astype(np.float32)).unsqueeze(0).to(device)
    return d


def _obs_batch_dict(pc_ag_buf, pc_eih_buf, state_buf, device) -> dict:
    """Build batched obs dict for _fast_sae_latents_batch()."""
    d = {
        "point_cloud": torch.from_numpy(pc_ag_buf).to(device),
        "agent_pos":   torch.from_numpy(state_buf).to(device),
    }
    eih_k = _ENV_CFG["zarr_keys"].get("eye_in_hand_point_cloud")
    if eih_k is not None:
        d["eye_in_hand_point_cloud"] = torch.from_numpy(pc_eih_buf).to(device)
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Re-use rendering helpers from visualize_thinking.py
# ─────────────────────────────────────────────────────────────────────────────

from visualize_thinking import (
    load_policy,
    render_pointcloud_3d,
    enable_zoom_on_3d_axes,
    load_labels as load_auto_labels,
)

# ─────────────────────────────────────────────────────────────────────────────
# Label store  (load / save JSON)
# ─────────────────────────────────────────────────────────────────────────────

LabelEntry = dict   # {episode, step, label, neurons:{str->float}}


def load_label_file(path: pathlib.Path) -> list[LabelEntry]:
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def save_label_file(path: pathlib.Path, entries: list[LabelEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"💾  Saved {len(entries)} labels → {path}")


def find_entry(entries: list[LabelEntry], ep: int, step: int) -> LabelEntry | None:
    for e in entries:
        if e["episode"] == ep and e["step"] == step:
            return e
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Frame data computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_frame(policy, z, device, ep_s: int, step: int) -> dict:
    """Run policy for one step and return raw frame data + full neuron activations."""
    To = 2
    t  = ep_s + step

    pc_ag  = _zarr_ag(z, t, To)
    pc_eih = _zarr_eih(z, t, To)
    state  = _zarr_state(z, t, To)

    obs = _obs_dict(pc_ag, pc_eih, state, device)

    with torch.no_grad():
        result = policy.predict_action(obs)

    pred_act  = result["action"].squeeze(0).cpu().numpy()
    sae_lats  = result.get("sae_latents")

    # Full neuron activation vector (mean over action steps)
    neuron_acts: dict[str, float] = {}
    firing_info: list[tuple[int, float]] = []   # (neuron_id, activation)

    if sae_lats is not None:
        lat = sae_lats.cpu().numpy().mean(axis=0)   # (d_hidden,)
        ids = lat.nonzero()[0]
        if len(ids) > 0:
            # Sort by activation strength
            sorted_ids = ids[np.argsort(lat[ids])[::-1]]
            for nid in sorted_ids:
                val = float(lat[nid])
                neuron_acts[str(int(nid))] = val
                firing_info.append((int(nid), val))

    grip_idx = _ENV_CFG.get("gripper_cmd_action_index", 6)
    gripper  = float(pred_act[0, grip_idx]) if pred_act.shape[1] > grip_idx else 0.0

    return dict(
        pc_xyz      = pc_ag[0, :, :3],
        pc_rgb      = pc_ag[0, :, 3:].astype(np.float32),
        eih_xyz     = pc_eih[0, :, :3],
        eih_rgb     = pc_eih[0, :, 3:].astype(np.float32),
        eef_xyz     = state[0, :3],
        future_xyz  = pred_act[:, :3],
        gripper     = gripper,
        neuron_acts = neuron_acts,      # {str(id): float}
        firing_info = firing_info,      # [(id, act), ...] sorted by strength
        step        = step,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Neuron chip renderer  (shows ID + raw activation, not translated English)
# ─────────────────────────────────────────────────────────────────────────────

def draw_neuron_chips(ax, firing_info: list[tuple[int, float]],
                       auto_labels: dict[int, str],
                       max_chips: int = 12) -> None:
    """
    Display neuron ID + activation value as chips.
    Colour = activation intensity (blue→red heat).
    Sub-label = auto_label token if available (small grey text).
    """
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("#111111")

    top = firing_info[:max_chips]

    if not top:
        ax.text(0.5, 0.5, "( no neurons fired )",
                ha="center", va="center", fontsize=9, color="#666")
        return

    n    = len(top)
    cols = min(n, 6)
    rows = (n + cols - 1) // cols

    chip_w = 0.92 / cols
    chip_h = 0.82 / rows
    pad_x  = (1.0 - cols * chip_w) / (cols + 1)
    pad_y  = (1.0 - rows * chip_h) / (rows + 1)

    # Normalise activation to [0,1] for colour
    acts      = np.array([a for _, a in top])
    act_norm  = (acts - acts.min()) / max(acts.max() - acts.min(), 1e-6)

    for i, (nid, act) in enumerate(top):
        r, c   = divmod(i, cols)
        x      = pad_x * (c + 1) + chip_w * c
        y      = 1.0 - (pad_y * (r + 1) + chip_h * (r + 1))
        colour = plt.cm.plasma(0.2 + 0.7 * act_norm[i])   # purple→yellow

        rect = mpatches.FancyBboxPatch(
            (x, y), chip_w - 0.01, chip_h - 0.02,
            boxstyle="round,pad=0.01", linewidth=0,
            facecolor=colour, alpha=0.90,
            transform=ax.transAxes, clip_on=True,
        )
        ax.add_patch(rect)

        # Neuron ID + activation
        ax.text(x + (chip_w - 0.01) / 2,
                y + (chip_h - 0.02) * 0.62,
                f"#{nid}  {act:.3f}",
                ha="center", va="center",
                fontsize=6.5, fontweight="bold",
                color="white", transform=ax.transAxes, clip_on=True)

        # Auto-label hint (small, grey)
        hint = auto_labels.get(nid, "")
        if hint and hint != "unlabelled":
            short = hint.split("|")[0].strip()[:18]
            ax.text(x + (chip_w - 0.01) / 2,
                    y + (chip_h - 0.02) * 0.22,
                    short,
                    ha="center", va="center",
                    fontsize=5, color="#cccccc",
                    transform=ax.transAxes, clip_on=True)

    # Legend: colour bar ticks
    ax.text(0.01, 0.02, f"weak ({acts.min():.2f})",
            transform=ax.transAxes, fontsize=5, color="#888", va="bottom")
    ax.text(0.99, 0.02, f"strong ({acts.max():.2f})",
            transform=ax.transAxes, fontsize=5, color="#888",
            va="bottom", ha="right")


# ─────────────────────────────────────────────────────────────────────────────
# Label mode — interactive viewer
# ─────────────────────────────────────────────────────────────────────────────

def _project_pc(xyz: np.ndarray, rgb: np.ndarray,
                axis_h: int, axis_v: int, flip_v: bool = False,
                max_pts: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (h, v, colours) for a 2-D projection of a point cloud."""
    valid = np.any(xyz != 0, axis=1)
    pts   = xyz[valid]
    clrs  = np.clip(rgb[valid].astype(np.float32) / 255.0, 0, 1)
    if len(pts) > max_pts:
        sel  = np.random.choice(len(pts), max_pts, replace=False)
        pts  = pts[sel]; clrs = clrs[sel]
    h = pts[:, axis_h]
    v = pts[:, axis_v] * (-1 if flip_v else 1)
    return h, v, clrs


def _prerender_label_image(fd: dict, auto_labels: dict,
                            ep_idx: int, n_labeled: int, n_frames: int,
                            label_text: str, dpi: int = 90) -> np.ndarray:
    """
    Render a frame to a fixed-layout RGB image (no interactive 3D).
    Three 2-D projection views + neuron chips row.
    Returns (H, W, 3) uint8.
    """
    import matplotlib
    step        = fd["step"]
    gripper_lbl = "GRIPPER CLOSE" if fd["gripper"] > 0 else "GRIPPER OPEN"

    fig = plt.figure(figsize=(14, 5.2), facecolor="#0d0d0d", dpi=dpi)
    gs2 = fig.add_gridspec(2, 3,
                            height_ratios=[5, 1.1],
                            wspace=0.06, hspace=0.08,
                            left=0.03, right=0.97,
                            top=0.91, bottom=0.02)

    VIEW_CONFIGS = [
        # (title, axis_h, axis_v, flip_v, xlabel, ylabel, xyz_key, rgb_key)
        ("AgentView — front  (X vs Z)",   0, 2, False, "X →", "Z ↑",   "pc_xyz",  "pc_rgb"),
        ("AgentView — top  (X vs Y)",      0, 1, True,  "X →", "Y ↑",   "pc_xyz",  "pc_rgb"),
        ("Eye-in-Hand — front (X vs Z)",   0, 2, False, "X →", "Z ↑",   "eih_xyz", "eih_rgb"),
    ]
    axes2d = []
    for col, (title, ax_h, ax_v, fv, xl, yl, xk, rk) in enumerate(VIEW_CONFIGS):
        ax = fig.add_subplot(gs2[0, col])
        ax.set_facecolor("#111111")
        ax.set_aspect("equal", adjustable="datalim")

        h, v, clrs = _project_pc(fd[xk], fd[rk], ax_h, ax_v, fv)
        if len(h):
            ax.scatter(h, v, c=clrs, s=0.6, linewidths=0, rasterized=True)

        # EEF marker
        eef = fd["eef_xyz"]
        ax.scatter([eef[ax_h]], [eef[ax_v] * (-1 if fv else 1)],
                   marker="*", s=120, c="#ffff00", zorder=5, linewidths=0)

        # Predicted path
        fut = fd["future_xyz"]   # (n_act, 3)
        if len(fut) > 1:
            fh = fut[:, ax_h]
            fv_ = fut[:, ax_v] * (-1 if fv else 1)
            ax.plot(fh, fv_, "-o", color="#00e5ff", linewidth=0.9,
                    markersize=2, alpha=0.7, zorder=4)

        ax.set_title(title, fontsize=7, color="#cccccc", pad=2)
        ax.set_xlabel(xl, fontsize=6, color="#666"); ax.set_ylabel(yl, fontsize=6, color="#666")
        ax.tick_params(labelsize=5, colors="#555")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        axes2d.append(ax)

    # ── Neuron chips row ──────────────────────────────────────────────────
    ax_chips = fig.add_subplot(gs2[1, :])
    draw_neuron_chips(ax_chips, fd["firing_info"], auto_labels, max_chips=12)

    # ── Title / status bar ────────────────────────────────────────────────
    status = (f"Episode {ep_idx}  •  step {step}  •  {len(fd['firing_info'])} neurons  "
              f"•  {gripper_lbl}  •  {n_labeled}/{n_frames} labeled")
    lbl_colour = "#66FF66" if label_text else "#888888"
    lbl_show   = f'✅  "{label_text}"' if label_text else "( not yet labeled — press  L  to label )"
    fig.text(0.5, 0.96, status, ha="center", va="top",
             fontsize=7.5, color="#aaaaaa")
    fig.text(0.5, 0.935, lbl_show, ha="center", va="top",
             fontsize=9, color=lbl_colour, fontweight="bold")

    fig.canvas.draw()
    buf  = fig.canvas.buffer_rgba()
    img  = np.asarray(buf)[:, :, :3].copy()
    plt.close(fig)
    return img


def run_label_mode(
    policy,
    zarr_path: str,
    device,
    ep_idx:    int,
    n_frames:  int,
    label_file: pathlib.Path,
    auto_labels: dict[int, str],
) -> None:

    z         = zarr.open(zarr_path, mode="r")
    ep_ends   = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s      = int(ep_starts[ep_idx])
    ep_e      = int(ep_ends[ep_idx])
    ep_len    = ep_e - ep_s
    usable    = ep_len - 2

    frame_steps = np.linspace(0, usable - 1, n_frames, dtype=int)
    entries     = load_label_file(label_file)

    # ── Pass 1: policy inference ──────────────────────────────────────────
    print(f"Computing policy output for {n_frames} frames …")
    frames: list[dict] = []
    for fi, step in enumerate(frame_steps):
        print(f"  {fi+1}/{n_frames}  step={int(step)}", end="\r")
        frames.append(compute_frame(policy, z, device, ep_s, int(step)))
    print("\nPolicy done.")

    current = {"fi": 0}

    # ── Helper: current label text for a frame ────────────────────────────
    def _get_label(fi: int) -> str:
        e = find_entry(entries, ep_idx, frames[fi]["step"])
        return e["label"] if e else ""

    def _n_labeled() -> int:
        return sum(1 for e in entries if e["episode"] == ep_idx)

    # ── Pass 2: pre-render all frames to images ───────────────────────────
    print(f"Pre-rendering {n_frames} frame images …")
    images: list[np.ndarray] = []
    for fi, fd in enumerate(frames):
        print(f"  {fi+1}/{n_frames}", end="\r")
        images.append(_prerender_label_image(
            fd, auto_labels, ep_idx, _n_labeled(), n_frames, _get_label(fi)
        ))
    print("\nRendering done — launching window.")

    def refresh_image(fi: int) -> None:
        """Regenerate the image for frame fi (after a label change)."""
        images[fi] = _prerender_label_image(
            frames[fi], auto_labels, ep_idx, _n_labeled(), n_frames, _get_label(fi)
        )

    # ── Build viewer window ───────────────────────────────────────────────
    fig_v = plt.figure(figsize=(14, 6.4), facecolor="#0d0d0d")
    fig_v.subplots_adjust(top=0.97, bottom=0.12, left=0.0, right=1.0)

    ax_img = fig_v.add_axes([0.0, 0.14, 1.0, 0.86])
    ax_img.axis("off")
    ax_img.set_facecolor("#0d0d0d")
    im_handle = ax_img.imshow(images[0], interpolation="bilinear")

    # Slider
    ax_sl  = fig_v.add_axes([0.08, 0.07, 0.72, 0.025], facecolor="#222")
    slider = Slider(ax_sl, "", 0, n_frames - 1, valinit=0, valstep=1, color="#42A5F5")
    ax_sl.set_xlabel(
        f"◄ ► arrow keys to navigate  |  L to label  |  Episode {ep_idx}",
        color="#666", fontsize=7, labelpad=1)

    # Label button
    ax_btn = fig_v.add_axes([0.82, 0.055, 0.14, 0.045], facecolor="#1a3a1a")
    btn    = Button(ax_btn, "Label  [ L ]", color="#1a4a1a", hovercolor="#2a7a2a")
    btn.label.set_color("white"); btn.label.set_fontsize(9)

    # ── Update display ────────────────────────────────────────────────────
    def update_display(fi: int) -> None:
        current["fi"] = fi
        im_handle.set_data(images[fi])
        slider.eventson = False
        slider.set_val(fi)
        slider.eventson = True
        fig_v.canvas.draw_idle()

    # ── Prompt label via native tkinter dialog ────────────────────────────
    def prompt_label(_event=None) -> None:
        import tkinter as tk
        from tkinter import simpledialog
        fi   = current["fi"]
        step = frames[fi]["step"]
        old  = _get_label(fi)

        root = tk.Tk()
        root.withdraw()
        root.lift()
        root.attributes("-topmost", True)
        lbl = simpledialog.askstring(
            f"Label — step {step}",
            f"Type a state description for step {step}:",
            initialvalue=old,
            parent=root,
        )
        root.destroy()

        if lbl is None:
            return   # cancelled

        lbl = lbl.strip()
        if not lbl:
            return

        nonlocal entries
        entries = [e for e in entries
                   if not (e["episode"] == ep_idx and e["step"] == step)]
        entries.append({
            "episode": ep_idx,
            "step":    step,
            "label":   lbl,
            "neurons": frames[fi]["neuron_acts"],
        })
        save_label_file(label_file, entries)

        # Refresh only this frame's image
        refresh_image(fi)
        update_display(fi)

    def on_key(event) -> None:
        fi = current["fi"]
        if event.key in ("right", "d"):
            update_display(min(fi + 1, n_frames - 1))
        elif event.key in ("left", "a"):
            update_display(max(fi - 1, 0))
        elif event.key in ("l", "L"):
            prompt_label()

    def on_slider(val) -> None:
        update_display(int(round(val)))

    slider.on_changed(on_slider)
    btn.on_clicked(prompt_label)
    fig_v.canvas.mpl_connect("key_press_event", on_key)

    update_display(0)
    plt.show()
    print(f"\nSession ended.  Total labels in file: {len(entries)}")


# ─────────────────────────────────────────────────────────────────────────────
# Compare mode — consistency analysis
# ─────────────────────────────────────────────────────────────────────────────

def run_compare_mode(label_file: pathlib.Path,
                     auto_labels: dict[int, str],
                     top_n: int = 20) -> None:

    entries = load_label_file(label_file)
    if not entries:
        print(f"No labels found in {label_file}")
        return

    # Group by label
    by_label: dict[str, list[LabelEntry]] = {}
    for e in entries:
        by_label.setdefault(e["label"], []).append(e)

    print(f"\nLoaded {len(entries)} labeled frames "
          f"across {len(set(e['episode'] for e in entries))} episodes")
    print(f"Unique state labels: {sorted(by_label.keys())}\n")

    # ── For each label: collect neuron statistics ─────────────────────────
    # stats[label][neuron_id] = list of activation values (one per instance)
    for lbl, group in sorted(by_label.items()):
        _analyze_label(lbl, group, auto_labels, top_n)


def _analyze_label(lbl: str, group: list[LabelEntry],
                   auto_labels: dict[int, str], top_n: int) -> None:

    episodes = sorted(set(e["episode"] for e in group))
    n_ep     = len(episodes)
    ep_map   = {ep: i for i, ep in enumerate(episodes)}

    # Collect all neuron IDs that ever fired for this label
    all_nids: set[int] = set()
    for e in group:
        all_nids.update(int(k) for k in e["neurons"].keys())

    all_nids_sorted = sorted(all_nids)

    # Build matrix: rows=neurons, cols=instances
    # cell = activation (0 if not fired)
    n_inst = len(group)
    n_neur = len(all_nids_sorted)
    nid_idx = {nid: i for i, nid in enumerate(all_nids_sorted)}

    mat = np.zeros((n_neur, n_inst), dtype=np.float32)
    for j, e in enumerate(group):
        for k, v in e["neurons"].items():
            i = nid_idx[int(k)]
            mat[i, j] = float(v)

    # Consistency: fraction of instances where neuron fired
    consistency = (mat > 0).mean(axis=1)   # (n_neur,)
    mean_act    = mat.mean(axis=1)          # (n_neur,) mean activation

    # Top-N by consistency (break ties by mean_act)
    order    = np.lexsort((-mean_act, -consistency))[:top_n]
    top_nids = [all_nids_sorted[i] for i in order]

    print(f"━━━  \"{lbl}\"  ━━━  {n_inst} instances, {n_ep} episode(s)")
    print(f"  {'Neuron':>7}  {'Consistency':>12}  {'Mean act':>9}  Auto-label hint")
    for nid in top_nids:
        i    = nid_idx[nid]
        cons = consistency[i]
        mean = mean_act[i]
        hint = auto_labels.get(nid, "—")
        if hint and hint != "unlabelled":
            hint = " | ".join(hint.split("|")[:2]).strip()
        print(f"  #{nid:>6}  {cons:>12.1%}  {mean:>9.4f}  {hint}")
    print()

    # ── Plot: heatmap + consistency bar ───────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, n_inst * 0.4 + 2)),
                             facecolor="#0d0d0d")
    fig.suptitle(f'State: "{lbl}"  —  {n_inst} instances across {n_ep} episode(s)',
                 fontsize=11, color="white")

    # Left: heatmap (neurons × instances)
    sub_mat   = mat[order, :]                 # (top_n, n_inst)
    ax        = axes[0]
    ax.set_facecolor("#111")
    im = ax.imshow(sub_mat, aspect="auto", cmap="plasma",
                   origin="upper", interpolation="nearest")
    ax.set_xticks(range(n_inst))
    ax.set_xticklabels(
        [f"ep{e['episode']}\ns{e['step']}" for e in group],
        fontsize=6, color="#aaa", rotation=45, ha="right")
    ax.set_yticks(range(len(top_nids)))
    ax.set_yticklabels(
        [f"#{nid}" for nid in top_nids],
        fontsize=6, color="#aaa")
    ax.set_title("Activation heatmap\n(neuron × instance)", fontsize=8, color="white")
    plt.colorbar(im, ax=ax, label="activation", shrink=0.6)

    # Right: consistency bar chart
    ax2 = axes[1]
    ax2.set_facecolor("#111")
    cons_top = consistency[order]
    colours  = [plt.cm.RdYlGn(c) for c in cons_top]
    bars     = ax2.barh(range(len(top_nids)), cons_top * 100,
                        color=colours, edgecolor="none")
    ax2.set_yticks(range(len(top_nids)))
    ax2.set_yticklabels([f"#{nid}" for nid in top_nids],
                         fontsize=6, color="#aaa")
    ax2.set_xlabel("Consistency  (%  of instances fired)", fontsize=8, color="#888")
    ax2.set_xlim(0, 105)
    ax2.axvline(50, color="#555", linewidth=0.8, linestyle="--")
    ax2.set_title("Neuron consistency", fontsize=8, color="white")
    ax2.invert_yaxis()
    ax2.tick_params(colors="#888")

    # Add auto-label hint annotations to bar chart
    for i, nid in enumerate(top_nids):
        hint = auto_labels.get(nid, "")
        if hint and hint != "unlabelled":
            short = " | ".join(hint.split("|")[:2]).strip()[:25]
            ax2.text(1, i, short, va="center", fontsize=5, color="#888888")

    for a in [ax, ax2]:
        a.spines[:].set_color("#333")
        a.tick_params(colors="#888")

    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Neuron mode — find all frames where specified neurons fire, show 3D grid
# ─────────────────────────────────────────────────────────────────────────────

def _fast_sae_latents_batch(policy, obs_batch: dict, device) -> np.ndarray | None:
    """
    Run encoder + SAE only (NO flow-matching denoising).
    Returns (B, d_hidden) numpy array of activations, or None if no SAE.
    ~50x faster than predict_action for scanning.
    """
    enc = policy.obs_encoder   # SAEWrappedEncoder (or plain encoder)

    # Normalise observations — normalizer may return CPU tensors regardless of input device
    nobs = policy.normalizer.normalize(obs_batch)
    nobs = {k: v.to(device) for k, v in nobs.items()}
    if not policy.use_pc_color:
        nobs["point_cloud"] = nobs["point_cloud"][..., :3]
        if "eye_in_hand_point_cloud" in nobs:
            nobs["eye_in_hand_point_cloud"] = nobs["eye_in_hand_point_cloud"][..., :3]

    B = next(iter(nobs.values())).shape[0]
    To = policy.n_obs_steps   # 2

    # Flatten time dim: (B*To, ...) exactly as predict_action does
    flat = {k: v[:, :To].reshape(-1, *v.shape[2:]) for k, v in nobs.items()}

    if hasattr(enc, "sae") and hasattr(enc, "encoder"):
        # SAEWrappedEncoder — run inner encoder then SAE directly
        with torch.no_grad():
            raw = enc.encoder(flat)                     # (B*To, d_in)
            _, latents = enc.sae(raw, track=False)      # (B*To, d_hidden)
        # Average over obs steps → (B, d_hidden)
        lat = latents.view(B, To, -1).mean(dim=1)
        return lat.cpu().numpy()
    else:
        # No SAE present
        return None


def scan_for_neurons(
    policy,
    z,
    device,
    neuron_ids:     list[int],
    episodes:       list[int] | None,
    stride:         int,
    min_activation: float,
    max_frames:     int,
    batch_size:     int = 32,
) -> list[dict]:
    """
    Fast batched scan.  Only runs encoder+SAE (no flow-matching denoising).
    Collect frames where ALL specified neurons fire above `min_activation`.
    Return up to `max_frames` hits sorted by descending combined activation.
    """
    ep_ends   = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    n_ep      = len(ep_ends)
    scan_eps  = list(range(n_ep)) if episodes is None else episodes

    To        = 2   # n_obs_steps
    hits: list[dict] = []

    for ep in scan_eps:
        ep_s   = int(ep_starts[ep])
        ep_e   = int(ep_ends[ep])
        usable = (ep_e - ep_s) - To
        if usable < 1:
            continue

        steps = list(range(0, usable, stride))
        print(f"  Episode {ep}: {len(steps)} steps to scan …", flush=True)

        # ── Process in batches ────────────────────────────────────────────
        for b_start in range(0, len(steps), batch_size):
            batch_steps = steps[b_start: b_start + batch_size]
            B = len(batch_steps)

            # Pre-load all frames in this batch as numpy first (fast zarr read)
            pc_ag_buf  = _stack_ag(z, ep_s, batch_steps, To)    # (B, To, N, 6)
            pc_eih_buf = _stack_eih(z, ep_s, batch_steps, To)
            state_buf  = _stack_state(z, ep_s, batch_steps, To)  # (B, To, state_dim)

            obs_batch = _obs_batch_dict(pc_ag_buf, pc_eih_buf, state_buf, device)

            lat = _fast_sae_latents_batch(policy, obs_batch, device)
            if lat is None:
                print("  ⚠️  No SAE found in policy — cannot scan neurons.")
                return []

            # Check each sample in batch
            for i, step in enumerate(batch_steps):
                acts = {nid: float(lat[i, nid]) for nid in neuron_ids}
                if not all(v >= min_activation for v in acts.values()):
                    continue

                combined = sum(acts.values())

                # Top-8 co-firing neurons (across ALL 8192, including target)
                row = lat[i]   # (d_hidden,)
                top8_idx = np.argsort(row)[::-1][:8]
                top8_set = set(top8_idx.tolist())
                # Always include target neurons even if outside top-8
                all_idx = list(top8_idx) + [nid for nid in neuron_ids if nid not in top8_set]
                cofiring = [(int(idx), float(row[idx])) for idx in all_idx if row[idx] > 0]

                hits.append(dict(
                    episode     = ep,
                    step        = step,
                    combined    = combined,
                    neuron_acts = acts,
                    cofiring    = cofiring,   # [(id, act), ...] top-8 active neurons
                    pc_xyz      = pc_ag_buf[i, 0, :, :3],
                    pc_rgb      = pc_ag_buf[i, 0, :, 3:],
                    eih_xyz     = pc_eih_buf[i, 0, :, :3],
                    eih_rgb     = pc_eih_buf[i, 0, :, 3:],
                    eef_xyz     = state_buf[i, 0, :3],
                    # future_xyz filled in below for top hits only
                    future_xyz  = np.zeros((1, 3), dtype=np.float32),
                    gripper     = 0.0,
                ))

        print(f"    → {len(hits)} hits so far")

    # Spread hits across episodes: round-robin by episode (best per episode first,
    # then 2nd best per episode, etc.) so the grid shows diverse trajectories.
    from collections import defaultdict
    by_ep: dict[int, list] = defaultdict(list)
    for h in hits:
        by_ep[h["episode"]].append(h)
    for ep_hits in by_ep.values():
        ep_hits.sort(key=lambda h: h["combined"], reverse=True)

    top_hits: list[dict] = []
    round_idx = 0
    ep_keys = sorted(by_ep.keys())
    while len(top_hits) < max_frames:
        added = False
        for ep in ep_keys:
            if round_idx < len(by_ep[ep]):
                top_hits.append(by_ep[ep][round_idx])
                added = True
                if len(top_hits) >= max_frames:
                    break
        if not added:
            break
        round_idx += 1

    if not top_hits:
        return top_hits

    # ── Co-firing consistency report ─────────────────────────────────────────
    from collections import Counter
    n_hits = len(top_hits)
    cofiring_counter: Counter = Counter()
    cofiring_sum: dict[int, float] = {}
    for h in top_hits:
        seen = set()
        for nid, act in h["cofiring"]:
            if nid not in seen:
                cofiring_counter[nid] += 1
                cofiring_sum[nid] = cofiring_sum.get(nid, 0.0) + act
                seen.add(nid)
    print(f"\n{'─'*55}")
    print(f"Co-firing neuron consistency across {n_hits} matched frames:")
    print(f"  {'Neuron ID':>10}  {'Pct frames':>10}  {'Mean act':>9}")
    for nid, cnt in cofiring_counter.most_common(20):
        marker = " ◀ target" if nid in neuron_ids else ""
        print(f"  #{nid:>9}  {100*cnt/n_hits:>9.0f}%  {cofiring_sum[nid]/cnt:>9.4f}{marker}")
    print(f"{'─'*55}\n")

    # ── Full predict_action only for the top hits (to get predicted path) ──
    print(f"\nRunning full inference on {len(top_hits)} top hits for predicted paths …")
    for h in top_hits:
        ep_s  = int(ep_starts[h["episode"]])
        t     = ep_s + h["step"]
        To    = 2
        pc_ag  = _zarr_ag(z, t, To)
        pc_eih = _zarr_eih(z, t, To)
        state  = _zarr_state(z, t, To)
        obs = _obs_dict(pc_ag, pc_eih, state, device)
        with torch.no_grad():
            result = policy.predict_action(obs)
        pred_act = result["action"].squeeze(0).cpu().numpy()
        grip_idx = _ENV_CFG.get("gripper_cmd_action_index", 6)
        h["future_xyz"] = pred_act[:, :3]
        h["gripper"]    = float(pred_act[0, grip_idx]) if pred_act.shape[1] > grip_idx else 0.0

    return top_hits


# ─────────────────────────────────────────────────────────────────────────────
# Segment mode — divide a trajectory into stages based on policy thinking
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Verify mode — scan all episodes with labeled neuron signatures, show matches
# ─────────────────────────────────────────────────────────────────────────────

def run_verify_mode(
    policy,
    zarr_path:          str,
    device,
    label_file:         pathlib.Path,
    episodes:           list[int] | None = None,
    stride:             int   = 3,
    top_k_neurons:      int   = 5,
    min_score:          float = 0.5,
    max_frames_per_lbl: int   = 6,
    batch_size:         int   = 32,
) -> None:
    """
    For each label in label_file, compute a neuron signature (top-K neurons
    by mean activation from labeled examples).  Scan all episodes and find
    frames that best match each signature.  Display in a grid:
        rows  = labels
        cols  = matching frames from *other* episodes
    so the user can visually verify whether the label applies.
    """
    from collections import defaultdict

    entries = load_label_file(label_file)
    if not entries:
        print(f"No labels found in {label_file}")
        return

    # ── Build per-label neuron signature ─────────────────────────────────
    by_label: dict[str, list] = defaultdict(list)
    for e in entries:
        by_label[e["label"]].append(e)

    label_sigs: dict[str, list[int]] = {}   # label → [top neuron ids]
    label_src:  dict[str, set]       = {}   # label → {(ep, step)} already labeled

    print("\nLabel signatures (top neurons):")
    for lbl, group in sorted(by_label.items()):
        neuron_sum: dict[int, float] = {}
        for e in group:
            for nid_s, act in e["neurons"].items():
                nid = int(nid_s)
                neuron_sum[nid] = neuron_sum.get(nid, 0.0) + act
        n = len(group)
        top_k = sorted(neuron_sum.items(), key=lambda x: -x[1] / n)[:top_k_neurons]
        label_sigs[lbl] = [nid for nid, _ in top_k]
        label_src[lbl]  = {(e["episode"], e["step"]) for e in group}
        print(f'  "{lbl}"  →  {[nid for nid, _ in top_k]}')
    print()

    # ── Scan all episodes ─────────────────────────────────────────────────
    z         = zarr.open(zarr_path, mode="r")
    ep_ends   = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    n_ep      = len(ep_ends)
    scan_eps  = list(range(n_ep)) if episodes is None else episodes
    To        = 2

    # hits_per_label[lbl] = list of hit dicts
    hits_per_label: dict[str, list] = {lbl: [] for lbl in label_sigs}

    for ep in scan_eps:
        ep_s   = int(ep_starts[ep])
        ep_e   = int(ep_ends[ep])
        usable = (ep_e - ep_s) - To
        if usable < 1:
            continue
        steps = list(range(0, usable, stride))
        print(f"  Episode {ep}: {len(steps)} steps …", flush=True)

        for b_start in range(0, len(steps), batch_size):
            batch_steps = steps[b_start: b_start + batch_size]

            pc_ag_buf  = _stack_ag(z, ep_s, batch_steps, To)
            pc_eih_buf = _stack_eih(z, ep_s, batch_steps, To)
            state_buf  = _stack_state(z, ep_s, batch_steps, To)

            obs_batch = _obs_batch_dict(pc_ag_buf, pc_eih_buf, state_buf, device)
            lat = _fast_sae_latents_batch(policy, obs_batch, device)
            if lat is None:
                print("  No SAE found."); return

            for i, step in enumerate(batch_steps):
                row = lat[i]   # (d_hidden,)
                for lbl, sig in label_sigs.items():
                    score = float(sum(row[nid] for nid in sig))
                    if score < min_score:
                        continue
                    # Mark whether this frame was already labeled by the user
                    already = (ep, step) in label_src[lbl]
                    hits_per_label[lbl].append(dict(
                        episode  = ep,
                        step     = step,
                        score    = score,
                        already  = already,
                        pc_xyz   = pc_ag_buf[i, 0, :, :3],
                        pc_rgb   = pc_ag_buf[i, 0, :, 3:],
                        eih_xyz  = pc_eih_buf[i, 0, :, :3],
                        eef_xyz  = state_buf[i, 0, :3],
                    ))

    # ── Round-robin trim per label ────────────────────────────────────────
    def _round_robin(hits: list, n: int) -> list:
        by_ep: dict = defaultdict(list)
        for h in hits:
            by_ep[h["episode"]].append(h)
        for v in by_ep.values():
            v.sort(key=lambda h: -h["score"])
        out: list = []
        ep_keys = sorted(by_ep.keys())
        ri = 0
        while len(out) < n:
            added = False
            for ek in ep_keys:
                if ri < len(by_ep[ek]):
                    out.append(by_ep[ek][ri]); added = True
                    if len(out) >= n: break
            if not added: break
            ri += 1
        return out

    for lbl in list(hits_per_label.keys()):
        hits_per_label[lbl].sort(key=lambda h: -h["score"])
        hits_per_label[lbl] = _round_robin(hits_per_label[lbl], max_frames_per_lbl)

    labels_with_hits = [lbl for lbl in sorted(hits_per_label) if hits_per_label[lbl]]
    if not labels_with_hits:
        print("No matching frames found. Try lowering --min-score or --stride.")
        return

    # ── Pre-render each hit as a 2-view image (front + top-down) ─────────
    # ── Pre-render each hit as a top-down image only ─────────────────────
    def _render_topdown(h: dict, dpi: int = 100) -> np.ndarray:
        fig2 = plt.figure(figsize=(3.8, 3.8), facecolor="#0d0d0d", dpi=dpi)
        ax2  = fig2.add_axes([0.04, 0.04, 0.92, 0.92])
        ax2.set_facecolor("#111111")
        ax2.set_aspect("equal", adjustable="datalim")

        xyz = h["pc_xyz"]; rgb = h["pc_rgb"]
        valid = np.any(xyz != 0, axis=1)
        pts  = xyz[valid]; clrs = np.clip(rgb[valid] / 255.0, 0, 1)
        if len(pts) > 6000:
            sel = np.random.choice(len(pts), 6000, replace=False)
            pts = pts[sel]; clrs = clrs[sel]

        # Top-down: X → horizontal, -Y → vertical (so "forward" is up)
        ax2.scatter(pts[:, 0], -pts[:, 1], c=clrs, s=1.2,
                    linewidths=0, rasterized=True)
        eef = h["eef_xyz"]
        ax2.scatter([eef[0]], [-eef[1]], marker="*", s=200,
                    c="#ffff00", zorder=5, linewidths=0)
        ax2.tick_params(labelsize=0, length=0)
        for sp in ax2.spines.values():
            sp.set_edgecolor("#333")

        fig2.canvas.draw()
        img = np.asarray(fig2.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig2)
        return img

    print("\nPre-rendering top-down images …")
    rendered: dict[str, list[np.ndarray]] = {}
    for lbl in labels_with_hits:
        rendered[lbl] = []
        for hi, h in enumerate(hits_per_label[lbl]):
            print(f"  {lbl[:35]}  {hi+1}/{len(hits_per_label[lbl])}", end="\r")
            rendered[lbl].append(_render_topdown(h))
        print()
    print("Done — launching viewer.")

    # ── Corrections store: {lbl: {(ep, step): True/False (incorrect)}} ───
    corrections_path = label_file.parent / (label_file.stem + "_corrections.json")
    # Load existing corrections if any
    if corrections_path.exists():
        raw_corr = json.loads(corrections_path.read_text())
        corrections: dict[str, dict] = {
            lbl: {tuple(k.split(",")): v for k, v in inner.items()}
            for lbl, inner in raw_corr.items()
        }
    else:
        corrections = {}
    for lbl in labels_with_hits:
        if lbl not in corrections:
            corrections[lbl] = {}

    def _is_incorrect(lbl: str, ep: int, step: int) -> bool:
        return corrections[lbl].get((str(ep), str(step)), False)

    def _toggle(lbl: str, ep: int, step: int) -> bool:
        key = (str(ep), str(step))
        corrections[lbl][key] = not corrections[lbl].get(key, False)
        return corrections[lbl][key]

    def _save_corrections() -> None:
        out = {
            lbl: {f"{k[0]},{k[1]}": v for k, v in inner.items()}
            for lbl, inner in corrections.items()
        }
        corrections_path.write_text(json.dumps(out, indent=2))
        n_wrong = sum(1 for inner in corrections.values() for v in inner.values() if v)
        print(f"💾  Saved {n_wrong} incorrect marks → {corrections_path}")

    # ── Interactive paginated viewer ──────────────────────────────────────
    n_labels = len(labels_with_hits)
    MAX_COLS = max_frames_per_lbl
    current  = {"li": 0}

    fig_v = plt.figure(figsize=(MAX_COLS * 3.0 + 0.5, 5.2), facecolor="#0d0d0d")

    # Reserve space: top title, bottom slider, middle = frame grid
    gs_v = fig_v.add_gridspec(1, MAX_COLS,
                               top=0.88, bottom=0.14,
                               left=0.02, right=0.98,
                               wspace=0.04)

    frame_axes: list = [fig_v.add_subplot(gs_v[0, c]) for c in range(MAX_COLS)]
    for ax in frame_axes:
        ax.axis("off")

    ax_sl  = fig_v.add_axes([0.08, 0.05, 0.84, 0.025], facecolor="#222")
    slider = Slider(ax_sl, "", 0, n_labels - 1, valinit=0, valstep=1, color="#42A5F5")
    ax_sl.set_xlabel(
        "◄ ►  switch label  |  CLICK a frame to mark INCORRECT (red)  |  S to save",
        color="#555", fontsize=7, labelpad=1,
    )

    def _draw_page(li: int) -> None:
        current["li"] = li
        lbl   = labels_with_hits[li]
        hits  = hits_per_label[lbl]
        imgs  = rendered[lbl]
        n     = len(hits)

        n_wrong  = sum(1 for h in hits if _is_incorrect(lbl, h["episode"], h["step"]))
        n_mine   = sum(1 for h in hits if h["already"])

        fig_v.suptitle(
            f'Label {li+1}/{n_labels}:  "{lbl}"\n'
            f'{n} frames found  •  {n_mine} are your own (green)  •  '
            f'{n_wrong} marked incorrect (red)  —  click to toggle',
            fontsize=9, color="#ffffff", y=0.975,
        )

        for ci, ax in enumerate(frame_axes):
            ax.cla(); ax.axis("off")
            ax.set_facecolor("#0d0d0d")
            if ci >= n:
                continue

            h       = hits[ci]
            img     = imgs[ci]
            wrong   = _is_incorrect(lbl, h["episode"], h["step"])

            # Display image
            ax.imshow(img, interpolation="bilinear")
            ax.axis("off")

            # Overlay for incorrect frames
            if wrong:
                ax.set_facecolor("#0d0d0d")
                ax.imshow(img, interpolation="bilinear", alpha=0.35)
                ax.text(0.5, 0.5, "✗\nINCORRECT",
                        transform=ax.transAxes,
                        ha="center", va="center",
                        fontsize=16, fontweight="bold",
                        color="#ff3333", alpha=0.95,
                        bbox=dict(boxstyle="round", fc="#000000aa", lw=0))

            # Border colour
            if wrong:
                border_col, lw = "#ff3333", 3.0
            elif h["already"]:
                border_col, lw = "#00ff88", 2.5
            else:
                border_col, lw = "#555555", 1.0

            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(lw)

            tag = " ✅" if h["already"] else (" ✗" if wrong else "")
            ax.set_title(
                f"ep{h['episode']}  s{h['step']}{tag}\nscore={h['score']:.2f}",
                fontsize=7.5, color="#ff6666" if wrong else "#cccccc",
                pad=3,
            )

        slider.eventson = False
        slider.set_val(li)
        slider.eventson = True
        fig_v.canvas.draw_idle()

    # Click handler: click on any frame axis to toggle incorrect
    def on_click(event) -> None:
        li  = current["li"]
        lbl = labels_with_hits[li]
        for ci, ax in enumerate(frame_axes):
            if event.inaxes is ax and ci < len(hits_per_label[lbl]):
                h = hits_per_label[lbl][ci]
                _toggle(lbl, h["episode"], h["step"])
                _draw_page(li)
                break

    def on_key(event) -> None:
        li = current["li"]
        if event.key in ("right", "d"):
            _draw_page(min(li + 1, n_labels - 1))
        elif event.key in ("left", "a"):
            _draw_page(max(li - 1, 0))
        elif event.key in ("s", "S"):
            _save_corrections()

    slider.on_changed(lambda v: _draw_page(int(round(v))))
    fig_v.canvas.mpl_connect("button_press_event", on_click)
    fig_v.canvas.mpl_connect("key_press_event", on_key)
    fig_v.canvas.mpl_connect("close_event", lambda e: _save_corrections())

    _draw_page(0)
    print("\nWindow open — click a frame to mark incorrect, S to save, ◄ ► to browse labels.")
    plt.show()


# ════════════════════════════════════════════════════════════════
# COVERAGE MODE  — does the label set explain the full episode?
# ════════════════════════════════════════════════════════════════

def run_coverage_mode(
    policy,
    zarr_path:      str,
    device,
    label_file:     pathlib.Path,
    episodes:       list[int] | None = None,
    stride:         int   = 1,
    top_k_neurons:  int   = 5,
    min_score:      float = 0.5,
    batch_size:     int   = 32,
) -> None:
    """
    Score every timestep of each episode against all label signatures and show:
      • Activation heatmap  (labels × time)
      • Winning-label colour band  per episode
      • Coverage %  — fraction of frames matched by ≥1 label above min_score

    Corrections from <label_file_stem>_corrections.json are applied
    automatically so incorrect frames are excluded from signatures.
    """
    from collections import defaultdict
    from matplotlib.cm import get_cmap
    from matplotlib.patches import Patch

    # ── Load labels ───────────────────────────────────────────────────────
    entries = load_label_file(label_file)
    if not entries:
        print(f"No labels found in {label_file}"); return

    # ── Apply corrections (exclude marked-incorrect frames from sigs) ────
    corr_path = label_file.parent / (label_file.stem + "_corrections.json")
    incorrect: dict[str, set] = {}
    if corr_path.exists():
        raw = json.loads(corr_path.read_text())
        for lbl, marks in raw.items():
            incorrect[lbl] = {tuple(k.split(",")) for k, v in marks.items() if v}
        n_removed = sum(len(s) for s in incorrect.values())
        print(f"Corrections loaded: {n_removed} incorrect frame(s) excluded from signatures.")
    else:
        print("No corrections file found — using all labeled frames.")

    # ── Build per-label neuron signatures ─────────────────────────────────
    by_label: dict[str, list] = defaultdict(list)
    for e in entries:
        lbl = e["label"]
        key = (str(e["episode"]), str(e["step"]))
        if key in incorrect.get(lbl, set()):
            continue
        by_label[lbl].append(e)

    if not by_label:
        print("No valid label entries after applying corrections."); return

    label_sigs: dict[str, list[int]] = {}
    sorted_labels = sorted(by_label.keys())
    print("\nLabel signatures (top neurons):")
    for lbl in sorted_labels:
        group = by_label[lbl]
        if not group:
            continue
        neuron_sum: dict[int, float] = {}
        for e in group:
            for nid_s, act in e["neurons"].items():
                nid = int(nid_s)
                neuron_sum[nid] = neuron_sum.get(nid, 0.0) + act
        n = len(group)
        top_k = sorted(neuron_sum.items(), key=lambda x: -x[1] / n)[:top_k_neurons]
        label_sigs[lbl] = [nid for nid, _ in top_k]
        print(f'  "{lbl[:42]}"  →  {[nid for nid, _ in top_k]}')
    print()

    label_list  = [lbl for lbl in sorted_labels if lbl in label_sigs]
    n_labels    = len(label_list)

    # ── Colour palette for labels ─────────────────────────────────────────
    cmap20       = get_cmap("tab20", max(n_labels, 1))
    label_colors = {lbl: cmap20(i) for i, lbl in enumerate(label_list)}
    UNLABELED    = (0.08, 0.08, 0.08, 1.0)

    # ── Scan episodes and build score matrices ────────────────────────────
    z         = zarr.open(zarr_path, mode="r")
    ep_ends   = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    n_ep      = len(ep_ends)
    scan_eps  = list(range(n_ep)) if episodes is None else episodes
    To        = 2

    score_matrices: dict[int, np.ndarray] = {}   # ep → (n_labels, n_steps)

    for ep in scan_eps:
        ep_s    = int(ep_starts[ep])
        ep_e    = int(ep_ends[ep])
        usable  = (ep_e - ep_s) - To
        if usable < 1:
            continue
        steps   = list(range(0, usable, stride))
        n_steps = len(steps)
        mat     = np.zeros((n_labels, n_steps), dtype=np.float32)
        print(f"  Episode {ep}: {n_steps} steps …", flush=True)

        for b_start in range(0, n_steps, batch_size):
            batch_steps = steps[b_start: b_start + batch_size]
            pc_ag_buf   = _stack_ag(z, ep_s, batch_steps, To)
            pc_eih_buf  = _stack_eih(z, ep_s, batch_steps, To)
            state_buf   = _stack_state(z, ep_s, batch_steps, To)

            obs_batch = _obs_batch_dict(pc_ag_buf, pc_eih_buf, state_buf, device)
            lat = _fast_sae_latents_batch(policy, obs_batch, device)
            if lat is None:
                print("  No SAE found."); return

            for i in range(len(batch_steps)):
                row = lat[i]
                col = b_start + i
                for li, lbl in enumerate(label_list):
                    mat[li, col] = float(sum(row[nid] for nid in label_sigs[lbl]))

        score_matrices[ep] = mat

    if not score_matrices:
        print("No episodes scanned."); return

    # ── Per-label derived metrics (averaged across all scanned episodes) ──
    # peak_frac[lbl]    = mean fractional position of activation peak (0=start,1=end)
    # specificity[lbl]  = concentration: top-10%-frames activation / total activation
    #                     → 1.0 = fires only in a narrow window; ~0.1 = fires everywhere
    peak_frac:   dict[str, list[float]] = {lbl: [] for lbl in label_list}
    specificity: dict[str, list[float]] = {lbl: [] for lbl in label_list}

    for ep, mat in score_matrices.items():
        n_steps = mat.shape[1]
        for li, lbl in enumerate(label_list):
            row = mat[li]
            total = row.sum()
            if total < 1e-6:
                continue
            # peak fractional position (centre-of-mass)
            ts = np.arange(n_steps)
            peak_frac[lbl].append(float((row * ts).sum() / total) / n_steps)
            # concentration: what fraction of total activation is in the top 10% frames?
            k = max(1, int(0.10 * n_steps))
            top_k_sum = np.partition(row, -k)[-k:].sum()
            specificity[lbl].append(float(top_k_sum / total))

    mean_peak  = {lbl: (np.mean(v) if v else 0.5) for lbl, v in peak_frac.items()}
    mean_spec  = {lbl: (np.mean(v) if v else 0.0) for lbl, v in specificity.items()}

    # Sort labels by their mean temporal peak so heatmap rows read left→right
    sorted_by_peak = sorted(label_list, key=lambda l: mean_peak[l])
    peak_order     = [label_list.index(l) for l in sorted_by_peak]  # row reindex

    # ── Build figure: 3 rows per episode ─────────────────────────────────
    #   Row A (tall)  : raw heatmap — shows absolute activation magnitudes
    #   Row B (tall)  : row-normalised heatmap — each label on its own scale
    #                   so you can see WHERE each label fires, not just HOW MUCH
    #   Row C (thin)  : winning-label colour band
    n_eps  = len(score_matrices)
    row_h  = [3.2, 3.2, 0.55] * n_eps
    fig, axes = plt.subplots(
        n_eps * 3, 1,
        figsize=(20, sum(row_h)),
        facecolor="#0d0d0d",
        gridspec_kw={"height_ratios": row_h, "hspace": 0.04},
    )
    fig.patch.set_facecolor("#0d0d0d")
    axes = np.atleast_1d(axes)

    def _draw_band(ax_band, mat, n_steps, sorted_label_idx):
        """Draw the winning-label colour band sorted by peak order."""
        ax_band.set_facecolor("#080808")
        # Use the sorted label indices to decide winner colours
        sorted_mat   = mat[sorted_label_idx, :]
        winner_idx   = np.argmax(sorted_mat, axis=0)
        winner_score = sorted_mat[winner_idx, np.arange(n_steps)]
        seg_start = 0
        for ti in range(1, n_steps + 1):
            end    = (ti == n_steps)
            change = end or (
                winner_idx[ti] != winner_idx[ti - 1] or
                (winner_score[ti] >= min_score) != (winner_score[ti - 1] >= min_score)
            )
            if change:
                li_s  = winner_idx[ti - 1]
                score = winner_score[ti - 1]
                lbl   = sorted_by_peak[li_s]
                col   = label_colors[lbl] if score >= min_score else UNLABELED
                ax_band.barh(0, (ti - seg_start) * stride,
                             left=seg_start * stride,
                             color=col, height=1.0, align="center", linewidth=0)
                seg_start = ti
        ax_band.set_xlim(0, n_steps * stride)
        ax_band.set_ylim(-0.5, 0.5)
        ax_band.set_yticks([])
        ax_band.tick_params(colors="#666", labelsize=7)
        ax_band.spines[:].set_edgecolor("#333")

    ytick_labels = [
        f"{lbl[:28]}  {mean_spec[lbl]:.0%}"
        for lbl in sorted_by_peak
    ]

    for pi, ep in enumerate(sorted(score_matrices.keys())):
        mat     = score_matrices[ep]           # (n_labels, n_steps)  original order
        n_steps = mat.shape[1]
        smat    = mat[peak_order, :]           # reordered by peak time

        ax_raw  = axes[pi * 3]
        ax_norm = axes[pi * 3 + 1]
        ax_band = axes[pi * 3 + 2]

        # Row-normalise: each row / its own max  (clip to avoid /0)
        row_max  = smat.max(axis=1, keepdims=True).clip(min=1e-6)
        smat_n   = smat / row_max

        extent = [0, n_steps * stride, -0.5, n_labels - 0.5]

        # — A: raw heatmap ―――――――――――――――――――――――――――――――――――――
        ax_raw.set_facecolor("#0d0d0d")
        ax_raw.imshow(smat, aspect="auto", interpolation="nearest",
                      origin="lower", cmap="inferno", vmin=0, extent=extent)
        ax_raw.set_yticks(range(n_labels))
        ax_raw.set_yticklabels(ytick_labels, fontsize=6, color="#cccccc")
        ax_raw.set_xticks([])
        ax_raw.tick_params(axis="y", length=0)
        ax_raw.spines[:].set_edgecolor("#333")
        ax_raw.set_title(
            f"Episode {ep}  —  RAW activation  (sorted by temporal peak, "
            f"label shows specificity %)",
            fontsize=7.5, color="#aaaaaa", pad=3, loc="left",
        )

        # — B: row-normalised heatmap ――――――――――――――――――――――――――
        ax_norm.set_facecolor("#0d0d0d")
        ax_norm.imshow(smat_n, aspect="auto", interpolation="nearest",
                       origin="lower", cmap="magma", vmin=0, vmax=1,
                       extent=extent)
        ax_norm.set_yticks(range(n_labels))
        ax_norm.set_yticklabels(ytick_labels, fontsize=6, color="#cccccc")
        ax_norm.set_xticks([])
        ax_norm.tick_params(axis="y", length=0)
        ax_norm.spines[:].set_edgecolor("#333")

        # Coverage with a meaningful threshold: fraction of time the top-scoring
        # label's normalised score exceeds 0.6 (i.e. at least 60% of its own peak)
        winner_norm_score = smat_n.max(axis=0)
        cov_strict = (winner_norm_score >= 0.6).mean() * 100
        ax_norm.set_title(
            f"NORMALISED (each row / its own peak)  —  strict coverage "
            f"(winner ≥ 60% of its peak): {cov_strict:.1f}%",
            fontsize=7.5, color="#aaaaaa", pad=3, loc="left",
        )

        # Confusion count overlay (right Y axis): how many labels ≥ 30% of their peak?
        confusion = (smat_n >= 0.3).sum(axis=0).astype(float)  # (n_steps,)
        ax_conf   = ax_norm.twinx()
        ax_conf.plot(
            np.arange(n_steps) * stride, confusion,
            color="#00e5ff", linewidth=0.8, alpha=0.7, label="# labels active ≥30%",
        )
        ax_conf.set_ylim(0, n_labels)
        ax_conf.set_ylabel("# active labels", fontsize=6, color="#00e5ff")
        ax_conf.tick_params(colors="#00e5ff", labelsize=6)
        ax_conf.spines["right"].set_edgecolor("#00e5ff")

        _draw_band(ax_band, mat, n_steps, peak_order)
        ax_band.set_xlabel("timestep", fontsize=7, color="#666")

    # ── Shared legend ─────────────────────────────────────────────────────
    legend_patches = [
        Patch(color=label_colors[lbl],
              label=f"{lbl[:34]}  (peak {mean_peak[lbl]:.0%}, spec {mean_spec[lbl]:.0%})")
        for lbl in sorted_by_peak
    ]
    legend_patches.append(Patch(color=UNLABELED, label="(unlabeled / below threshold)"))
    fig.legend(
        handles=legend_patches,
        loc="upper right", bbox_to_anchor=(1.22, 0.98),
        fontsize=6.5, framealpha=0.15, labelcolor="white", ncol=1,
    )

    fig.suptitle(
        "Policy Coverage  —  RAW (top) · ROW-NORMALISED (middle) · winning-label band (bottom)\n"
        "Specificity % = fraction of total activation in the top-10% most active frames  "
        "(high = temporally focused, low = fires everywhere)",
        fontsize=9, color="#dddddd", y=1.002,
    )
    plt.tight_layout()

    # ── Console summary ───────────────────────────────────────────────────
    print("\n── Coverage summary ──")
    print(f"  {'Label':<40} {'peak':>6}  {'spec':>6}  {'raw-cov':>8}")
    print(f"  {'-'*40} {'------':>6}  {'------':>6}  {'--------':>8}")
    for lbl in sorted_by_peak:
        # raw coverage: % of ep where this label is the winner above min_score
        raw_wins = []
        for ep, mat in score_matrices.items():
            li   = label_list.index(lbl)
            row  = mat[li]
            is_winner = (np.argmax(mat, axis=0) == li) & (row >= min_score)
            raw_wins.append(is_winner.mean() * 100)
        print(f"  {lbl[:40]:<40} {mean_peak[lbl]:>5.0%}  {mean_spec[lbl]:>5.0%}  "
              f"{np.mean(raw_wins):>6.1f}%w")
    print()

    all_strict = []
    for ep, mat in sorted(score_matrices.items()):
        smat_ep   = mat[peak_order, :]
        row_max   = smat_ep.max(axis=1, keepdims=True).clip(min=1e-6)
        cov       = (smat_ep / row_max).max(axis=0)
        strict    = (cov >= 0.6).mean() * 100
        all_strict.append(strict)
        confusion = ((smat_ep / row_max) >= 0.3).sum(axis=0)
        mean_conf = confusion.mean()
        gaps      = int((cov < 0.6).sum())
        print(f"  Episode {ep}: strict-cov {strict:5.1f}%  |  "
              f"avg simultaneous labels {mean_conf:.1f}  |  gap frames {gaps}")

    print(f"\n  Mean strict coverage: {np.mean(all_strict):.1f}%")
    print("  (strict = winning label must score ≥60%% of its own peak at that timestep)")
    if np.mean(all_strict) < 70:
        print("  ⚠  Below 70% — some phases are not well captured by current labels.")
    else:
        print("  ✓  Good coverage.")

    # Phase-order consistency across episodes
    if len(score_matrices) > 1:
        print("\n── Phase ordering consistency ──")
        ep_peak_orders: list[list[str]] = []
        for ep, mat in sorted(score_matrices.items()):
            ep_peaks = {label_list[li]: float(np.argmax(mat[li])) / mat.shape[1]
                        for li in range(n_labels)}
            ep_sorted = sorted(ep_peaks.items(), key=lambda x: x[1])
            ep_peak_orders.append([l for l, _ in ep_sorted])
        from itertools import combinations
        agreements = []
        for o1, o2 in combinations(ep_peak_orders, 2):
            # Kendall tau-style: count concordant pairs
            rank1 = {l: i for i, l in enumerate(o1)}
            rank2 = {l: i for i, l in enumerate(o2)}
            pairs = list(combinations(label_list, 2))
            conc  = sum(1 for a, b in pairs if
                        (rank1[a] - rank1[b]) * (rank2[a] - rank2[b]) > 0)
            agreements.append(conc / max(len(pairs), 1))
        tau = np.mean(agreements)
        print(f"  Mean pair-ordering agreement: {tau:.2f}  "
              f"({'✓ consistent' if tau > 0.7 else '⚠ inconsistent — labels may not have stable temporal roles'})")

    plt.show()


def run_segment_mode(
    policy,
    zarr_path:   str,
    device,
    ep_idx:      int,
    n_segments:  int,
    auto_labels: dict[int, str],
    batch_size:  int = 32,
    stride:      int = 1,
) -> None:
    """
    Scan a full episode, compute SAE latent vectors for every frame,
    detect breakpoints where the policy's 'thinking' shifts, then
    show one representative 3D point cloud per segment alongside a
    timeline of the change signal.
    """
    z         = zarr.open(zarr_path, mode="r")
    ep_ends   = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s      = int(ep_starts[ep_idx])
    ep_e      = int(ep_ends[ep_idx])
    To        = 2
    usable    = (ep_e - ep_s) - To
    if usable < n_segments:
        print(f"Episode {ep_idx} only has {usable} usable steps — "
              f"cannot split into {n_segments} segments.")
        return

    # ── 1. Fast-scan all frames → latent matrix (T, d_hidden) ────────────
    steps = list(range(0, usable, stride))
    T     = len(steps)
    print(f"\nEpisode {ep_idx}: scanning {T} frames (stride={stride}) …")
    all_lats: list[np.ndarray] = []

    for b_start in range(0, T, batch_size):
        batch_steps = steps[b_start: b_start + batch_size]

        pc_ag_buf  = _stack_ag(z, ep_s, batch_steps, To)
        pc_eih_buf = _stack_eih(z, ep_s, batch_steps, To)
        state_buf  = _stack_state(z, ep_s, batch_steps, To)

        obs_batch = _obs_batch_dict(pc_ag_buf, pc_eih_buf, state_buf, device)
        lat = _fast_sae_latents_batch(policy, obs_batch, device)
        if lat is None:
            print("  No SAE found in policy.")
            return
        all_lats.append(lat)
        end = min(b_start + batch_size, T)
        print(f"  {end}/{T}", end="\r", flush=True)

    lats = np.vstack(all_lats)   # (T, d_hidden)
    print(f"\nDone — latent matrix {lats.shape}")

    # ── 2. Cosine distance between consecutive frames → change signal ─────
    norms = np.linalg.norm(lats, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1e-8, norms)
    lats_n = lats / norms                               # (T, d_hidden) unit vectors
    # dot product of consecutive rows
    dists = 1.0 - (lats_n[:-1] * lats_n[1:]).sum(axis=1)   # (T-1,)

    # Smooth with rolling mean
    window = max(3, T // (n_segments * 4))
    kernel = np.ones(window) / window
    smooth = np.convolve(dists, kernel, mode="same")

    # ── 3. Find n_segments-1 breakpoints ─────────────────────────────────
    n_breaks = n_segments - 1
    min_gap  = max(2, T // (n_segments * 2))
    candidates = np.argsort(smooth)[::-1]
    breaks: list[int] = []
    for idx in candidates:
        if all(abs(idx - b) >= min_gap for b in breaks):
            breaks.append(int(idx))
        if len(breaks) == n_breaks:
            break
    breaks = sorted(breaks)

    seg_starts = [0] + [b + 1 for b in breaks]
    seg_ends   = [b + 1 for b in breaks] + [T]
    print(f"Segment boundaries (frame indices): {list(zip(seg_starts, seg_ends))}")

    # ── 4. Representative frame per segment (highest activation norm) ─────
    rep_frames: list[dict] = []
    for s_start, s_end in zip(seg_starts, seg_ends):
        sub = lats[s_start:s_end]
        local_best = int(np.argmax(np.linalg.norm(sub, axis=1)))
        rep_step = steps[s_start + local_best]

        pc_ag  = _zarr_ag(z, ep_s + rep_step, To)
        pc_eih = _zarr_eih(z, ep_s + rep_step, To)
        state  = _zarr_state(z, ep_s + rep_step, To)

        lat_vec  = lats[s_start + local_best]
        top_ids  = np.argsort(lat_vec)[::-1][:8]
        top_nrns = [(int(i), float(lat_vec[i])) for i in top_ids if lat_vec[i] > 0]

        rep_frames.append(dict(
            seg_idx     = len(rep_frames),
            step        = rep_step,
            s_start     = s_start,
            s_end       = s_end,
            pc_xyz      = pc_ag[0, :, :3],
            pc_rgb      = pc_ag[0, :, 3:].astype(np.float32),
            eef_xyz     = state[0, :3],
            top_neurons = top_nrns,
        ))

    # ── 5. Build figure ───────────────────────────────────────────────────
    COLOURS = plt.cm.tab10(np.linspace(0, 1, n_segments))
    ncols   = min(n_segments, 4)
    nrows   = (n_segments + ncols - 1) // ncols

    fig = plt.figure(
        figsize=(max(13, ncols * 4.4), nrows * 4.4 + 2.8),
        facecolor="#0d0d0d",
    )
    gs = fig.add_gridspec(
        nrows + 1, ncols,
        height_ratios=[1.6] + [4.2] * nrows,
        hspace=0.38, wspace=0.06,
        top=0.93, bottom=0.04, left=0.06, right=0.98,
    )
    fig.suptitle(
        f"Policy thinking stages  —  Episode {ep_idx}  |  {n_segments} segments\n"
        f"[ drag to rotate  |  scroll to zoom ]",
        fontsize=10, color="white", y=0.975,
    )

    # ── Timeline (top row, all columns) ──────────────────────────────────
    ax_t = fig.add_subplot(gs[0, :])
    ax_t.set_facecolor("#111111")

    # Coloured segment bands
    for i, (s_s, s_e) in enumerate(zip(seg_starts, seg_ends)):
        x0 = steps[s_s]
        x1 = steps[min(s_e, T) - 1]
        ax_t.axvspan(x0, x1, alpha=0.22, color=COLOURS[i], lw=0)

    # Change signal
    ax_t.plot(steps[:-1], smooth, color="#ffffff", linewidth=0.9, alpha=0.8, label="change (smooth)")
    ax_t.plot(steps[:-1], dists,  color="#666666", linewidth=0.4, alpha=0.5, label="change (raw)")

    # Breakpoint lines
    for b in breaks:
        ax_t.axvline(steps[b], color="#ff4444", linewidth=1.2, linestyle="--", alpha=0.9)

    # Representative-frame markers + stage labels
    for rf in rep_frames:
        ax_t.axvline(rf["step"], color=COLOURS[rf["seg_idx"]],
                     linewidth=1.5, linestyle=":", alpha=0.9)
        ax_t.text(rf["step"], smooth.max() * 0.92,
                  f"S{rf['seg_idx']}", ha="center", va="top",
                  fontsize=7, color=COLOURS[rf["seg_idx"]], fontweight="bold")

    ax_t.set_xlabel("trajectory step", fontsize=7, color="#888")
    ax_t.set_ylabel("cos-dist\n(thinking change)", fontsize=7, color="#888")
    ax_t.tick_params(labelsize=6, colors="#888")
    ax_t.spines[:].set_color("#333")
    ax_t.legend(fontsize=5, loc="upper right", framealpha=0.2, labelcolor="#aaa")

    # ── 3D point cloud panels ─────────────────────────────────────────────
    all_3d: list = []
    for rf in rep_frames:
        si   = rf["seg_idx"]
        row  = si // ncols + 1
        col  = si %  ncols
        ax3d = fig.add_subplot(gs[row, col], projection="3d")
        all_3d.append(ax3d)

        seg_len = rf["s_end"] - rf["s_start"]
        top5    = "  ".join(f"#{nid}({act:.2f})" for nid, act in rf["top_neurons"][:5])

        # Auto-label hint from the strongest neuron
        hint = ""
        if rf["top_neurons"]:
            raw = auto_labels.get(rf["top_neurons"][0][0], "")
            if raw and raw != "unlabelled":
                hint = raw.split("|")[0].strip()[:24] + "\n"

        title = (f"Stage {si}  ·  step {rf['step']}\n"
                 f"{hint}({seg_len} frames)")

        render_pointcloud_3d(
            ax3d,
            rf["pc_xyz"], rf["pc_rgb"],
            rf["eef_xyz"], np.zeros((1, 3), np.float32),
            title,
            max_points=8192,
        )

        # Top neurons annotation
        ax3d.text2D(0.5, -0.05, top5,
                    transform=ax3d.transAxes,
                    ha="center", va="top",
                    fontsize=4.5, color=(*COLOURS[si][:3], 0.9))

        ax3d.tick_params(labelsize=4)
        ax3d.set_xlabel(""); ax3d.set_ylabel(""); ax3d.set_zlabel("")

    enable_zoom_on_3d_axes(fig, all_3d)
    print("\nWindow open — drag to rotate, scroll to zoom each panel.")
    plt.show()


def run_neuron_mode(
    policy,
    zarr_path:      str,
    device,
    neuron_ids:     list[int],
    auto_labels:    dict[int, str],
    episodes:       list[int] | None = None,
    stride:         int  = 3,
    min_activation: float = 0.1,
    max_frames:     int  = 12,
    batch_size:     int  = 32,
) -> None:
    """
    Find all frames across trajectories where the specified neurons fire,
    then display them as a grid of interactive 3D point clouds.
    """
    z = zarr.open(zarr_path, mode="r")

    id_str = ", ".join(f"#{n}" for n in neuron_ids)
    hints  = []
    for nid in neuron_ids:
        h = auto_labels.get(nid, "")
        if h and h != "unlabelled":
            hints.append(f"#{nid}: {' | '.join(h.split('|')[:2]).strip()}")

    print(f"\nSearching for neuron(s): {id_str}")
    if hints:
        print("  Auto-label hints:")
        for h in hints:
            print(f"    {h}")
    print(f"  min_activation={min_activation}, stride={stride}, max_frames={max_frames}\n")

    hits = scan_for_neurons(
        policy, z, device, neuron_ids, episodes, stride, min_activation,
        max_frames, batch_size=batch_size)

    if not hits:
        print("No frames found where those neurons fire above the threshold.")
        print("Try lowering --min-activation or increasing --stride.")
        return

    print(f"\nFound {len(hits)} matching frames — building viewer …")

    # ── Grid layout ───────────────────────────────────────────────────────
    n     = len(hits)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols

    fig_w = ncols * 4.2
    fig_h = nrows * 4.0 + 1.2   # extra room for title

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#0d0d0d")

    nid_label = " + ".join(f"#{n}" for n in neuron_ids)
    hint_line = "   ".join(hints) if hints else ""
    fig.suptitle(
        f"Frames where neuron(s) {nid_label} fire\n"
        f"{hint_line}\n"
        f"[ drag to rotate  |  scroll to zoom  |  sorted by combined activation ↓ ]",
        fontsize=9, color="white", y=0.99,
        linespacing=1.5,
    )

    all_axes: list = []

    for fi, hit in enumerate(hits):
        row = fi // ncols
        col = fi %  ncols
        ax  = fig.add_subplot(nrows, ncols, fi + 1, projection="3d")
        all_axes.append(ax)

        # Build per-neuron activation string for title
        act_parts = [f"#{nid}={hit['neuron_acts'][nid]:.3f}"
                     for nid in neuron_ids]
        act_str   = "  ".join(act_parts)
        gripper   = "🤏" if hit["gripper"] > 0 else "✋"
        title     = (f"ep{hit['episode']} · s{hit['step']}  {gripper}\n"
                     f"{act_str}")

        render_pointcloud_3d(
            ax,
            hit["pc_xyz"], hit["pc_rgb"],
            hit["eef_xyz"], hit["future_xyz"],
            title,
            max_points=8192,
        )
        # Show top co-firing neuron IDs as small annotation below the 3D axes
        cf_parts = []
        for nid, act in hit.get("cofiring", [])[:6]:
            marker = "*" if nid in neuron_ids else ""
            cf_parts.append(f"{marker}#{nid}({act:.2f})")
        cf_str = "  ".join(cf_parts)
        ax.text2D(0.5, -0.04, cf_str,
                  transform=ax.transAxes,
                  ha="center", va="top",
                  fontsize=4.5, color="#aaaaaa")
        # Smaller tick labels to keep the grid clean
        ax.tick_params(labelsize=4)
        ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")

    enable_zoom_on_3d_axes(fig, all_axes)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    print("\nWindow open — drag to rotate, scroll to zoom each panel.")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Human-label robot states, then compare SAE neuron firing across demos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode",        choices=["label", "compare", "neuron", "segment", "verify", "coverage"], required=True,
                    help="'label' to annotate, 'compare' to analyse consistency, "
                         "'neuron' to find frames where specific neurons fire, "
                         "'segment' to auto-divide a trajectory into thinking stages, "
                         "'verify' to cross-check labeled signatures across all episodes, "
                         "'coverage' to see how well corrected labels explain each episode")
    ap.add_argument("--label-file",  default="labels.json",
                    help="JSON file to read/write labels (default: labels.json)")

    # label mode arguments
    ap.add_argument("--checkpoint",   default="pouring_cereal_sae_finetuned/policy_sae_best.ckpt")
    ap.add_argument("--zarr",         default="/media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr")
    ap.add_argument("--episode",      type=int, default=0)
    ap.add_argument("--n-frames",     type=int, default=10)
    ap.add_argument("--sae-d-hidden", type=int, default=8192)
    ap.add_argument("--sae-k",        type=int, default=32)
    ap.add_argument("--device",       default="cuda")
    ap.add_argument("--seed",         type=int, default=42)
    ap.add_argument("--env-type", type=str, default=None,
                    help="Environment: metaworld, adroit, robosuite. "
                         "Auto-detected from zarr if not specified.")

    # compare mode arguments
    ap.add_argument("--top-n",        type=int, default=20,
                    help="Number of top neurons to show in compare mode")

    # neuron mode arguments
    ap.add_argument("--neurons",       type=int, nargs="+", default=None,
                    help="Neuron ID(s) to search for, e.g. --neurons 7982 1556")
    ap.add_argument("--episodes",      type=int, nargs="+", default=None,
                    help="Episodes to scan (default: all). e.g. --episodes 0 1 2")
    ap.add_argument("--stride",        type=int, default=3,
                    help="Scan every N steps within each episode (default: 3)")
    ap.add_argument("--min-activation", type=float, default=0.1,
                    help="Minimum activation to count as fired (default: 0.1)")
    ap.add_argument("--max-frames",    type=int, default=12,
                    help="Max frames to show in neuron mode grid (default: 12)")
    ap.add_argument("--batch-size",    type=int, default=32,
                    help="Frames per batch during neuron scan (default: 32)")
    ap.add_argument("--n-segments",    type=int, default=6,
                    help="Number of thinking stages to split the trajectory into (default: 6)")
    ap.add_argument("--top-k-neurons",  type=int, default=5,
                    help="Top-K neurons per label to use as signature in verify mode (default: 5)")
    ap.add_argument("--min-score",      type=float, default=0.5,
                    help="Min sum-activation score to count as a match in verify mode (default: 0.5)")
    ap.add_argument("--max-frames-per-label", type=int, default=6,
                    help="Max frames to show per label in verify mode (default: 6)")

    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Detect env type and update module-level zarr key helpers
    global _ENV_CFG
    from env_config import detect_env_from_zarr, get_env_config
    _zarr_for_detect = getattr(args, "zarr", None)
    if _zarr_for_detect:
        env_type = getattr(args, "env_type", None) or detect_env_from_zarr(_zarr_for_detect)
        env_cfg  = get_env_config(env_type)
        _ENV_CFG = env_cfg
        print(f"Env type: {env_type} — {env_cfg.get('description', '')}")
    env_type_arg = getattr(args, "env_type", None)

    auto_labels = load_auto_labels()
    label_file  = pathlib.Path(args.label_file)

    # Choose interactive backend for all modes that open a window
    if args.mode != "compare" or True:   # compare also shows plots now
        for _be in ("TkAgg", "Qt5Agg", "Qt6Agg", "WxAgg", "GTK4Agg"):
            try:
                matplotlib.use(_be); break
            except Exception:
                continue

    if args.mode == "compare":
        run_compare_mode(label_file, auto_labels, top_n=args.top_n)

    elif args.mode == "verify":
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
            env_type=env_type_arg,
        )
        run_verify_mode(
            policy, args.zarr, device,
            label_file          = label_file,
            episodes            = args.episodes,
            stride              = args.stride,
            top_k_neurons       = args.top_k_neurons,
            min_score           = args.min_score,
            max_frames_per_lbl  = args.max_frames_per_label,
            batch_size          = args.batch_size,
        )

    elif args.mode == "coverage":
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
            env_type=env_type_arg,
        )
        run_coverage_mode(
            policy, args.zarr, device,
            label_file      = label_file,
            episodes        = args.episodes,
            stride          = args.stride,
            top_k_neurons   = args.top_k_neurons,
            min_score       = args.min_score,
            batch_size      = args.batch_size,
        )

    elif args.mode == "segment":
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
            env_type=env_type_arg,
        )
        run_segment_mode(
            policy, args.zarr, device,
            ep_idx     = args.episode,
            n_segments = args.n_segments,
            auto_labels= auto_labels,
            batch_size = args.batch_size,
            stride     = args.stride,
        )

    elif args.mode == "neuron":
        if not args.neurons:
            ap.error("--mode neuron requires --neurons <id> [<id> ...]")

        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
            env_type=env_type_arg,
        )
        run_neuron_mode(
            policy, args.zarr, device,
            neuron_ids      = args.neurons,
            auto_labels     = auto_labels,
            episodes        = args.episodes,
            stride          = args.stride,
            min_activation  = args.min_activation,
            max_frames      = args.max_frames,
            batch_size      = args.batch_size,
        )

    else:  # label
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
            env_type=env_type_arg,
        )
        run_label_mode(
            policy, args.zarr, device,
            ep_idx=args.episode,
            n_frames=args.n_frames,
            label_file=label_file,
            auto_labels=auto_labels,
        )


if __name__ == "__main__":
    main()
