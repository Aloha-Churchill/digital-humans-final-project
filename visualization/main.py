"""EgoHumans Viser Visualizer: entry point.

Usage:
    python main.py --data_root /path/to/data [--host 0.0.0.0] [--port 8080]
"""
import argparse
import threading
import time
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root; needed for error_metrics import

from loaders.sequence_scanner import scan_data_root
from loaders.colmap_loader    import load_colmap
from loaders.poses3d_loader   import load_poses3d
from loaders.smpl_loader      import load_smpl
from loaders.smpl_tokenhmr_loader import load_smpl_tokenhmr
from loaders.smpl_track_loader    import load_smpl_track
from loaders.smpl_snapped_loader  import load_smpl_snapped
from loaders.smpl_refined_loader  import load_smpl_refined
from loaders.smpl_ablation_loader import load_smpl_ablation, list_ablation_variants
from loaders.poses2d_loader   import load_poses2d
from loaders.image_loader     import load_image
from visualizer.scene         import create_server
from visualizer.cameras       import render_cameras, remove_cameras
from visualizer.humans        import (render_skeleton, remove_skeleton,
                                      render_smpl_meshes, remove_smpl,
                                      render_tokenhmr_matched, remove_match_lines)
from utils.smpl_utils         import get_smpl_faces
from config                   import BENCHMARK_PICKLE

try:
    from error_metrics.matching import match_reconstructions_to_gt
    _BBOX_MATCHING_AVAILABLE = True
except ImportError:
    _BBOX_MATCHING_AVAILABLE = False


# ---------------------------------------------------------------------------
# LRU-cached frame loaders
# ---------------------------------------------------------------------------

@lru_cache(maxsize=10)
def _cached_poses3d(sub_seq_path: str, frame_id: int, variant: str) -> dict:
    return load_poses3d(sub_seq_path, frame_id, variant)

@lru_cache(maxsize=10)
def _cached_smpl(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl(sub_seq_path, frame_id)

@lru_cache(maxsize=10)
def _cached_smpl_tokenhmr(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl_tokenhmr(sub_seq_path, frame_id)

@lru_cache(maxsize=10)
def _cached_smpl_track(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl_track(sub_seq_path, frame_id)

@lru_cache(maxsize=10)
def _cached_smpl_snapped(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl_snapped(sub_seq_path, frame_id)

@lru_cache(maxsize=10)
def _cached_smpl_refined(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl_refined(sub_seq_path, frame_id)

@lru_cache(maxsize=20)
def _cached_smpl_ablation(sub_seq_path: str, frame_id: int, variant: str) -> dict:
    return load_smpl_ablation(sub_seq_path, frame_id, variant)

@lru_cache(maxsize=4)
def _cached_colmap(colmap_dir: str) -> dict:
    return load_colmap(colmap_dir)

@lru_cache(maxsize=50)
def _cached_bbox_match(sub_seq_path: str, frame_id: int, cam_name: str, bb_pickle: str) -> dict:
    """Returns {gt_id_int: recon_id_int} from bbox+depth matching."""
    return match_reconstructions_to_gt(
        sub_seq_path, frame_id,
        cam_name=cam_name,
        bb_pickle_path=bb_pickle,
    )


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

KEY_FRAMES_20 = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300,
                 330, 360, 390, 420, 450, 480, 510, 540, 570, 600]


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.dirty = True
        self.rendering = False

        self.big_seq    : str = ""
        self.sub_seq    : str = ""
        self.frame_idx  : int = 0
        self.playing    : bool = False
        self.key_frames_only : bool = False

        self.show_ego_cams    : bool = True
        self.show_exo_cams    : bool = True
        self.solo_cam01       : bool = False
        self.show_skeleton    : bool = True
        self.show_refine      : bool = False
        self.show_smpl        : bool = False
        self.show_tokenhmr    : bool = False
        self.show_track       : bool = False
        self.show_snapped     : bool = False
        self.show_refined     : bool = False
        self.show_images      : bool = False
        self.show_poses2d     : bool = False
        self.show_ablation    : bool = False
        self.active_ablation  : str  = ""

        self.point_size      : float = 0.005
        self.line_width      : float = 2.0
        self.mesh_opacity    : float = 0.7
        self.frustum_scale   : float = 0.3
        self.active_cam      : str = ""

        self.bb_pickle       : str = ""
        self.match_cam       : str = "cam01"

        self.index           : dict = {}
        self.data_root       : Path = Path(".")
        self.smpl_faces      : np.ndarray | None = None

    def current_frames(self) -> list[int]:
        all_frames = self.index.get(self.big_seq, {}).get(self.sub_seq, {}).get("frames", [])
        if self.key_frames_only:
            frame_set = set(all_frames)
            return [f for f in KEY_FRAMES_20 if f in frame_set]
        return all_frames

    def current_sub_info(self) -> dict:
        return self.index.get(self.big_seq, {}).get(self.sub_seq, {})

    def current_frame_id(self) -> int | None:
        frames = self.current_frames()
        if not frames:
            return None
        return frames[min(self.frame_idx, len(frames) - 1)]


# ---------------------------------------------------------------------------
# Scene rebuild
# ---------------------------------------------------------------------------

def rebuild_scene(server, state: AppState):
    sub_info  = state.current_sub_info()
    frame_id  = state.current_frame_id()
    if frame_id is None:
        return

    sub_seq_path = str(state.data_root / state.big_seq / state.sub_seq)

    with server.atomic():
        # --- Camera frustums ---
        remove_cameras(server)  # always clear first so stale poses from other frames don't linger
        show_any_cam = (state.show_ego_cams or state.show_exo_cams) or state.solo_cam01
        if show_any_cam and sub_info.get("has_colmap"):
            colmap_dir = sub_info.get("colmap_dir")
            if colmap_dir:
                colmap_data = _cached_colmap(colmap_dir)
                render_cameras(
                    server, colmap_data,
                    show_ego=state.show_ego_cams and not state.solo_cam01,
                    show_exo=state.show_exo_cams and not state.solo_cam01,
                    solo_cam=("cam01" if state.solo_cam01 else None),
                    show_images=state.show_images,
                    frustum_scale=state.frustum_scale,
                    sub_seq_path=sub_seq_path,
                    frame_id=frame_id,
                    image_loader_fn=load_image if state.show_images else None,
                )

        # --- 3D skeleton ---
        if state.show_skeleton and sub_info.get("has_poses3d"):
            poses = _cached_poses3d(sub_seq_path, frame_id, "poses3d")
            if poses:
                render_skeleton(server, poses, prefix="/skeleton",
                                point_size=state.point_size * 4,
                                line_width=state.line_width)
            else:
                remove_skeleton(server, "/skeleton")
        else:
            remove_skeleton(server, "/skeleton")

        # --- Refined skeleton ---
        if state.show_refine and sub_info.get("has_refine"):
            poses_r = _cached_poses3d(sub_seq_path, frame_id, "refine_poses3d")
            if poses_r:
                render_skeleton(server, poses_r, prefix="/skeleton_refine",
                                point_size=state.point_size * 4,
                                line_width=state.line_width,
                                alpha=0.5)
            else:
                remove_skeleton(server, "/skeleton_refine")
        else:
            remove_skeleton(server, "/skeleton_refine")

        # --- SMPL meshes ---
        if state.show_smpl and sub_info.get("has_smpl"):
            smpl_data = _cached_smpl(sub_seq_path, frame_id)
            faces = state.smpl_faces
            remove_smpl(server)
            if smpl_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, smpl_data, faces, opacity=state.mesh_opacity,
                                   mycolor=(1.0, 1.0, 1.0))
        else:
            remove_smpl(server)

        # --- TokenHMR meshes ---
        remove_smpl(server, prefix="/tokenhmr")
        remove_match_lines(server)
        if state.show_tokenhmr:
            tkhmr_data = _cached_smpl_tokenhmr(sub_seq_path, frame_id)
            faces = state.smpl_faces
            if tkhmr_data and faces is not None and len(faces) > 0:
                if state.show_smpl and sub_info.get("has_smpl"):
                    smpl_data = _cached_smpl(sub_seq_path, frame_id)
                    if smpl_data:
                        # Prefer bbox+depth matching when a detections pkl is provided
                        pairs = None
                        if state.bb_pickle and _BBOX_MATCHING_AVAILABLE:
                            try:
                                mapping = _cached_bbox_match(
                                    sub_seq_path, frame_id,
                                    state.match_cam, state.bb_pickle,
                                )
                                pairs = [(f"aria{gid:02d}", f"person_{rid}", 0.0)
                                         for gid, rid in mapping.items()]
                            except Exception as exc:
                                print(f"[bbox match frame {frame_id}] {exc}. Using centroid fallback.")
                        render_tokenhmr_matched(
                            server, smpl_data, tkhmr_data, faces,
                            opacity=state.mesh_opacity, pairs=pairs,
                        )
                    else:
                        render_smpl_meshes(server, tkhmr_data, faces,
                                           prefix="/tokenhmr", opacity=state.mesh_opacity)
                else:
                    render_smpl_meshes(server, tkhmr_data, faces,
                                       prefix="/tokenhmr", opacity=state.mesh_opacity)

        # --- TokenHMR Track meshes (track.py, stable IDs, teal) ---
        remove_smpl(server, prefix="/tokenhmr_track")
        if state.show_track:
            track_data = _cached_smpl_track(sub_seq_path, frame_id)
            faces = state.smpl_faces
            if track_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, track_data, faces,
                                   prefix="/tokenhmr_track",
                                   opacity=state.mesh_opacity,
                                   mycolor=(0.2, 0.8, 0.8))   # teal

        # --- Snapped mesh (head-rig only, yellow) ---
        remove_smpl(server, prefix="/smpl_snapped")
        if state.show_snapped:
            snapped_data = _cached_smpl_snapped(sub_seq_path, frame_id)
            faces = state.smpl_faces
            if snapped_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, snapped_data, faces,
                                   prefix="/smpl_snapped",
                                   opacity=state.mesh_opacity,
                                   mycolor=(0.95, 0.8, 0.1))  # yellow

        # --- Refined mesh (snap + optimisation, green) ---
        remove_smpl(server, prefix="/smpl_refined")
        if state.show_refined:
            refined_data = _cached_smpl_refined(sub_seq_path, frame_id)
            faces = state.smpl_faces
            if refined_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, refined_data, faces,
                                   prefix="/smpl_refined",
                                   opacity=state.mesh_opacity,
                                   mycolor=(0.2, 0.9, 0.3))   # green

        # --- Ablation mesh (purple, user-selected variant) ---
        remove_smpl(server, prefix="/smpl_ablation")
        if state.show_ablation and state.active_ablation:
            ablation_data = _cached_smpl_ablation(sub_seq_path, frame_id, state.active_ablation)
            faces = state.smpl_faces
            if ablation_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, ablation_data, faces,
                                   prefix="/smpl_ablation",
                                   opacity=state.mesh_opacity,
                                   mycolor=(0.7, 0.3, 0.9))  # purple

        # --- 2D keypoint overlay ---
        if state.show_poses2d and state.active_cam:
            img = load_image(sub_seq_path, state.active_cam, frame_id)
            if img is not None:
                from visualizer.images import render_poses2d_overlay
                poses2d = load_poses2d(sub_seq_path, state.active_cam, frame_id)
                render_poses2d_overlay(server, img, poses2d, state.active_cam)


# ---------------------------------------------------------------------------
# Playback thread
# ---------------------------------------------------------------------------

def playback_loop(server, state: AppState, gui_frame_ref: list):
    while True:
        time.sleep(0.2)
        if not state.playing or state.rendering:
            continue
        frames = state.current_frames()
        if not frames:
            continue
        with state.lock:
            state.frame_idx = (state.frame_idx + 1) % len(frames)
            state.dirty = True
        if gui_frame_ref:
            try:
                gui_frame_ref[0].value = state.frame_idx
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EgoHumans Viser Visualizer")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--bb_pickle",
                        default=BENCHMARK_PICKLE,
                        help="Path to detections_exo.pkl for bbox+depth GT↔TokenHMR matching")
    parser.add_argument("--match_cam", default="cam01",
                        help="Camera name used for bbox matching (default: cam01)")
    args = parser.parse_args()

    print("Scanning data root …")
    index = scan_data_root(args.data_root, use_cache=not args.no_cache)
    print(f"Found sequences: { {b: list(subs.keys()) for b, subs in index.items()} }")

    state = AppState()
    state.index      = index
    state.data_root  = Path(args.data_root)
    state.bb_pickle  = args.bb_pickle
    state.match_cam  = args.match_cam

    # Build flat sequence list: "big / sub" entries, stable sorted order.
    seq_pairs = [
        (big, sub)
        for big in sorted(index.keys())
        for sub in sorted(index[big].keys())
    ]
    seq_labels = [f"{big} / {sub}" for big, sub in seq_pairs]

    if seq_pairs:
        state.big_seq, state.sub_seq = seq_pairs[0]
        all_cams = index[state.big_seq][state.sub_seq].get("poses2d_cams", [])
        if all_cams:
            state.active_cam = all_cams[0]

    print("Loading SMPL face topology …")
    state.smpl_faces = get_smpl_faces()
    if len(state.smpl_faces) == 0:
        print("  WARNING: Could not load SMPL faces. Mesh rendering disabled.")

    server = create_server(host=args.host, port=args.port)
    print(f"Viser server running at http://localhost:{args.port}")

    # -----------------------------------------------------------------------
    # Build GUI
    # -----------------------------------------------------------------------
    with server.gui.add_folder("Sequence"):
        gui_seq = server.gui.add_dropdown(
            "Sequence", options=seq_labels or [""],
            initial_value=seq_labels[0] if seq_labels else "")

    n_frames_init = len(state.current_frames())
    with server.gui.add_folder("Frame"):
        gui_key_frames = server.gui.add_checkbox("Key frames only (20)", initial_value=False)
        gui_frame = server.gui.add_slider(
            "Frame index", min=0, max=max(n_frames_init - 1, 0),
            step=1, initial_value=0)
        gui_play = server.gui.add_button("▶ Play / ⏸ Pause")

    with server.gui.add_folder("Layers"):
        gui_ego    = server.gui.add_checkbox("Camera frustums (ego)",   initial_value=True)
        gui_exo    = server.gui.add_checkbox("Camera frustums (exo)",   initial_value=True)
        gui_solo_cam01 = server.gui.add_checkbox("Solo cam01 only (TokenHMR cam)", initial_value=False)
        gui_skel   = server.gui.add_checkbox("3D skeleton",             initial_value=True)
        gui_refine = server.gui.add_checkbox("Refined skeleton",        initial_value=False)
        gui_smpl   = server.gui.add_checkbox("Ground Truth (EgoHumans)", initial_value=False)
        gui_tokenhmr = server.gui.add_checkbox("TokenHMR mesh (demo)",   initial_value=False)
        gui_track    = server.gui.add_checkbox("TokenHMR mesh (track)", initial_value=False)
        gui_snapped  = server.gui.add_checkbox("Snapped mesh (head-rig only)", initial_value=False)
        gui_refined  = server.gui.add_checkbox("Refined mesh (snap + optim)",  initial_value=False)
        gui_imgs   = server.gui.add_checkbox("Camera images",          initial_value=False)
        gui_p2d    = server.gui.add_checkbox("2D keypoints overlay",   initial_value=False)

    # Ablation variants panel (separate folder so it stays tidy)
    _init_variants = list_ablation_variants(
        state.data_root / state.big_seq / state.sub_seq
    ) if state.big_seq and state.sub_seq else []
    with server.gui.add_folder("Ablation Variants"):
        gui_ablation_toggle = server.gui.add_checkbox(
            "Show ablation mesh (purple)", initial_value=False)
        gui_ablation_select = server.gui.add_dropdown(
            "Variant",
            options=_init_variants or ["(none)"],
            initial_value=_init_variants[0] if _init_variants else "(none)",
        )
    if _init_variants:
        state.active_ablation = _init_variants[0]

    all_p2d_cams = state.current_sub_info().get("poses2d_cams", [""])
    with server.gui.add_folder("Appearance"):
        gui_ptsize  = server.gui.add_slider("Skeleton joint size", min=0.001, max=0.05,  step=0.001, initial_value=0.005)
        gui_lw      = server.gui.add_slider("Skeleton line width", min=1,     max=5,     step=0.5,   initial_value=2.0)
        gui_opacity = server.gui.add_slider("Mesh opacity",        min=0.0,   max=1.0,   step=0.05,  initial_value=0.7)
        gui_fscale  = server.gui.add_slider("Frustum scale",       min=0.05,  max=1.0,   step=0.05,  initial_value=0.3)
        gui_camsel  = server.gui.add_dropdown(
            "Active camera (2D)", options=all_p2d_cams or [""],
            initial_value=state.active_cam or "")

    # Keep a mutable reference so the playback thread can update the slider
    gui_frame_ref = [gui_frame]

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------
    def mark_dirty():
        state.dirty = True

    def _apply_seq(label: str):
        """Parse a 'big / sub' label and update all dependent state."""
        parts = label.split(" / ", 1)
        if len(parts) != 2:
            return
        big, sub = parts
        state.big_seq, state.sub_seq = big, sub
        state.frame_idx = 0
        gui_frame.value = 0
        cams = index.get(big, {}).get(sub, {}).get("poses2d_cams", [""])
        gui_camsel.options = cams or [""]
        if cams:
            gui_camsel.value = cams[0]
            state.active_cam = cams[0]
        # Refresh ablation variant list for the newly selected sub-sequence
        variants = list_ablation_variants(state.data_root / big / sub)
        gui_ablation_select.options = variants or ["(none)"]
        if variants:
            gui_ablation_select.value = variants[0]
            state.active_ablation = variants[0]
        else:
            state.active_ablation = ""

    # -----------------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------------
    @gui_seq.on_update
    def _on_seq(e):
        with state.lock:
            _apply_seq(e.target.value)
        mark_dirty()

    @gui_key_frames.on_update
    def _on_key_frames(e):
        state.key_frames_only = e.target.value
        state.frame_idx = 0
        frames = state.current_frames()
        gui_frame.max = max(len(frames) - 1, 0)
        gui_frame.value = 0
        mark_dirty()

    @gui_frame.on_update
    def _on_frame(e):
        frames = state.current_frames()
        idx = int(e.target.value)
        if frames:
            idx = min(idx, len(frames) - 1)
        state.frame_idx = idx
        mark_dirty()

    @gui_play.on_click
    def _on_play(_):
        state.playing = not state.playing

    @gui_ego.on_update
    def _(e): state.show_ego_cams = e.target.value; mark_dirty()
    @gui_exo.on_update
    def _(e): state.show_exo_cams = e.target.value; mark_dirty()
    @gui_solo_cam01.on_update
    def _(e): state.solo_cam01 = e.target.value; mark_dirty()
    @gui_skel.on_update
    def _(e): state.show_skeleton = e.target.value; mark_dirty()
    @gui_refine.on_update
    def _(e): state.show_refine = e.target.value; mark_dirty()
    @gui_smpl.on_update
    def _(e): state.show_smpl = e.target.value; mark_dirty()
    @gui_tokenhmr.on_update
    def _(e): state.show_tokenhmr = e.target.value; mark_dirty()
    @gui_track.on_update
    def _(e): state.show_track = e.target.value; mark_dirty()
    @gui_snapped.on_update
    def _(e): state.show_snapped = e.target.value; mark_dirty()
    @gui_refined.on_update
    def _(e): state.show_refined = e.target.value; mark_dirty()
    @gui_imgs.on_update
    def _(e): state.show_images = e.target.value; mark_dirty()
    @gui_p2d.on_update
    def _(e): state.show_poses2d = e.target.value; mark_dirty()
    @gui_ptsize.on_update
    def _(e): state.point_size = e.target.value; mark_dirty()
    @gui_lw.on_update
    def _(e): state.line_width = e.target.value; mark_dirty()
    @gui_opacity.on_update
    def _(e): state.mesh_opacity = e.target.value; mark_dirty()
    @gui_fscale.on_update
    def _(e): state.frustum_scale = e.target.value; mark_dirty()
    @gui_camsel.on_update
    def _(e): state.active_cam = e.target.value; mark_dirty()
    @gui_ablation_toggle.on_update
    def _(e): state.show_ablation = e.target.value; mark_dirty()
    @gui_ablation_select.on_update
    def _(e):
        v = e.target.value
        state.active_ablation = v if v != "(none)" else ""
        mark_dirty()

    # -----------------------------------------------------------------------
    # Start playback thread
    # -----------------------------------------------------------------------
    t = threading.Thread(target=playback_loop, args=(server, state, gui_frame_ref), daemon=True)
    t.start()

    # -----------------------------------------------------------------------
    # Main render loop
    # -----------------------------------------------------------------------
    print("Ready. Open your browser at http://localhost:{}".format(args.port))
    try:
        rebuild_scene(server, state)
    except Exception as exc:
        print(f"[initial render] {exc}")
    state.dirty = False

    while True:
        time.sleep(0.05)
        if state.dirty:
            state.dirty = False
            state.rendering = True
            try:
                rebuild_scene(server, state)
            except Exception as exc:
                print(f"[render] {exc}")
            finally:
                state.rendering = False


if __name__ == "__main__":
    main()