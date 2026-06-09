# ─── Patch for visualization/main.py ────────────────────────────────────────
# Add these 3 small changes to main.py to get a "TokenHMR mesh" checkbox.
# Each section shows the EXISTING line(s) and what to add/replace.

# ── 1. Add loader import (near line 20, after the existing smpl import) ──────

# EXISTING:
from loaders.smpl_loader import load_smpl

# ADD AFTER:
from loaders.smpl_tokenhmr_loader import load_smpl_tokenhmr


# ── 2. Add cached loader function (near line 39, after _cached_smpl) ─────────

# EXISTING:
@lru_cache(maxsize=10)
def _cached_smpl(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl(sub_seq_path, frame_id)

# ADD AFTER:
@lru_cache(maxsize=10)
def _cached_smpl_tokenhmr(sub_seq_path: str, frame_id: int) -> dict:
    return load_smpl_tokenhmr(sub_seq_path, frame_id)


# ── 3. Add state flag (near line 66, after show_smpl) ────────────────────────

# EXISTING:
        self.show_smpl        : bool = False

# ADD AFTER:
        self.show_tokenhmr    : bool = False


# ── 4. Add render call (near line 159, after the show_smpl render block) ─────

# EXISTING block:
        if state.show_smpl and sub_info.get("has_smpl"):
            smpl_data = _cached_smpl(sub_seq_path, frame_id)
            faces = state.smpl_faces
            if smpl_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, smpl_data, faces, opacity=state.mesh_opacity)
            else:
                remove_smpl(server)
        else:
            remove_smpl(server)

# ADD AFTER:
        if state.show_tokenhmr:
            tkhmr_data = _cached_smpl_tokenhmr(sub_seq_path, frame_id)
            faces = state.smpl_faces
            if tkhmr_data and faces is not None and len(faces) > 0:
                render_smpl_meshes(server, tkhmr_data, faces,
                                   prefix="/tokenhmr", opacity=state.mesh_opacity)
            else:
                remove_smpl(server, prefix="/tokenhmr")
        else:
            remove_smpl(server, prefix="/tokenhmr")


# ── 5. Add GUI checkbox (near line 263, after gui_smpl) ──────────────────────

# EXISTING:
        gui_smpl   = server.gui.add_checkbox("SMPL mesh",     initial_value=False)

# ADD AFTER:
        gui_tokenhmr = server.gui.add_checkbox("TokenHMR mesh", initial_value=False)


# ── 6. Add checkbox handler (near line 345, after the @gui_smpl handler) ─────

# EXISTING:
    @gui_smpl.on_update
    def _(e): state.show_smpl = e.target.value; mark_dirty()

# ADD AFTER:
    @gui_tokenhmr.on_update
    def _(e): state.show_tokenhmr = e.target.value; mark_dirty()
