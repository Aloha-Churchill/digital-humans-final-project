import bpy
import os
import socket

# Auto-detect data root; override by setting DH_PROJECT_ROOT in the environment.
_env_override = os.environ.get("DH_PROJECT_ROOT", "")
if _env_override:
    _PROJECT_ROOT = _env_override
elif (os.path.exists("/work/courses/digital_human/team5") or
        "student-cluster" in socket.gethostname()):
    _PROJECT_ROOT = "/work/courses/digital_human/team5"
else:
    _PROJECT_ROOT = "/media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551"

mesh_dir = os.path.join(
    _PROJECT_ROOT, "data", "01_tagging", "001_tagging",
    "processed_data", "mesh_cam", "cam01", "rgb"
)
people = ["mesh_aria01.obj", "mesh_aria02.obj", "mesh_aria03.obj", "mesh_aria04.obj"]
colors = [(0.2, 0.6, 1.0), (1.0, 0.4, 0.2), (0.2, 1.0, 0.4), (1.0, 0.9, 0.2)]  # blue, orange, green, yellow

frames = sorted(os.listdir(mesh_dir))

# Clear scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

for frame_i, frame in enumerate(frames):
    blender_frame = frame_i + 1
    for person_i, person_file in enumerate(people):
        path = os.path.join(mesh_dir, frame, person_file)
        if not os.path.exists(path):
            continue

        bpy.ops.import_scene.obj(filepath=path)
        obj = bpy.context.selected_objects[0]
        obj.name = f"{person_file.replace('.obj', '')}_frame{blender_frame}"

        # Assign color
        mat = bpy.data.materials.new(name=obj.name)
        mat.diffuse_color = (*colors[person_i], 1.0)
        obj.data.materials.append(mat)

        # Hide on all other frames, show only on this frame
        bpy.context.scene.frame_set(1)
        obj.hide_viewport = True
        obj.hide_render = True
        obj.keyframe_insert("hide_viewport", frame=1)
        obj.keyframe_insert("hide_render", frame=1)

        obj.hide_viewport = False
        obj.hide_render = False
        obj.keyframe_insert("hide_viewport", frame=blender_frame)
        obj.keyframe_insert("hide_render", frame=blender_frame)

        obj.hide_viewport = True
        obj.hide_render = True
        obj.keyframe_insert("hide_viewport", frame=blender_frame + 1)
        obj.keyframe_insert("hide_render", frame=blender_frame + 1)

# Set timeline range
bpy.context.scene.frame_start = 1
bpy.context.scene.frame_end = len(frames)
bpy.context.scene.frame_set(1)

print(f"Done! Loaded {len(frames)} frames with {len(people)} people each.")
