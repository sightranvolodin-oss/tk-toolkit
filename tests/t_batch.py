# Batch railing → cards: one mesh holding two separate straight railings (bars and rails are
# loose parts), plus a stray box. Expect two runs → cards of one type; the box stays as geometry.
import os, sys, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy, bmesh, numpy as np
from mathutils import Matrix, Vector
import tk_toolkit as TK
TK.register()
from tk_toolkit import cards as K, runs as R
for o in list(bpy.data.objects): bpy.data.objects.remove(o)

bm = bmesh.new()
def tube(a, b, r=0.02):
    a, b = Vector(a), Vector(b); d = b - a
    m = Matrix.Translation((a + b) / 2) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=r, radius2=r, depth=d.length, matrix=m)
def railing(x0, y, L, step=0.15):
    tube((x0, y, 1.0), (x0 + L, y, 1.0), 0.03)
    tube((x0, y, 0.1), (x0 + L, y, 0.1))
    n = int(L / step)
    for i in range(n + 1):
        tube((x0 + i * step, y, 0.1), (x0 + i * step, y, 1.0), 0.012)
railing(0, 0, 6.0)
railing(0, 3, 4.5)
bmesh.ops.create_cube(bm, size=0.5, matrix=Matrix.Translation((10, 10, 0.25)))
me = bpy.data.meshes.new("Complex"); bm.to_mesh(me); bm.free()
mat = bpy.data.materials.new("Metal"); mat.use_nodes = True; me.materials.append(mat)
ob = bpy.data.objects.new("Complex", me); bpy.context.scene.collection.objects.link(ob)

lab, nparts = R.mesh_loose_parts(me)
print("loose parts", nparts)
assert nparts == 77, nparts  # 2 rails + 41 bars, 2 rails + 31 bars, 1 box

for x in bpy.data.objects: x.select_set(False)
ob.select_set(True); bpy.context.view_layer.objects.active = ob
s = bpy.context.scene.tk_card; s.model_type = "VPM"; s.density_min, s.density_max = K.TYPE_DEFAULTS["VPM"]
s.tile_size = "2048"; s.save_files = False
r = bpy.ops.tk.card_batch(min_length=1.0)
print("batch", r, K._last_batch)
assert r == {"FINISHED"}
b = K._last_batch
assert b["runs"] == 2, b
assert b["cards"] == 2, b
assert len(b["types"]) == 1, b["types"]
names = {o.name for o in bpy.data.objects}
print(sorted(names))
cards = [o for o in bpy.data.objects if o.name.endswith("_карточки")]
rest = [o for o in bpy.data.objects if o.name.endswith("_остаток")]
assert len(cards) == 1 and len(rest) == 1
assert len(cards[0].data.polygons) < 200
assert len(rest[0].data.polygons) == 6, len(rest[0].data.polygons)
img = cards[0].data.materials[0].node_tree.nodes
assert any(n.bl_idname == "ShaderNodeTexImage" and n.image for n in img)
xs = [v.co.x for v in cards[0].data.vertices]
print("card x range", min(xs), max(xs))
assert min(xs) > -0.2 and max(xs) < 6.2

# ---- НПМ: no repeats, every run baked whole, all UVs inside the chosen quarter
for o in list(bpy.data.objects):
    if o is not ob: bpy.data.objects.remove(o)
ob.hide_set(False); ob.hide_render = False
for x in bpy.data.objects: x.select_set(False)
ob.select_set(True); bpy.context.view_layer.objects.active = ob
s.model_type = "NPM"; s.density_min, s.density_max = K.TYPE_DEFAULTS["NPM"]; s.quadrant = "RB"; s.atlas_name = "Far"
r = bpy.ops.tk.card_batch(min_length=1.0)
print("npm batch", r, K._last_batch)
assert r == {"FINISHED"} and K._last_batch["cards"] == 2, K._last_batch
card = next(o for o in bpy.data.objects if o.name.endswith("_карточки"))
uv = np.array([d.uv[:] for d in card.data.uv_layers[0].data])
print("npm uv", uv.min(0), uv.max(0))
assert uv[:, 0].min() >= 0.5 and uv[:, 0].max() <= 1.0 and uv[:, 1].min() >= 0.0 and uv[:, 1].max() <= 0.5
assert card.data.materials[0].name.startswith("Far")
a = K.M.image_array(bpy.data.images["Far_Opacity"])[..., 0]
h = a.shape[0] // 2
print("opacity per quarter LB/RB/LT/RT", a[:h, :h].mean(), a[:h, h:].mean(), a[h:, :h].mean(), a[h:, h:].mean())
assert a[:h, h:].mean() > 0.001 and a[:h, :h].max() == 0 and a[h:].max() == 0


# A wide rail with bars along its outer edge used to produce two coincident cards.
# The freestanding parallel row and the rail on the next floor must remain separate.
bm = bmesh.new()
def box(center, size):
    transform = Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=transform)

for floor in (0.0, 3.0):
    box((1.5, 0.0, floor + 1.0), (3.0, 0.8, 0.06))
    for i in range(13):
        box((i * 0.25, 0.4, floor + 0.5), (0.03, 0.03, 1.0))
for i in range(13):
    box((i * 0.25, 0.7, 0.5), (0.03, 0.03, 1.0))
probe = bpy.data.meshes.new("OffsetPosts")
bm.to_mesh(probe)
bm.free()
vertices = np.array([tuple(v.co) for v in probe.vertices])
_, parts, lines, runs, loose = R.analyse_mesh(vertices, probe)
assert not loose
assert sorted(len(run["parts"]) for run in runs if run["parts"]) == [13, 14, 14]
assert all(-1 <= run["line"] < len(lines) for run in runs)
