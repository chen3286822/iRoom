"""Offline Cycles photograph of the example living room. Blender 4.3+."""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.example import example_state

WEB = ROOT / "web"
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.get_devices()
if any(d.type == "OPTIX" for d in prefs.devices):
    prefs.compute_device_type = "OPTIX"
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    scene.cycles.device = "GPU"
scene.cycles.samples = 96
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.sample_clamp_indirect = 6
scene.render.resolution_x, scene.render.resolution_y = 1920, 1200
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 96
scene.render.filepath = str(WEB / "living-cycles.jpg")
scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = bpy.data.worlds.new("Daylight")
scene.world.use_nodes = True
world = scene.world.node_tree
sky = world.nodes.new("ShaderNodeTexEnvironment")
sky.image = bpy.data.images.load(str(WEB / "daylight.hdr"))
world.links.new(sky.outputs[0], world.nodes["Background"].inputs[0])
world.nodes["Background"].inputs[1].default_value = .65


def finish(name, color, texture=None, bump=0, emission=0, metal=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bs = nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*color,1)
    bs.inputs["Roughness"].default_value = .28 if metal else .71
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Emission Color"].default_value = (*color,1)
    bs.inputs["Emission Strength"].default_value = emission
    if texture:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(WEB / texture))
        tex.projection = "BOX"
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        scale.inputs["Scale"].default_value = .45
        links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"],scale.inputs[0])
        links.new(scale.outputs[0],tex.inputs[0])
        links.new(tex.outputs[0],bs.inputs["Base Color"])
    if bump:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 310
        links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"],noise.inputs[0])
        relief = nodes.new("ShaderNodeBump")
        relief.inputs["Distance"].default_value = bump
        links.new(noise.outputs[0],relief.inputs["Height"])
        links.new(relief.outputs[0],bs.inputs["Normal"])
    return mat


wall = finish("Limewash",(.72,.68,.60),bump=.0007)
oak = finish("Oak",(.32,.18,.09),"oakFloor_diff.jpg")
trim = finish("Walnut",(.14,.063,.025))
rug = finish("Wool",(.48,.401,.32),bump=.005)
gold = finish("Bronze",(.55,.305,.109),metal=.88)
dark = finish("Ink",(.028,.033,.036))
shade = finish("Silk",(.95,.595,.285),bump=.001,emission=2.6)


def block(mat,x,z,y,w,d,h,bevel=.004):
    bpy.ops.mesh.primitive_cube_add(location=(x,-z,y))
    ob = bpy.context.object
    ob.dimensions = (w,d,h)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    ob.data.materials.append(mat)
    if bevel:
        mod = ob.modifiers.new("Edge","BEVEL")
        mod.width,mod.segments = bevel,3
        mod.harden_normals = True
    return ob


def fixture(mat,x,z,y,r,h,upper=None):
    bpy.ops.mesh.primitive_cone_add(vertices=96,radius1=r,radius2=upper or r,
                                    depth=h,location=(x,-z,y))
    bpy.context.object.data.materials.append(mat)


def asset(name, xyz, yaw=0, dims=None, scale=1):
    bpy.ops.import_scene.gltf(filepath=str(WEB/(name+".glb")))
    obj = next(o for o in bpy.context.selected_objects if o.type=="MESH")
    # Cycles computes its own occlusion, so bypass vertex AO from the GLB.
    for mat in obj.data.materials:
        if mat.name.split(".")[0] in {"linen","rust","sand","sage"}:
            nodes,links = mat.node_tree.nodes,mat.node_tree.links
            bs = next(n for n in nodes if n.type=="BSDF_PRINCIPLED")
            bs.inputs["Sheen Weight"].default_value = .21
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 245
            links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"],noise.inputs[0])
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Distance"].default_value = .0024
            links.new(noise.outputs[0],bump.inputs["Height"])
            links.new(bump.outputs[0],bs.inputs["Normal"])
        for node in mat.node_tree.nodes:
            if node.type == "VERTEX_COLOR":
                for link in list(node.outputs[0].links):
                    link.to_socket.default_value = (1,1,1,1)
                    mat.node_tree.links.remove(link)
    obj.rotation_mode = "XYZ"
    obj.rotation_euler.z = yaw
    bpy.context.view_layer.update()
    if dims:
        bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
        obj.dimensions = dims
        bpy.context.view_layer.update()
        center = sum((obj.matrix_world @ Vector(v) for v in obj.bound_box),Vector())/8
        obj.location = Vector(xyz)-center
    else:
        obj.scale = (scale,)*3
        obj.location = xyz


def light(pos, target, power, size, color):
    bpy.ops.object.light_add(type="AREA",location=pos)
    ob = bpy.context.object
    ob.rotation_euler = (Vector(target)-ob.location).to_track_quat("-Z","Y").to_euler()
    ob.data.energy,ob.data.size,ob.data.color = power,size,color


rooms = example_state()["rooms"]
for room in rooms:
    a,_,b,_ = room["polygon"]
    x,z = (a["x"]+b["x"])/2,(a["z"]+b["z"])/2
    w,d = b["x"]-a["x"],b["z"]-a["z"]
    block(oak,x,z,-.04,w,d,.08,0)
    block(wall,x,z,2.84,w,d,.08,0)
    for s in room["surfaces"][:4]:
        p = s["pose"]
        rotated = abs(p["yaw"])>.1
        axis,fixed = ("z","x") if rotated else ("x","z")
        def panel(start,end,low,high,mat=wall,depth=.08):
            if end-start<.001 or high-low<.001:
                return
            middle = (start+end)/2
            px,pz = (p["x"],middle) if rotated else (middle,p["z"])
            width,length = (depth,end-start) if rotated else (end-start,depth)
            block(mat,px,pz,(low+high)/2,width,length,high-low,.001)
        edge = a[axis]
        holes = [q for q in room["surfaces"][4:] if abs(q["pose"][fixed]-p[fixed])<.01]
        for q in sorted(holes,key=lambda q:q["pose"][axis]):
            cp,h = q["pose"],q["size"]["height"]
            l,r = [cp[axis]+k*q["size"]["width"]/2 for k in (-1,1)]
            panel(edge,l,0,2.8)
            panel(edge,l,0,.086,wall,.104)
            panel(l,r,0,cp["y"]-h/2)
            panel(l,r,cp["y"]+h/2,2.8)
            for side in (l,r):
                panel(side-.024,side+.024,cp["y"]-h/2,cp["y"]+h/2,trim,.14)
            panel(l-.024,r+.024,cp["y"]+h/2-.025,cp["y"]+h/2+.025,trim,.14)
            if q["id"]=="exLivEntry":
                panel(l,r,0,h,oak)
                for dy in (.17,.946,1.98):
                    block(trim,6.7,9.556,dy,.88,.012,.009)
                block(dark,7.025,9.546,1.01,.046,.046,.22)
            edge = r
        panel(edge,b[axis],0,2.8)
        panel(edge,b[axis],0,.086,wall,.104)
    for f in room["furniture"]:
        p,s = f["pose"],f["size"]
        asset(f["sampleAsset"],(p["x"],-p["z"],p["y"]),f["sampleYaw"]+p["yaw"],
              (s["width"],s["depth"],s["height"]))
    for item in room.get("sampleDecor",[]):
        asset(item["asset"],(item["x"],-item["z"],item["y"]),scale=item["scale"])

block(rug,6.925,7.2,.007,2.4,3,.014)
for side in (-1,1):
    block(trim,6.925+side*1.13,7.2,.014,.006,2.86,.001,0)
    block(trim,6.925,7.2+side*1.43,.014,2.26,.006,.001,0)
block(gold,6.96,9.516,1.01,.145,.07,.023)
fixture(dark,6.17,8.81,.02,.19,.04)
fixture(gold,6.17,8.81,.74,.016,1.48)
fixture(shade,6.17,8.81,1.45,.25,.35,.18)
fixture(gold,6.17,8.81,1.275,.252,.011)
fixture(gold,6.17,8.81,1.625,.181,.011)
for i,mat in enumerate((dark,trim)):
    block(mat,7.43,6.91,.469+i*.039,.26,.31,.038).rotation_euler.z = .07+i*.13
    block(wall,7.43,6.91,.469+i*.039,.261,.305,.028).rotation_euler.z = .07+i*.13
# Framed relief on the wall between the wardrobe and guest room.
block(trim,3.856,8.45,1.54,.027,1.04,.76)
block(wall,3.874,8.45,1.54,.012,.964,.682)
clay = finish("Terracotta",(.39,.118,.046),bump=.001)
pine = finish("Pine",(.032,.11,.086),bump=.001)
for mat,z,y,r in ((clay,8.59,1.64,.151),(pine,8.33,1.48,.187)):
    fixture(mat,3.882,z,y,r,.004)
    bpy.context.object.rotation_euler.y = math.pi/2
block(trim,3.886,8.43,1.417,.005,.645,.018)
light((1.8,-7.95,2.68),(1.5,-8,.1),95,1.6,(1,.91,.77))
bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.data.energy = 3.4
sun.data.angle = .065
sun.data.color = (1,.84,.65)
sun.rotation_euler = Vector((-.11,-1,-.185)).to_track_quat("-Z","Y").to_euler()
light((6.7,-.19,1.68),(6.7,-7,.5),530,2.7,(.87,.94,1))
light((6.7,-6.91,2.69),(6.5,-7,.1),37,1.2,(1,.82,.63))
light((6.17,-8.81,1.22),(6.17,-8.86,0),14,.31,(1,.58,.28))
light((6.17,-8.81,1.68),(6.17,-9.1,2.6),21,.29,(1,.61,.32))
bpy.ops.object.camera_add(location=(8.82,-4.61,1.29))
cam = scene.camera = bpy.context.object
cam.rotation_euler = (Vector((6.54,-7.19,.69))-cam.location).to_track_quat("-Z","Y").to_euler()
cam.data.lens = 27
bpy.ops.render.render(write_still=True)
