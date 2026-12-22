"""Blender 4.3. Run in the source asset directory with -- <output directory>."""
import bpy
import math
import os
import random
import sys
from mathutils import Matrix

out = sys.argv[-1]
pi = math.pi
rng = random.Random(7)
palette = {
    "oak": ("ffffff", .46, 0), "white": ("f3eee4", .32, 0),
    "porcelain": ("fbfaf6", .16, 0), "slate": ("383c3e", .36, .12),
    "brass": ("c19b63", .23, .84), "steel": ("bbbbba", .28, .83),
    "glass": ("171d24", .09, .4), "linen": ("e4dace", .93, 0),
    "sage": ("788881", .86, 0), "ink": ("232224", .63, 0),
    "rust": ("ad6245", .8, 0), "sand": ("c7ab86", .78, 0)
}


def material(name):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    color, rough, metal = palette[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = [pow(v/255, 2.2) for v in bytes.fromhex(color)]+[1]
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if name == "oak":
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.abspath("oak.jpg"))
        tree.links.new(tex.outputs[0], bs.inputs["Base Color"])
    if name in ("linen", "sage", "sand", "rust"):
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.abspath("weave.jpg"), check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        normal = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(tex.outputs[0], normal.inputs["Color"])
        tree.links.new(normal.outputs[0], bs.inputs["Normal"])
    return mat


# X width, Y depth (front is negative), Z elevation. Dimensions in metres.
def part(mat, xyz, size, radius=.008, shape="box", tilt=(0, 0, 0)):
    if shape == "oval":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20)
    elif shape == "disc":
        bpy.ops.mesh.primitive_cylinder_add(vertices=40)
    elif shape == "ring":
        bpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=.078, minor_segments=10)
    else:
        bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if shape in ("box", "disc"):
        bevel = obj.modifiers.new("Fillet", "BEVEL")
        bevel.width = radius
        bevel.segments = 5 if radius > .025 else 2
        bevel.harden_normals = True
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    else:
        bpy.ops.object.shade_smooth()
    if mat == "oak":
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.cube_project(cube_size=1.5)
        bpy.ops.object.mode_set(mode="OBJECT")
    obj.location = xyz
    obj.rotation_euler = tilt
    obj.data.materials.append(material(mat))
    return obj


def cabinet(w, d, h, cols, rows, finish="white"):
    part("slate", (0, 0, .05), (w-.1, d-.09, .1))
    part("oak", (0, .01, h/2+.03), (w, d-.03, h-.1))
    part("oak", (0, 0, h-.02), (w+.012, d+.02, .04))
    dx, dz = w/cols, (h-.14)/rows
    for i in range(cols):
        for j in range(rows):
            x, z = (i+.5)*dx-w/2, .09+(j+.5)*dz
            part(finish, (x, -d/2, z), (dx-.009, .028, dz-.009), .004)
            vertical = dz > 1
            part("brass", (x, -d/2-.027, z if vertical else z+dz*.27),
                 (.015, .032, .26) if vertical else (.132, .032, .014))


def cushion(name, x, tilt):
    # Two quilted panels sharing the pinched perimeter.
    n = 28
    verts, faces, uv = [], [], []
    for side in (1, -1):
        offset = len(verts)
        for i in range(n+1):
            for j in range(n+1):
                u, v = 2*i/n-1, 2*j/n-1
                loft = max(0, (1-u*u)*(1-v*v))**.46
                crease = .007*math.sin(28*u+v)*v**6 + .005*math.cos(33*v-u)*u**6
                verts.append((x+.166*u*(1+.08*v*v), .104+.04*v+side*(.105+crease)*loft,
                              .514+.167*v*(1+.06*u*u)+tilt*u+.007*math.cos(6*u)*v**6))
                uv.append((u*.5+.5, v*.5+.5))
                if i and j:
                    a = offset+i*(n+1)+j
                    face = (a-n-2, a-n-1, a, a-1)
                    faces.append(face if side==1 else face[::-1])
    mesh = bpy.data.meshes.new("Cushion")
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new()
    for loop in mesh.loops:
        layer.data[loop.index].uv = uv[loop.vertex_index]
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new("Cushion", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material(name))


def basin(finish, x0, y0, z0, w, d, h):
    # Continuous porcelain shell from the base, over the rim and into the bowl.
    profile = [(.70,0),(.74,.02),(.79,.08),(.99,.53),(1,.56),(.99,.58),
               (.94,.58),(.92,.56),(.76,.18),(.70,.13),(.61,.11)]
    points, faces = [], []
    for r,z in profile:
        for i in range(64):
            angle = i*pi/32
            points.append((x0+w*r*math.cos(angle), y0+d*r*math.sin(angle), z0+h*z/.58))
    for j in range(len(profile)-1):
        for i in range(64):
            a, b = 64*j+i, 64*j+(i+1)%64
            faces.append((a,b,b+64,a+64))
    faces.extend([tuple(reversed(range(64))), tuple(range(len(points)-64, len(points)))])
    mesh = bpy.data.meshes.new("Bath")
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new("Shell", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material(finish))
    for poly in mesh.polygons:
        poly.use_smooth = len(poly.vertices)==4


def custom(name):
    front = (pi/2, 0, 0)
    if name == "bed":
        part("slate", (0, 0, .09), (1.48, 1.86, .18))
        part("oak", (0, 0, .19), (1.7, 2, .16), .05)
        part("white", (0, 0, .35), (1.67, 1.97, .23), .09)
        part("sage", (0, .98, .42), (1.71, .1, .68), .049)
        for i in (-1, 1):
            part("linen", (i*.405, .65, .53), (.79, .51, .21), .102, tilt=(.12, 0, i*.07))
            part("sand", (i*.39, .49, .60), (.58, .36, .18), .085, tilt=(.4, 0, i*.1))
        part("linen", (0, -.30, .45), (1.77, 1.52, .24), .119)
        part("linen", (0, .265, .555), (1.78, .32, .10), .049)
        part("sage", (0, -.72, .555), (1.79, .55, .09), .044)
        for i in range(5):
            part("sand", (0, -.94+i*.023, .6), (1.73, .009, .004))
    elif name == "desk":
        part("oak", (0, 0, .72), (1.55, .72, .06), .016)
        for i in (-1, 1):
            for j in (-1, 1):
                part("slate", (i*.69, j*.27, .35), (.04, .04, .70))
            part("slate", (i*.69, 0, .035), (.04, .57, .04))
        part("oak", (.4, 0, .615), (.5, .64, .15))
        part("brass", (.4, -.34, .62), (.14, .035, .016))
    elif name == "office":
        part("steel", (0, 0, .28), (.07, .07, .4), shape="disc")
        for i in range(5):
            a = i*2*pi/5
            part("ink", (.14*math.cos(a), .14*math.sin(a), .11), (.31, .045, .04), tilt=(0, .13, a))
            part("slate", (.27*math.cos(a), .27*math.sin(a), .044), (.087, .066, .087), shape="oval")
        part("ink", (0, 0, .49), (.55, .54, .12), .058)
        part("slate", (0, .25, .79), (.49, .102, .61), .05, tilt=(-.12, 0, 0))
        part("ink", (0, .29, 1.1), (.35, .14, .18), .065)
        for i in (-1, 1):
            part("steel", (i*.26, 0, .595), (.03, .07, .21))
            part("ink", (i*.26, 0, .71), (.068, .32, .045))
    elif name == "shelf":
        for i in (-1, 0, 1):
            part("oak", (i*1.1, 0, 1.17), (.04, .42, 2.34))
        for row in range(7):
            part("oak", (0, 0, .03+row*.38), (2.24, .42, .04))
            if row == 6: break
            for i in (-1, 1):
                for j in range(rng.randrange(5, 14)):
                    h = rng.uniform(.20, .32)
                    part(rng.choice(["sage","sand","rust","ink","linen"]), (i*(.08+.065*j), 0, .05+row*.38+h/2), (.06, .30, h))
    elif name == "tv":
        part("ink", (0, 0, 0), (1.5, .06, .88), .02)
        part("glass", (0, -.032, 0), (1.478, .008, .852))
    elif name == "fridge":
        part("slate", (0, 0, .91), (.88, .62, 1.82), .03)
        for s in (-1, 1):
            part("steel", (s*.224, -.34, .93), (.439, .096, 1.78), .02)
            part("slate", (s*.055, -.40, 1.03), (.029, .057, .66))
        part("glass", (-.23, -.39, 1.22), (.19, .02, .32))
    elif name in ("washer", "oven", "dishwasher"):
        part("white" if name=="washer" else "steel", (0, 0, .44), (.64, .6, .87), .023)
        part("glass", (0, -.31, .79), (.608, .03, .115))
        for i in (-1, 1):
            part("steel", (i*.22, -.34, .79), (.076, .076, .04), shape="disc", tilt=front)
        if name=="washer":
            part("glass", (0, -.32, .405), (.46, .46, .085), shape="disc", tilt=front)
            part("steel", (0, -.373, .405), (.48, .48, .04), shape="ring", tilt=front)
        else:
            part("glass" if name=="oven" else "steel", (0, -.31, .39), (.61, .03, .62))
            part("steel", (0, -.353, .648), (.51, .062, .037))
    elif name == "stove":
        cabinet(.8, .61, .81, 1, 3)
        part("glass", (0, 0, .82), (.79, .6, .03))
        for i in (-1, 1):
            for j in (-1, 1):
                part("ink", (i*.21, j*.13, .85), (.19, .19, .04), shape="ring")
                part("steel", (i*.21, j*.13, .85), (.09, .09, .04), shape="disc")
    elif name in ("sink", "double", "kitchen"):
        w = 1.4 if name=="double" else .86
        cabinet(w, .6, .79, 2, 1, "oak")
        part("porcelain", (0, 0, .80), (w+.02, .63, .04))
        for x in ([-.34,.34] if name=="double" else [0]):
            # Open bowl, rolled rim and recessed drain.
            finish = "steel" if name == "kitchen" else "porcelain"
            basin(finish, x, -.055, .821, .28, .205, .12)
            part("steel", (x, -.055, .844), (.068, .068, .008), shape="disc")
            part("brass", (x, .22, .935), (.041, .041, .23), shape="disc")
            part("brass", (x, .13, 1.04), (.04, .04, .22), shape="disc", tilt=front)
    elif name=="tub":
        basin("porcelain", 0, 0, 0, .825, .4, .58)
        part("steel", (.35, 0, .112), (.07,.07,.009), shape="disc")
    elif name=="toilet":
        part("porcelain", (0, .24, .39), (.42, .2, .76), .064)
        part("steel", (0, .24, .776), (.067, .067, .012), shape="disc")
        part("porcelain", (0, 0, .16), (.31, .43, .32), .075)
        part("porcelain", (0, -.08, .30), (.46, .58, .32), shape="oval")
        part("white", (0, -.08, .447), (.45, .57, .04), shape="disc")
    else:
        cabinet(*{"wardrobe": (1.8,.57,2.3,4,1), "drawer": (.5,.43,.53,1,2),
                  "buffet": (1.4,.43,.96,3,2), "vanity": (.92,.43,1.85,2,3,"oak")}[name])


sources = {"sofa":"Sofa_01", "dining":"dining_table", "chair":"dining_chair_02",
           "lounge":"modern_arm_chair_01", "coffee":"modern_coffee_table_01",
           "console":"modern_wooden_cabinet", "planter":"potted_plant_04", "vase":"ceramic_vase_01"}
for name in [*sources, *"bed desk office shelf tv fridge washer oven dishwasher stove sink double kitchen tub toilet wardrobe drawer buffet vanity".split()]:
    if os.environ.get("DECOR_ONLY") and name not in ("planter", "vase"):
        continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if name in sources:
        src = sources[name]
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(f"{src}/{src}.gltf"))
        if name=="sofa":
            cushion("sage", -.495, -.04)
            cushion("rust", .495, .03)
    else:
        custom(name)
    bpy.ops.object.select_all(action="SELECT")
    meshes = [o for o in bpy.context.scene.objects if o.type=="MESH"]
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj = bpy.context.object
    obj.name = name
    if name=="sofa":
        obj.data.transform(Matrix.Rotation(pi/2, 4, 'Z'))
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, name+".glb"), use_selection=True, export_image_format="AUTO")
