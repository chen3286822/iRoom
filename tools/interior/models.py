"""Blender 4.3. Run in the source asset directory with -- <output directory>."""
import bpy
import bmesh
import math
from math import sin, cos, exp, copysign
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
    "rust": ("ad6245", .8, 0), "sand": ("c7ab86", .78, 0),
    "twill": ("867264", .94, 0)
}


def texture_path(file):
    if os.path.isfile(file):
        return os.path.abspath(file)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures", file)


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
        tex.image = bpy.data.images.load(texture_path("oak.jpg"))
        tree.links.new(tex.outputs[0], bs.inputs["Base Color"])
    if name in ("linen", "sage", "sand", "rust", "twill"):
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(texture_path("weave.jpg"), check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = .54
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
            if rows==1 or (cols==3 and j==0):
                # Recessed field with an oak border and fine inner reveal.
                for side in (-1,1):
                    part("oak",(x+side*(dx/2-.019),-d/2-.019,z),(.026,.013,dz-.015),.003)
                    part("oak",(x,-d/2-.019,z+side*(dz/2-.019)),(dx-.064,.013,.026),.003)
                # Reeded lower panels, with a smooth radius at each valley.
                if finish == "white":
                    width = dx-.064
                    count = round(width/.021)
                    def reed(u,v):
                        return (width*(u-.5),.0028*cos(2*pi*count*u), (dz-.064)*v)
                    grid(finish,count*10,2,reed,(x,-d/2-.018,z-(dz-.064)/2),
                         (0,0,0),(1,1))
            vertical = dz > 1
            handle_z = z if vertical else z+dz*.27
            span = .286 if vertical else .142
            part("brass", (x,-d/2-.049,handle_z),(.014,.014,span),.002,
                 "disc",(0,0 if vertical else pi/2,0))
            for end in (-1,1):
                t = end*(span/2-.019)
                xm,zm = (x,handle_z+t) if vertical else (x+t,handle_z)
                part("brass",(xm,-d/2-.031,zm),(.012,.012,.035),.001,"disc",(pi/2,0,0))
                part("brass",(xm,-d/2-.019,zm),(.024,.024,.008),.001,"disc",(pi/2,0,0))


def grid(name, cols, rows, point, center, tilt, uv_scale, wrap=False):
    """UV grid with split texture seam and shared normals along closed rings."""
    verts, faces = [], []
    stride = cols if wrap else cols+1
    for j in range(rows+1):
        for i in range(stride):
            verts.append(point(i/cols, j/rows))
        if j:
            for i in range(cols):
                a = (j-1)*stride+i
                b = (j-1)*stride+(i+1)%stride
                faces.append((a,b,b+stride,a+stride))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new()
    for poly in mesh.polygons:
        poly.use_smooth = True
        j,i = divmod(poly.index,cols)
        for k,(du,dv) in zip(poly.loop_indices, ((0,0),(1,0),(1,1),(0,1))):
            layer.data[k].uv = ((i+du)*uv_scale[0]/cols,(j+dv)*uv_scale[1]/rows)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material(name))
    obj.location = center
    obj.rotation_euler = tilt
    return obj


def pad(name, center, size, tilt=(0,0,0), softness=.39, piping=True):
    # Upholstered panels with a compressed seam, piping and gathered fabric.
    a,b,c = [x/2 for x in size]
    phase = rng.random()*6
    def panel(u,v):
        # Sample the superellipse by ray intersection. Uniform latitude
        # would leave most of a flat seat as a single fan of triangles.
        angle = 2*pi*u
        x,y = cos(angle),sin(angle)
        n = 2/(softness*.78)
        dist = (abs(x)**n+abs(y)**n)**(1/n)
        x,y = x/dist,y/dist
        latitude = pi*(v-.5)
        h,r = sin(latitude),cos(latitude)
        n = 2/softness
        dist = (abs(h)**n+r**n)**(1/n)
        h,r = h/dist,r/dist
        gather = sin(31*x+15*y+phase+4*h)*cos(9*y-7*x+phase)
        pinch = .008*exp(-h*h*120)
        offset = .0025*gather*r-pinch
        # Short creases fan out from the pressure points at the corners.
        fold = 0
        for sx,sy in ((1,1),(-1,1),(1,-1),(-1,-1)):
            dx,dy = 1-sx*x*r,1-sy*y*r
            t = (dx-.54*dy-.07*sin(6*dy+phase))/.059
            fold += (1-1.8*t*t)*exp(-t*t-3*dy)
        return ((a+offset)*x*r,(b+offset)*y*r,c*h+.003*gather*r**6-.021*h*fold)
    obj = grid(name,144,48,panel,center,tilt,((a+b)*4,c*4),True)
    # Planar fabric grain across the seat, including the centre of each cap.
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=.00001)
    bm.to_mesh(mesh)
    bm.free()
    for loop in mesh.loops:
        x,y,z = mesh.vertices[loop.vertex_index].co
        mesh.uv_layers.active.data[loop.index].uv = (2*x+z,2*y+.63*z)
    if piping:
        def cord(u,v):
            x,y,z = panel(u,.5)
            t = 2*pi*v
            k = .009+.0045*cos(t)
            return (x*(1+k/a),y*(1+k/b),z+.0035*sin(t))
        grid(name,144,8,cord,center,tilt,((a+b)*4,.03),True)


def woven_throw():
    # Roll around the front of the seat, then hang in loose flutes.
    def fabric(u,v):
        x = -.515+.472*u+.065*v+.012*sin(6*v+3*u)
        drop = .34+.039*sin(5*u)+.012*cos(12*u)
        s = v*(.36+drop)
        ripple = .013*sin(29*u+3*v)+.007*sin(51*u-4*v)+.004*cos(73*u)
        a = min(pi/2,max(0,(s-drop)/.085))
        y = -.513+.085*(1-cos(a))+max(0,s-drop-.085*pi/2)
        z = .407+.085*sin(a)-max(0,drop-s)
        return (x,y-ripple*cos(a),z+ripple*sin(a))
    origin = (0,0,0)
    throw = grid("twill",96,80,fabric,origin,origin,(1.2,2))
    throw.data.materials.append(material("sand"))
    for poly in throw.data.polygons:
        if poly.index//96 in (4,6,7,8,11,13):
            poly.material_index = 1
    throw.modifiers.new("Selvedge","SOLIDIFY").thickness = .007
    for i in range(72):
        x,y,z = fabric((i+.5)/72,0)
        length = .035+.006*sin(i*4)
        def tassel(u,v):
            r = .002+.0006*v
            return (x+r*cos(2*pi*u)+.005*v*sin(i),
                    y-r*sin(2*pi*u)-.004*sin(v*4+i),z-v*length)
        grid("sand",6,5,tassel,origin,origin,(.02,.1),True)


def sofa():
    woven_throw()
    for x in (-1.01,1.01):
        for y in (-.32,.32):
            part("brass",(x,y,.061),(.061,.061,.122),.005,"disc")
    part("oak",(0,0,.12),(2.26,.83,.06),.025)
    part("linen",(0,0,.213),(2.38,.92,.155),.064)
    part("linen",(0,.374,.485),(2.36,.19,.54),.088)
    for side in (-1,1):
        pad("linen",(side*1.077,0,.426),(.249,.947,.41),softness=.31)
        pad("linen",(side*.476,-.083,.361),(.957,.794,.194),softness=.27)
        pad("linen",(side*.476,.204,.631),(.969,.485,.232),(-1.35,0,side*.022),.44)
        pad("sage" if side<0 else "rust",(side*.733,-.035,.633),
            (.451,.45,.192),(-1.27,side*.14,side*.26),.68)


def bedding():
    part("slate",(0,0,.09),(1.48,1.86,.18))
    part("oak",(0,0,.19),(1.7,2,.16),.05)
    part("white",(0,0,.35),(1.67,1.97,.23),.09)
    for i in range(8):
        part("sage",((i-3.5)*.218,.98,.43),(.216,.13,.71),.049)
    for side in (-1,1):
        pad("linen",(side*.405,.66,.568),(.81,.545,.226),(.36,0,side*.05),.61)
        pad("sand",(side*.39,.455,.598),(.639,.397,.193),(.61,0,side*.12),.67)

    def cloth(u,v):
        # Excess width wraps down over both mattress edges and the foot.
        x,y = (2*u-1)*1.08,1.54*v-1.2
        dx,dy = max(0,abs(x)-.79),max(0,-y-.925)
        roll = .009*sin(11*x+4*y)+.007*cos(19*y-6*x)+.004*sin(23*x+9*y)
        for a,b,slope,width in ((-.48,.21,.45,.026),(.48,-.14,-.31,.041),
                                (.23,-.83,.22,.018),(-.76,-.61,-.2,.023)):
            t = (x-a+slope*(y-b)+.035*sin(7*y))/width
            roll += .027*(1-1.4*t*t)*exp(-t*t-7*(y-b)**2)
        folds = .007*sin(34*x+7*y)*exp(-4*v)+.012*cos(32*y+3*x)*abs(2*u-1)**4
        z = .556+roll+folds + .038*exp(-((v-.94)*27)**2)
        return (x-copysign(dx-.087*math.tanh(dx/.087),x),
                y+dy-.097*math.tanh(dy/.097),z-math.hypot(dx,dy)**1.26)
    duvet = grid("linen",144,96,cloth,(0,0,0),(0,0,0),(3,2))
    duvet.modifiers.new("Hem","SOLIDIFY").thickness = .033
    def runner(u,v):
        x,y,z = cloth(u,.079+.316*v+.015*sin(5*u))
        return x*1.016,y-.012,z+.031+.005*sin(42*u+4*v)
    throw = grid("sage",144,48,runner,(0,0,0),(0,0,0),(3,.7))
    throw.data.materials.append(material("sand"))
    for poly in throw.data.polygons:
        if poly.index//144 in (3,5,6,41,42,44):
            poly.material_index = 1
    throw.modifiers.new("Hem","SOLIDIFY").thickness = .012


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
        bedding()
    elif name == "sofa":
        sofa()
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
            part("brass", (x,.22,.831), (.066,.066,.025),.003,"disc")
            part("brass", (x,.22,.94), (.041,.041,.21),.003,"disc")
            # Bent spout with a concentric aerator and a side lever.
            def spout(u,v):
                r = .105+.014*cos(2*pi*u)
                return (-.014*sin(2*pi*u),r*cos(pi*v),r*sin(pi*v))
            grid("brass",28,40,spout,(x,.115,1.043),(0,0,0),(.1,.36),True)
            part("brass",(x,.01,1.03),(.034,.034,.031),.002,"disc")
            part("steel",(x,.01,1.013),(.027,.027,.006),.001,"disc")
            part("brass",(x+.026,.22,.885),(.031,.031,.032),.002,"disc",(0,pi/2,0))
            part("brass",(x+.038,.209,.927),(.009,.009,.092),.002,"disc",(.24,0,0))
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


sources = {"dining":"dining_table", "chair":"dining_chair_02",
           "lounge":"modern_arm_chair_01", "coffee":"modern_coffee_table_01",
           "console":"modern_wooden_cabinet", "planter":"potted_plant_04", "vase":"ceramic_vase_01"}
for name in [*sources, *"sofa bed desk office shelf tv fridge washer oven dishwasher stove sink double kitchen tub toilet wardrobe drawer buffet vanity".split()]:
    rng.seed(name)
    if os.environ.get("ONLY") and name not in os.environ["ONLY"].split(","):
        continue
    if os.environ.get("DECOR_ONLY") and name not in ("planter", "vase"):
        continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if name in sources:
        src = sources[name]
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(f"{src}/{src}.gltf"))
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
    if name in ("bed", "sofa"):
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 64
        colors = obj.data.color_attributes.new(name="Contact", type="FLOAT_COLOR", domain="POINT")
        bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
        for value in colors.data:
            shade = .32 + .68*value.color[0]
            value.color = (shade,shade,shade,1)
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, name+".glb"), use_selection=True, export_vertex_color="ACTIVE", export_all_vertex_colors=False, export_image_format="AUTO")
