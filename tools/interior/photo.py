"""Build the seven example interiors, their Web props and Cycles photographs."""
import os
import math
import tempfile
from pathlib import Path
import sys

import bpy
import numpy as np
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
project = os.getenv("IROOM_BLEND")
preview = not project and os.getenv("IROOM_DRAFT") == "1"
scene.cycles.samples = 6 if preview else 128
scene.render.resolution_percentage = 33 if preview else 100
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.sample_clamp_indirect = 6
scene.render.resolution_x, scene.render.resolution_y = 1920, 1200
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 96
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
stone = finish("Travertine",(.6,.56,.5),"stoneFloor_diff.jpg",.0005)
chalk = finish("Porcelain",(.82,.8,.73))
linen = finish("Flax",(.64,.55,.43),bump=.002)
curtain = finish("Curtain",(.76,.69,.57),bump=.00045)
curtain.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .95
green = finish("Eucalyptus",(.12,.20,.17))
glass = finish("Silver",(.87,.89,.92),metal=1)
glass.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .035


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
    return bpy.context.object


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
    block(stone if room["id"].endswith(("Bath","Kitchen")) else oak,x,z,-.04,w,d,.08,0)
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
            if q["kind"]=="window":
                sill = cp["y"]-h/2
                panel(l-.04,r+.04,sill-.025,sill+.025,chalk,.27)
                if r-l>1.2:
                    panel(cp[axis]-.018,cp[axis]+.018,sill,sill+h,dark,.06)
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
def drape(x,z,axis,width,side):
    # Gathered heading with broader, softer waves at the hem. Use a separate
    # closed shell for each panel so folds are visible from the window too.
    verts, faces = [], []
    cols,rows = 160,56
    count = 5 if axis else 6
    for j in range(rows+1):
        v = j/rows
        for i in range(cols+1):
            u = i/cols
            phase = (2*math.pi*count*u + .56*math.sin(11*u+side)
                     + v*.82*math.sin(v*4+7*u+side))
            across = (u-.5)*width*(1+.16*v*v)+side*.016*math.sin(v*4)
            amplitude = (.033+.012*v)*(.95+.16*math.sin(17*u+v*2))
            depth = amplitude*math.cos(phase)+.006*math.sin(2*phase+v)
            depth += .009*math.sin(v*6+u*3)+.015*(1-v)**24
            hem = .024+.008*math.sin(phase)+.006*math.cos(9*u+side)
            verts.append((x+(depth if axis else across),-z-(across if axis else depth),
                          2.74*(1-v)+v*hem))
            if i and j:
                a = (cols+1)*j+i
                faces.append((a-cols-2,a-cols-1,a,a-1))
    mesh = bpy.data.meshes.new("Pleats")
    mesh.from_pydata(verts,[],faces)
    for face in mesh.polygons:
        face.use_smooth = True
    cloth = bpy.data.objects.new("Curtain",mesh)
    scene.collection.objects.link(cloth)
    mesh.materials.append(curtain)
    mesh.materials.append(linen)
    for face in mesh.polygons:
        row,col = divmod(face.index,cols)
        if row in (1,rows-1) or col in (0,cols-1):
            face.material_index = 1
    cloth.modifiers.new("Hem","SOLIDIFY").thickness = .002


def pendulum(x,z,bottom,radius):
    fixture(dark,x,z,2.77,.067,.055)
    fixture(dark,x,z,(bottom+2.76)/2,.005,2.76-bottom)
    fixture(gold,x,z,bottom+.24,.036,.12)
    fixture(shade,x,z,bottom+.11,radius,.22,radius*.57)
    fixture(gold,x,z,bottom,radius+.002,.009)
    light((x,-z,bottom-.025),(x,-z,0),12,radius*1.5,(1,.72,.42))


def details(room):
    key = room["id"]
    win = room["surfaces"][4]
    p = win["pose"]
    x,z,h = p["x"],p["z"],p["y"]
    span = win["size"]["width"]
    dx,dz = (1,0) if x==0 else (-1,0) if x==14 else (0,1)
    # Match each window's solid angle and let the frames occlude the sky.
    light((x-dx*.22,-z+dz*.22,h),(x+dx,-z-dz,h-.24),
          96*span*win["size"]["height"],span,(.82,.91,1))
    source = bpy.context.object.data
    source.shape = "RECTANGLE"
    source.size_y = win["size"]["height"]
    if key.endswith("Bed"):
        for side in (-1,1):
            drape(x+dx*.234,z+side*(span/2-.04),True,.49,side)
        block(chalk,x+dx*.234,z,2.762,.225,span+.65,.079)
        master = key=="exMasterBed"
        px,pz = (13.54,3.83) if master else (.49,6.95)
        pendulum(px,pz,1.16,.148)
        block(rug,12.22 if master else 1.53,5.1 if master else 8.23,.006,2.53,2.18,.012)
        for side in (-1,1):
            ax,az = (12.52 if master else 1.27)+side*.326, 7.14 if master else 9.54
            block(trim,ax,az,1.564,.585,.035,.815)
            block(chalk,ax,az-.019,1.564,.547,.008,.777)
            fixture(green if side==1 else clay,ax,az-.025,1.61,.184,.005).rotation_euler.x=math.pi/2
            block(linen,ax,az-.03,1.427,.422,.006,.132)
    elif key.endswith("Bath"):
        cx,cz = (12.65,7.2) if key=="exMasterBath" else (2.05,3.6)
        for off in ((-.346,.346) if cx>10 else (0,)):
            for mat,depth,radius in ((shade,.066,.337),(gold,.085,.326),(glass,.096,.311)):
                fixture(mat,cx+off,cz+depth,1.502,radius,.015).rotation_euler.x=math.pi/2
        light((cx,-cz-.15,1.85),(cx,-cz-.48,.72),22,.68,(1,.83,.6))
        for i in range(3):
            bx = cx+(.5 if cx>10 else .29)+i*.055
            fixture((green,linen,trim)[i],bx,cz+.46,.765,.024,.13)
            fixture(gold,bx,cz+.46,.85,.012,.04)
        block(chalk,cx,cz+.049,1.4,1.88,.017,2.70)
        for j in range(9):
            block(linen,cx,cz+.058,.17+j*.292,1.86,.002,.003,0)
        for j in range(7):
            block(linen,cx+(j-3)*.31,cz+.058,1.4,.003,.002,2.69,0)
        if cx>10:
            # Brass bath filler with a return spout and a removable tray.
            fixture(gold,12.05,9.07,.42,.028,.84)
            fixture(gold,12.05,9.07,.018,.068,.036)
            fixture(gold,12.19,9.07,.84,.023,.32).rotation_euler.y=math.pi/2
            fixture(gold,12.34,9.07,.80,.024,.094)
            for i in range(6):
                block(trim,13.19+i*.045,9.02,.602,.04,.864,.031)
            fixture(chalk,13.28,9.0,.682,.061,.129)
            fixture(green,13.33,9.18,.691,.044,.147)
        else:
            for i,mat in enumerate((green,linen,chalk)):
                block(mat,.58,5.56,.945+i*.083,.39,.28,.084,.038)
        block(rug,cx,cz+1.035,.007,1.05,.52,.014)
        for i in range(11):
            block(linen,x+dx*.085,z,2.2-i*.064,.065,span,.009).rotation_euler.y=.42
    elif key=="exStudy":
        for i in range(10):
            block(trim,x,.092,2.22-i*.055,span,.061,.008).rotation_euler.x=.34
        block(dark,11.87,.535,.77,.28,.18,.025)
        block(dark,11.87,.526,.898,.047,.055,.242)
        block(dark,11.87,.54,1.128,.738,.041,.427,.015)
        block(dark,11.87,.563,1.128,.71,.006,.394)
        block(green,11.87,.868,.754,.76,.32,.008)
        block(chalk,11.85,.867,.769,.412,.141,.021)
        for row in range(5):
            for col in range(15):
                block(linen,11.675+.025*col,.818+.025*row,.783,.022,.021,.009,.002)
        pendulum(11.29,.665,1.32,.139)
        for i,mat in enumerate((trim,green,clay)):
            block(mat,10.85,3.04,.922+.044*i,.31,.227,.043).rotation_euler.z = i*.081
        for j in range(3):
            for i,mat in enumerate((green,linen,trim,chalk)):
                block(mat,13.68,2.88,.071+j*.765+i*.042,.277,.296,.041)
    elif key=="exKitchen":
        for i in range(4):
            block(trim,.239,.72+i*.47,1.91,.391,.466,.813)
            block(linen,.448,.72+i*.47,1.93,.026,.459,.776)
        block(shade,.399,1.425,1.502,.033,1.823,.012)
        light((.4,-1.425,1.485),(.48,-1.425,.88),23,.35,(1,.8,.57))
        bpy.context.object.data.shape="RECTANGLE"
        bpy.context.object.data.size_y=1.71
        for i in range(4):
            fixture((green,chalk,trim,linen)[i],.368,1.15+i*.154,1.0,.062,.24)
            fixture(trim,.368,1.15+i*.154,1.13,.064,.023)
        block(chalk,.909,.418,.85,.45,.65,.059)
        block(trim,.909,.41,.448,.43,.63,.75)
        block(linen,.913,.736,.456,.398,.022,.729)
        block(gold,.899,.759,.731,.135,.019,.016)
        block(dark,2.74,.41,1.642,.713,.475,.091)
        block(dark,2.84,.41,2.234,.283,.242,1.102)
    elif key=="exLiving":
        for side in (-1,1):
            drape(6.7+side*1.63,.245,False,.79,side)
        block(chalk,6.7,.245,2.762,4.36,.225,.079)


for room in rooms:
    if room["id"]=="exLiving":
        pendulum(6.3,1.8,1.57,.4)  # The Web pendant has its own mesh.
    before = set(scene.objects)
    details(room)
    bpy.ops.object.select_all(action="DESELECT")
    props = sorted((o for o in scene.objects if o not in before and o.type=="MESH"),key=lambda o:o.name)
    for obj in props:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = props[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    bpy.context.object.name = room["id"]+"Details"
    if not preview and not project:
        bpy.ops.export_scene.gltf(filepath=str(WEB/(room["id"]+"Details.glb")),use_selection=True)

if os.getenv("IROOM_DETAILS_ONLY") == "1":
    sys.exit(0)

bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.data.energy = 5.8
sun.data.angle = .026
sun.data.color = (1,.84,.65)
sun.rotation_euler = Vector((-.18,-1,-.202)).to_track_quat("-Z","Y").to_euler()
light((6.7,-6.91,2.69),(6.5,-7,.1),37,1.2,(1,.82,.63))
light((6.17,-8.81,1.22),(6.17,-8.86,0),14,.31,(1,.58,.28))
light((6.17,-8.81,1.68),(6.17,-9.1,2.6),21,.29,(1,.61,.32))
bpy.ops.object.camera_add(location=(8.82,-4.61,1.29))
cam = scene.camera = bpy.context.object
views = {
    "living": ((8.82,4.61,1.29),(6.54,7.19,.69),27),
    "kitchen": ((3.59,2.31,1.42),(1.29,.67,1.1),21),
    "guestbath": ((3.58,5.12,1.43),(1.44,4.01,1.11),20),
    "guestbed": ((3.45,7.14,1.29),(1.13,8.22,.83),22),
    "study": ((9.96,2.72,1.36),(12.38,1.18,1.14),23),
    "masterbed": ((9.92,6.54,1.27),(12.59,5.23,.83),25),
    "masterbath": ((10.64,8.61,1.42),(12.94,8.33,1.05),20),
}
def bake_room(room):
    """Capture diffuse lighting at six receiver planes without blocking paths."""
    a,_,b,_ = room["polygon"]
    x,z = a["x"],a["z"]
    w,d = b["x"]-x,b["z"]-z
    verts,faces,uvs = [],[],[]
    for face in range(6):
        for u,v in ((0,0),(1,0),(1,1),(0,1)):
            # Coordinates follow lightSurface() in web/interior.js.
            if face<2:
                point = (x+w*u,-z-d*v,.002 if face==0 else 2.798)
            elif face<4:
                point = (x+w*u,-z-(.042 if face==2 else d-.042),2.8*v)
            else:
                point = (x+(.042 if face==4 else w-.042),-z-d*u,2.8*v)
            verts.append(point)
            uvs.append(((face%3+u)/3,1-(face//3+v)/2))
        indices = list(range(face*4,face*4+4))
        faces.append(indices[::-1] if face in (0,3,4) else indices)
    mesh = bpy.data.meshes.new("Receivers")
    mesh.from_pydata(verts,[],faces)
    layer = mesh.uv_layers.new()
    for loop in mesh.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    obj = bpy.data.objects.new("Probe",mesh)
    scene.collection.objects.link(obj)
    obj.visible_shadow = obj.visible_diffuse = obj.visible_glossy = False
    mat = finish("Receiver",(1,1,1))
    mesh.materials.append(mat)
    image = bpy.data.images.new("Irradiance",384,256,float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    mat.node_tree.nodes.active = tex
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="DIFFUSE",pass_filter={"DIRECT","INDIRECT"},margin=0)
    pixels = np.array(image.pixels[:],dtype=np.float32).reshape(256,384,4)
    # Denoise each face separately, then convert unit-white radiance to irradiance.
    for row in range(2):
        for col in range(3):
            patch = pixels[row*128:(row+1)*128,col*128:(col+1)*128,:3]
            # Smooth low-sample blotches on walls/ceiling without letting
            # neighboring atlas faces bleed across a corner.
            passes = 3 if row == 1 and col == 0 else 9
            for axis in (0,1)*passes:
                pad = np.pad(patch,((1,1),(1,1),(0,0)),mode="edge")
                patch[:] = (2*patch+np.roll(pad,1,axis)[1:-1,1:-1]+np.roll(pad,-1,axis)[1:-1,1:-1])/4
    pixels[:,:,:3] *= math.pi/8
    pixels[:,:,3] = 1
    print("Baked",room["id"],np.percentile(pixels[:,:,:3],[10,50,90]),flush=True)
    if not np.isfinite(pixels).all() or pixels[:,:,:3].mean()<.001:
        raise RuntimeError("Invalid irradiance")
    bpy.data.images.remove(image)
    image = bpy.data.images.new("Linear8",384,256,alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw = str(WEB/(room["id"]+"Light.png"))
    image.file_format = "PNG"
    image.save()
    bpy.data.objects.remove(obj,do_unlink=True)
    bpy.data.images.remove(image)


if not preview and not project:
    # The Web renderer traces the directional shadow separately.
    sun.hide_render = True
    scene.cycles.samples = 96
    for room in rooms:
        bake_room(room)
    sun.hide_render = False
    scene.cycles.samples = 128

for name,(eye,target,lens) in views.items():
    if project and name != "living":
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        scene.collection.objects.link(cam)
    cam.name = name
    cam.location = (eye[0],-eye[1],eye[2])
    cam.rotation_euler = (Vector((target[0],-target[1],target[2]))-cam.location).to_track_quat("-Z","Y").to_euler()
    cam.data.lens = lens
    scene.render.filepath = str((Path(tempfile.gettempdir()) if preview else WEB)/(name+"-cycles.jpg"))
    if not project:
        bpy.ops.render.render(write_still=True)

if project:
    scene.render.filepath = "//living-cycles.jpg"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(project).resolve()))
