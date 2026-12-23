"""Package the static, single-mesh Blender GLBs as Y-up RealityKit assets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdUtils, Sdf, Vt

T = Sdf.ValueTypeNames


def convert(file, folder):
    data = file.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20+length])
    assert doc["nodes"] == [{"mesh": 0, "name": file.stem}]
    binary = data[28+length:]

    def view(i):
        v = doc["bufferViews"][i]
        start = v.get("byteOffset", 0)
        assert "byteStride" not in v
        return binary[start:start+v["byteLength"]]

    def values(i):
        a = doc["accessors"][i]
        dtype = {5126:"<f4", 5123:"<u2", 5125:"<u4"}[a["componentType"]]
        cols = {"SCALAR":1, "VEC3":3, "VEC2":2}[a["type"]]
        return np.frombuffer(view(a["bufferView"]), dtype, a["count"]*cols,
                             a.get("byteOffset", 0)).reshape(-1, cols)

    source = folder / "Model.usdc"
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Model").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    materials = []
    for i, m in enumerate(doc["materials"]):
        path = f"/Model/Material{i}"
        mat = UsdShade.Material.Define(stage, path)
        materials.append(mat)
        shader = UsdShade.Shader.Define(stage, path+"/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", T.Token))
        uv = UsdShade.Shader.Define(stage, path+"/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", T.String).Set("st")
        st = uv.CreateOutput("result", T.Float2)
        pbr = m.get("pbrMetallicRoughness", {})

        def texture(key):
            index = (m if key=="normalTexture" else pbr)[key]["index"]
            img = doc["images"][doc["textures"][index]["source"]]
            filename = f"map{index}." + ("png" if img["mimeType"]=="image/png" else "jpg")
            (folder/filename).write_bytes(view(img["bufferView"]))
            node = UsdShade.Shader.Define(stage, path+"/"+key)
            node.CreateIdAttr("UsdUVTexture")
            node.CreateInput("file", T.Asset).Set(Sdf.AssetPath("./"+filename))
            node.CreateInput("st", T.Float2).ConnectToSource(st)
            node.CreateInput("sourceColorSpace", T.Token).Set("sRGB" if key=="baseColorTexture" else "raw")
            for axis in "ST":
                node.CreateInput("wrap"+axis, T.Token).Set("repeat")
            return node

        color = shader.CreateInput("diffuseColor", T.Color3f)
        if "baseColorTexture" in pbr:
            color.ConnectToSource(texture("baseColorTexture").CreateOutput("rgb", T.Float3))
        else:
            color.Set(tuple(pbr.get("baseColorFactor", [1,1,1,1])[:3]))
        if "normalTexture" in m:
            n = texture("normalTexture")
            n.CreateInput("scale", T.Float4).Set((2,2,2,1))
            n.CreateInput("bias", T.Float4).Set((-1,-1,-1,0))
            shader.CreateInput("normal", T.Normal3f).ConnectToSource(n.CreateOutput("rgb", T.Float3))
        packed = texture("metallicRoughnessTexture") if "metallicRoughnessTexture" in pbr else None
        for key, channel in [("roughness","g"), ("metallic","b")]:
            inp = shader.CreateInput(key, T.Float)
            factor = pbr.get(key+"Factor", 1)
            if packed and factor:
                inp.ConnectToSource(packed.CreateOutput(channel, T.Float))
            else:
                inp.Set(factor)

    for i, prim in enumerate(doc["meshes"][0]["primitives"]):
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/Part{i}")
        attr = prim["attributes"]
        points = Vt.Vec3fArray.FromNumpy(values(attr["POSITION"]))
        mesh.CreatePointsAttr(points)
        mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
        indices = values(prim["indices"]).flatten().astype(np.int32)
        mesh.CreateFaceVertexCountsAttr([3]*(len(indices)//3))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(values(attr["NORMAL"])))
        mesh.SetNormalsInterpolation("vertex")
        if "TEXCOORD_0" in attr:
            uv = values(attr["TEXCOORD_0"]).copy()
            uv[:,1] = 1-uv[:,1]
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", T.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[prim["material"]])
    stage.GetRootLayer().Save()
    dest = Path("iOS/iRoom/Interior") / (file.stem+".usdz")
    if not UsdUtils.CreateNewUsdzPackage(str(source), str(dest)):
        raise RuntimeError(file)


if __name__ == "__main__":
    for file in Path("web").glob("*.glb"):
        if file.name.endswith("Details.glb"):
            continue  # World-space Web dressing, not a placeable furniture model.
        with TemporaryDirectory() as tmp:
            convert(file, Path(tmp))
