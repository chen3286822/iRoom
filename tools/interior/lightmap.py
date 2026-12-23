"""Diffuse irradiance atlas for the fixed rectangular example rooms (Y up, metres).
Run from the repository root with python -m tools.interior.lightmap.
"""
from pathlib import Path
import sys
import numpy as np
import trimesh
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc
from PIL import Image

from server.example import example_state

N = 128
# floor, ceiling, north, south, west, east. UV axes agree with web/interior.js.
FACES = [(1, 0, 0, 2), (1, 1, 0, 2), (2, 0, 0, 1), (2, 1, 0, 1),
         (0, 0, 2, 1), (0, 1, 2, 1)]
WEB = Path("web")
IOS = Path("iOS/iRoom/Interior")


def vec(p):
    return np.array([p[k] for k in ("x", "y", "z")])


def rotate(vertices, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return vertices @ [[c, 0, -s], [0, 1, 0], [s, 0, c]]


def triangles(item):
    mesh = trimesh.load(WEB / (item["sampleAsset"] + ".glb"), force="scene").to_geometry()
    v = rotate(mesh.vertices, item["sampleYaw"])
    v = (v - (v.max(0) + v.min(0)) / 2) / np.ptp(v, axis=0)
    v *= [item["size"][key] for key in ("width", "height", "depth")]
    return (rotate(v, item["pose"]["yaw"]) + vec(item["pose"]))[mesh.faces]


def bake(room):
    lo, hi = room["polygon"][0], room["polygon"][2]
    origin = np.array([lo["x"], 0, lo["z"]])
    size = np.array([hi["x"], 2.8, hi["z"]]) - origin
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, np.float32(np.concatenate([triangles(f) for f in room["furniture"]])))

    def visible(points, rays):
        # Unnormalised rays reach their targets at t=1.
        return scene.run(np.float32(points), np.float32(rays), query="DISTANCE") > .999

    surfaces = []
    for axis, high, u, v in FACES:
        p = np.zeros((N, N, 3))
        p[:, :, axis] = high
        p[:, :, u] = np.linspace(0, 1, N)
        p[:, :, v] = np.linspace(0, 1, N)[:, None]
        normal = np.eye(3)[axis] * (1-2*high)
        surfaces.append((origin + p.reshape(-1, 3)*size + normal*.043, normal))

    window = next(s for s in room["surfaces"] if s["kind"] == "window")
    w, h = window["size"]["width"], window["size"]["height"]
    center = vec(window["pose"])
    span = rotate(np.array([w, 0, 0]), window["pose"]["yaw"])
    inward = np.cross(span/w, [0, 1, 0])
    if np.dot(inward, origin + size/2 - center) < 0:
        inward *= -1
    lamps = [.26, .72] if room["id"] == "exLiving" else [.5]
    sources = [(center, span, [0,h,0], inward, np.array([6.4,7.3,8.6])*w*h)]
    for z in lamps:
        sources.append((origin + size*[.5,.91,z], np.array([.6,0,0]), [0,0,.6],
                        np.array([0,-1,0]), np.array([6.4,4.7,3.0])))
    samples = qmc.Sobol(2, seed=731).random_base2(5)
    direct = np.zeros((6, N*N, 3))
    for face, (points, normal) in enumerate(surfaces):
        for position, dx, dy, direction, power in sources:
            total = np.zeros(len(points))
            for a, b in samples-.5:
                ray = position + dx*a + np.array(dy)*b - points
                incident = (ray*normal).sum(1).clip(0)
                emission = (-ray*direction).sum(1).clip(0)
                if not incident.any() or not emission.any():
                    continue
                total += visible(points, ray)*incident*emission / ((ray*ray).sum(1)+.15)**2
            direct[face] += total[:,None]*power/len(samples)

    # Cosine-weighted hemisphere integration, with first-hit visibility to
    # each illuminated wall. Furniture blocks paths, it does not emit light.
    reflectance = np.array([[.39,.24,.14], [.8,.78,.74]] + [[.62,.56,.5]]*4)
    if any(c in room["name"] for c in "厨卫浴"):
        reflectance[0] = [.55,.49,.43]
    bounced = np.zeros_like(direct)
    for face, (points, normal) in enumerate(surfaces):
        axis, high, u, v = FACES[face]
        for a, b in samples:
            d = normal*np.sqrt(1-a)
            d[u], d[v] = np.sqrt(a)*np.array([np.cos(2*np.pi*b),np.sin(2*np.pi*b)])
            distance = ((origin + size*(d>0) - points)/d).clip(0)
            hit = distance.argmin(1)
            rays = d*distance.min(1)[:,None]
            clear = visible(points, rays)
            texels = np.rint((points+rays-origin)/size*(N-1)).astype(int).clip(0,N-1)
            for j, (ax, side, s, t) in enumerate(FACES):
                if (d[ax] > 0) != side:
                    continue
                mask = clear & (hit==ax)
                idx = texels[mask,t]*N + texels[mask,s]
                bounced[face,mask] += direct[j,idx]*reflectance[j]/len(samples)

    def soften(values, radius):
        return gaussian_filter(values.reshape(6,N,N,3), sigma=(0,radius,radius,0))

    light = soften(direct, .85) + soften(bounced, 2.4)
    atlas = np.vstack([np.hstack(light[:3]),np.hstack(light[3:])])
    if "--web-fallback" in sys.argv:
        Image.fromarray(np.uint8(np.clip(atlas/8,0,1)*255)).save(WEB / (room["id"]+"Light.png"))
    # Floor-only overlay for RealityKit. Alpha represents the occluded fraction.
    # The plane uses its own UVs so the wood and stone textures still repeat.
    floor = light[0].mean(2)
    occlusion = np.clip(.15 + .78*floor/np.percentile(floor,75), .15, 1)
    shadow = Image.new("RGBA", (N,N), (33,23,16,0))
    shadow.putalpha(Image.fromarray(np.uint8(180*(1-occlusion))))
    shadow.save(IOS / (room["id"]+"Floor.png"))
    print(room["id"], np.round(np.percentile(atlas,[10,50,90]),2), flush=True)


if __name__ == "__main__":
    for room in example_state()["rooms"]:
        bake(room)
