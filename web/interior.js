// WebGL 2 walkthrough. The overlay retains navigation, picking and the minimap.
import * as T from "./three.js";

export function createInterior(overlay, redraw) {
  const canvas = document.createElement("canvas");
  canvas.className = "walk-gl";
  canvas.hidden = true;
  canvas.setAttribute("aria-hidden", "true");
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;

  // Batch the initial asset load. The canvas walkthrough remains usable
  // until the first complete scene, without redrawing all shadow maps per GLB.
  let loading = false, presented = false;
  const manager = new T.LoadingManager(() => {
    loading = false;
    redraw();
  });
  manager.onStart = () => { loading = true; };
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(60, 1, .055, 150);
  scene.background = new T.Color(0xe2edf4);
  const fill = new T.HemisphereLight(0xfff7ed, 0xeed0b1, .72);
  scene.add(fill);
  const compact = matchMedia("(pointer: coarse)").matches;
  // Float render targets are optional on WebGL 2, especially on mobile.
  let composer;
  if (!compact && renderer.extensions.has("EXT_color_buffer_float")) {
    composer = new T.EffectComposer(renderer);
    composer.setPixelRatio(1);
    composer.addPass(new T.RenderPass(scene, camera));
    const ao = new T.GTAOPass(scene, camera);
    ao.updateGtaoMaterial({radius:.52, thickness:.22, samples:12, scale:1.5});
    composer.addPass(ao);
    composer.addPass(new T.OutputPass());
    composer.addPass(new T.FXAAPass());
  }
  const sun = new T.DirectionalLight(0xffe2b6, 3.6);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(compact ? 1024 : 2048);
  Object.assign(sun.shadow.camera, { left:-10, right:10, bottom:-10, top:10, near:.2, far:50 });
  sun.shadow.normalBias = .012;
  sun.shadow.bias = -.00018;
  scene.add(sun, sun.target);
  new T.HDRLoader(manager).load("/daylight.hdr", hdr => {
    hdr.mapping = T.EquirectangularReflectionMapping;
    scene.background = scene.environment = hdr;
    scene.backgroundBlurriness = .025;
    scene.backgroundIntensity = 2.3;
    scene.environmentIntensity = litRoom?.group === "exampleHome" ? .23 : .32;
  });

  const library = createMaterialLibrary(null);
  const materials = new Map();
  const loader = new T.TextureLoader(manager);
  function texture(name, color = false) {
    const map = loader.load("/" + name + ".jpg");
    map.wrapS = map.wrapT = T.RepeatWrapping;
    map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    if (color) map.colorSpace = T.SRGBColorSpace;
    return map;
  }
  function material(name, tint) {
    const key = name + (tint || "");
    if (materials.has(key)) return materials.get(key);
    const info = library[name] || library.plaster;
    const mat = new T.MeshStandardMaterial({
      color: new T.Color(...(tint || info.tint || [1,1,1])),
      metalness: info.metal, roughness: info.rough
    });
    const surface = { woodFloor:"oakFloor", tile:"stoneFloor", plaster:"plasterWall" }[name];
    if (surface) {
      mat.map = texture(surface + "_diff", true);
      mat.normalMap = texture(surface + "_nor_gl");
      mat.normalScale.setScalar(name === "plaster" ? .3 : .65);
      mat.roughnessMap = texture(surface + "_arm");
      mat.roughness = 1;
      if (name === "plaster") mat.color.setScalar(1.35);
    } else {
      mat.map = new T.CanvasTexture(info.tex);
      mat.map.colorSpace = T.SRGBColorSpace;
      if (info.emissive) {
        mat.emissive.copy(mat.color);
        mat.emissiveIntensity = info.emissive;
        mat.emissiveMap = mat.map;
      }
      if (info.alpha || info.isShadow) {
        mat.transparent = true;
        mat.opacity = info.alpha || .9;
        mat.depthWrite = false;
      }
    }
    materials.set(key, mat);
    return mat;
  }

  // One shared 3x2 irradiance atlas per static room. Keep the original UV
  // set for tiling, and sample texel centres so adjacent faces don't bleed.
  const atlases = new Map();
  function lightSurface(room, object, face, preview) {
    if (preview || room.group !== "exampleHome" || !/^ex[A-Za-z]+$/.test(room.id)) return;
    let atlas = atlases.get(room.id);
    if (!atlas) {
      atlas = loader.load("/" + room.id + "Light.png");
      atlas.channel = 1;
      atlas.flipY = false;
      atlas.generateMipmaps = false;
      atlas.minFilter = T.LinearFilter;
      atlases.set(room.id, atlas);
    }
    const bounds = room.polygon;
    const start = bounds[0], end = bounds[2];
    const key = room.id + "/" + object.material.uuid;
    if (!materials.has(key)) {
      const mat = object.material.clone();
      mat.lightMap = atlas;
      mat.lightMapIntensity = 8;
      materials.set(key, mat);
    }
    object.material = materials.get(key);
    const uv = [], position = object.geometry.attributes.position;
    object.updateMatrix();
    for (let i=0; i<position.count; i++) {
      const p = new T.Vector3().fromBufferAttribute(position,i).applyMatrix4(object.matrix);
      const x = (p.x-start.x)/(end.x-start.x), z = (p.z-start.z)/(end.z-start.z);
      const u = face < 4 ? x : z;
      const v = face < 2 ? z : p.y/2.8;
      uv.push((face%3 + (.5+127*u)/128)/3, (Math.floor(face/3) + (.5+127*v)/128)/2);
    }
    object.geometry.setAttribute("uv1", new T.Float32BufferAttribute(uv,2));
  }

  const assets = new Map();
  const gltf = new T.GLTFLoader(manager);
  const cube = new T.BoxGeometry();
  const plane = new T.PlaneGeometry();
  let root, previous, previousActive, previousPoses;
  let geometry = [], lamps = [];
  const outline = new T.LineSegments(new T.EdgesGeometry(cube), new T.LineBasicMaterial({color:0xffa54b}));
  scene.add(outline);

  function mesh(parent, geo, mat, xyz, yaw, cast = true) {
    const obj = new T.Mesh(geo, mat);
    obj.position.set(...xyz);
    obj.rotation.y = yaw;
    obj.castShadow = cast;
    obj.receiveShadow = true;
    parent.add(obj);
    return obj;
  }
  function part(xyz, size, yaw, name, tint) {
    const obj = mesh(root, cube, material(name, tint), xyz, yaw, name !== "lampGlow");
    obj.scale.set(...size);
    return obj;
  }
  function contact(x, y, z, w, d, yaw) {
    const shade = mesh(root, plane, material("shadow"), [x,y,z], yaw, false);
    shade.rotateX(-Math.PI/2);
    shade.scale.set(w,d,1);
  }
  function loadAsset(id) {
    if (!assets.has(id)) assets.set(id, gltf.loadAsync("/" + id + ".glb").then(
      result => result.scene, error => { console.warn("模型载入失败", id, error); return null; }
    ));
    return assets.get(id);
  }
  function placeDecor(parent, item) {
    if (!["vase", "planter"].includes(item.asset)) return;
    loadAsset(item.asset).then(asset => {
      if (parent !== root || !asset) return;
      const obj = asset.clone();
      obj.scale.setScalar(item.scale);
      obj.position.set(item.x, item.y, item.z);
      obj.traverse(node => {
        if (node.isMesh) node.castShadow = node.receiveShadow = true;
      });
      parent.add(obj);
      renderer.shadowMap.needsUpdate = true;
      if (!loading) redraw();
    });
  }
  function furnish(room, f, pose, floor) {
    const fallback = () => buildFurnitureModel(room, f, pose, floor, false, part, contact);
    const id = f.sampleAsset;
    if (room.group !== "exampleHome" || !/^[a-z]+$/.test(id || "")) return fallback();
    const parent = root;
    const {width:w, height:h, depth:d} = f.size;
    const placeholder = part([pose.x,pose.y,pose.z], [w,h,d], pose.yaw, "cabinetWhite");
    loadAsset(id).then(asset => {
      if (parent !== root) return;
      placeholder.removeFromParent();
      if (!asset) fallback();
      else {
        const model = asset.clone();
        model.rotation.y = f.sampleYaw || 0;
        model.traverse(obj => {
          if (obj.isMesh) obj.castShadow = obj.receiveShadow = true;
        });
        const bounds = new T.Box3().setFromObject(model);
        const fit = new T.Group();
        fit.add(model);
        model.position.sub(bounds.getCenter(new T.Vector3()));
        fit.scale.set(w,h,d).divide(bounds.getSize(new T.Vector3()));
        fit.rotation.y = pose.yaw;
        fit.position.set(pose.x,pose.y,pose.z);
        parent.add(fit);
        if (pose.y-h/2 < floor+.08) contact(pose.x, floor+.003, pose.z, w*1.36,d*1.36,pose.yaw);
      }
      renderer.shadowMap.needsUpdate = true;
      if (!loading) redraw();
    });
  }

  function buildRoom(room, poses) {
    const floor = roomFloor(room);
    const wall = room.surfaces.find(s => s.kind === "wall");
    const ceiling = wall ? wall.pose.y + wall.size.height/2 : floor+2.8;
    const points = room.polygon;
    const tris = earClip(points);
    for (const top of [false,true]) {
      const geo = new T.BufferGeometry();
      geo.setAttribute("position", new T.Float32BufferAttribute(points.flatMap(p => [p.x,top ? ceiling : floor,p.z]),3));
      geo.setAttribute("uv", new T.Float32BufferAttribute(points.flatMap(p => [p.x/2,-p.z/2]),2));
      geo.setIndex(top ? [...tris].reverse() : tris);
      geo.computeVertexNormals();
      geometry.push(geo);
      const name = top ? "ceiling" : /厨|卫|厕|浴/.test(room.name) ? "tile" : "woodFloor";
      const surface = mesh(root, geo, material(name), [0,0,0], 0);
      lightSurface(room, surface, top ? 1 : 0, poses);
    }
    const apertures = room.surfaces.filter(s => s.kind !== "wall");
    for (const s of room.surfaces) {
      const {width:w, height:h, depth:d} = s.size;
      const local = (x,y,size,name) => {
        const p = surfaceToWorld(s,x,y,0);
        return part([p.x,p.y,p.z], size, s.pose.yaw, name);
      };
      if (s.kind === "wall") {
        for (const p of wallPanels(s, apertures)) {
          const width = p.x1-p.x0, height = p.y1-p.y0, x = (p.x0+p.x1)/2;
          const panel = local(x, (p.y0+p.y1)/2, [width,height,Math.max(.08,d)], "plaster");
          const geo = panel.geometry = cube.clone();
          geometry.push(geo);
          const wallIndex = "NSWE".indexOf(s.id.slice(-1));
          if (wallIndex >= 0) lightSurface(room, panel, 2+wallIndex, poses);
          const uv = geo.attributes.uv;
          for (let i=0; i<uv.count; i++) {
            uv.setXY(i,(p.x0+uv.getX(i)*width)/2,(p.y0+uv.getY(i)*height)/2);
          }
          if (p.y0 < -h/2+.02) local(x,p.y0+.045,[width,.09,Math.max(.08,d)+.02],"cabinetWhite");
        }
      } else {
        const window = s.kind === "window";
        const frame = window ? "metalDark" : "woodLight";
        for (const x of [-w/2,w/2]) local(x,0,[.055,h,.15],frame);
        local(0,h/2,[w,.055,.15],frame);
        if (room.group === "exampleHome" && s.id === "exLivEntry") {
          local(0,0,[w,h,.075],"woodDark");
          local(-w*.36,-.07,[.05,.25,.11],"metalDark");
          local(-w*.30,-.08,[.16,.028,.16],"brass");
        }
        if (window) {
          local(0,-h/2,[w+.08,.05,.28],"marble");
          if (w>1.2) local(0,0,[.036,h,.06],frame);
        }
      }
    }
    const lights = buildRoomDecor(room, floor, ceiling, part, contact, () => {});
    for (const pos of lights) lamps.push({room, pos});
    if (!poses) for (const item of room.sampleDecor || []) placeDecor(root, item);
    for (const f of room.furniture) furnish(room, f, poses?.[f.id] || f.pose, floor);
  }

  const bulbs = Array.from({length:2}, () => {
    const bulb = new T.SpotLight(0xffe6c7, 0, 7, 1.27, .68);
    bulb.castShadow = !compact;
    bulb.shadow.mapSize.setScalar(1024);
    bulb.shadow.bias = -.0003;
    bulb.shadow.normalBias = .009;
    bulb.shadow.camera.near = .07;
    scene.add(bulb, bulb.target);
    return bulb;
  });
  let litRoom, lastPose, settleTimer;
  // Avoid full-resolution post-processing during navigation. A final idle
  // redraw restores the full-quality frame even after the input loop stops.
  function moving(walk) {
    const pose = [walk.x, walk.y, walk.z, walk.yaw, walk.pitch];
    if (lastPose && pose.some((value,i) => value !== lastPose[i])) {
      clearTimeout(settleTimer);
      settleTimer = setTimeout(() => {
        settleTimer = null;
        redraw();
      }, 220);
    }
    lastPose = pose;
    return !!settleTimer;
  }
  function invalidate() {
    clearTimeout(settleTimer);
    lastPose = settleTimer = null;
    if (root) scene.remove(root);
    for (const geo of geometry) geo.dispose();
    geometry = [];
    lamps = [];
    litRoom = null;
    presented = false;
    root = previous = previousActive = previousPoses = null;
    outline.visible = false;
  }
  overlay.parentElement.insertBefore(canvas, overlay);
  return {
    isInterior: true,
    invalidate,
    show(on) { canvas.hidden = !on; },
    render(w,h,ratio,rooms,active,selected,poses,current,walk,fast) {

      const interactive = fast ?? moving(walk);
      const scale = interactive ? Math.min(1, 680/w) : Math.min(ratio,compact ? 1.35 : 2, 1920/w);
      const width = Math.round(w*scale), height = Math.round(h*scale);
      if (canvas.width !== width || canvas.height !== height) {
        renderer.setSize(width,height,false);
        composer?.setSize(width,height);
      }
      if (!previous || rooms.length !== previous.length || rooms.some((r,i) => r !== previous[i]) ||
          poses !== previousPoses || (poses && previousActive !== active)) {
        invalidate();
        root = new T.Group();
        scene.add(root);
        for (const room of rooms) buildRoom(room,room === active ? poses : null);
        previous = rooms.slice();
        previousActive = active;
        previousPoses = poses;
        const center = new T.Box3().setFromObject(root).getCenter(new T.Vector3());
        sun.target.position.copy(center);
        sun.position.copy(center).add(new T.Vector3(-5,7,-16));
        renderer.shadowMap.needsUpdate = true;
      }
      if (loading && !presented) {
        canvas.hidden = true;
        return false;
      }
      presented = true;
      canvas.hidden = false;
      overlay.dataset.renderer = "webgl-pbr";
      overlay.dataset.pipeline = composer ? "three-gtao" : "three";
      if (litRoom !== current) {
        litRoom = current;
        const baked = current?.group === "exampleHome" && !poses;
        fill.intensity = baked ? .33 : .72;
        scene.environmentIntensity = baked ? .23 : .32;
        const nearby = lamps.filter(l => l.room === current);
        bulbs.forEach((bulb,i) => {
          bulb.intensity = nearby[i] ? (baked ? 9 : 12) : 0;
          if (!nearby[i]) return;
          const [x,y,z] = nearby[i].pos;
          bulb.position.set(x,y,z);
          bulb.target.position.set(x,y-1,z);
        });
        renderer.shadowMap.needsUpdate = true;
      }
      outline.visible = !!selected;
      if (selected) {
        const p = poses?.[selected.id] || selected.pose;
        outline.position.set(p.x,p.y,p.z);
        outline.rotation.y = p.yaw;
        outline.scale.set(selected.size.width,selected.size.height,selected.size.depth).multiplyScalar(1.01);
      }
      camera.aspect = w/h;
      camera.updateProjectionMatrix();
      camera.position.set(walk.x,walk.y,walk.z);
      camera.rotation.set(walk.pitch,walk.yaw,0,"YXZ");
      if (composer && !interactive) composer.render();
      else renderer.render(scene,camera);
    }
  };
}
