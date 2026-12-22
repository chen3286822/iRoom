// WebGL 2 walkthrough. The overlay retains navigation, picking and the minimap.
import * as T from "./three.js";

export function createInterior(overlay, redraw, mediaLoader = null) {
  const canvas = document.createElement("canvas");
  canvas.className = "walk-gl";
  canvas.hidden = true;
  canvas.setAttribute("aria-hidden", "true");
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: false });
  const gl = renderer.getContext();
  const debugInfo = gl.getExtension("WEBGL_debug_renderer_info");
  const device = debugInfo ? gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) : "";
  const deviceName = /SwiftShader|llvmpipe|Microsoft Basic Render|WARP/i.test(device)
    ? "CPU 软件渲染"
    : device.replace(/^ANGLE\s*\([^,]+,\s*/, "").split(/\s+\(0x| Direct3D|, | vs_/)[0];
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.16;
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
  let composer, postWidth = 0, postHeight = 0;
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
  const sun = new T.DirectionalLight(0xffebce, 2.45);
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
      if (name === "plaster") mat.color.setScalar(1.53);
    } else {
      mat.map = new T.CanvasTexture(info.tex);
      mat.map.colorSpace = T.SRGBColorSpace;
      if (name === "rug") {
        mat.bumpMap = mat.map;
        mat.bumpScale = .002;
        mat.map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      }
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

  function roomSurfaceName(room, slot, fallbackName) {
    const spec = room.appearance?.[slot];
    if (!spec?.material) return fallbackName;
    if (spec.material === "oakFloor") return "woodFloor";
    if (spec.material === "stoneFloor") return "tile";
    if (spec.material === "plasterWall") return slot === "ceiling" ? "ceiling" : "plaster";
    return fallbackName;
  }
  function roomSurfaceMat(room, slot, fallbackName) {
    const name = roomSurfaceName(room, slot, fallbackName);
    const hex = room.appearance?.[slot]?.tint;
    if (!hex || !/^#[0-9a-fA-F]{6}$/.test(hex)) return material(name);
    const isScannedWall = room.group !== "exampleHome" && slot === "wall";
    const key = `${name}:${hex.toLowerCase()}:${isScannedWall ? "clean" : "tex"}`;
    if (!materials.has(key)) {
      const mat = material(name).clone();
      const tint = new T.Color(hex);
      if (isScannedWall) {
        mat.map = null;
        mat.roughness = 0.88;
      } else if (name === "plaster") tint.multiplyScalar(1.18);
      else if (name === "woodFloor" || name === "tile") tint.multiplyScalar(1.06);
      mat.color.copy(tint);
      materials.set(key, mat);
    }
    return materials.get(key);
  }
  function inwardZSign(pose, rc) {
    const nx = Math.sin(pose.yaw), nz = Math.cos(pose.yaw);
    return (nx * (rc.x - pose.x) + nz * (rc.z - pose.z)) >= 0 ? 1 : -1;
  }
  function createTexturedQuad(width, height, fullW, fullH, x, y, z, inwardSign, tex) {
    const rightDir = inwardSign >= 0 ? -1 : 1;
    const hw = width / 2, hh = height / 2;
    const lx0 = x - rightDir * hw, lx1 = x + rightDir * hw;
    const lyTop = y + hh, lyBot = y - hh;
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.Float32BufferAttribute([
      lx0, lyTop, z,
      lx1, lyTop, z,
      lx1, lyBot, z,
      lx0, lyBot, z,
    ], 3));
    geo.setAttribute("normal", new T.Float32BufferAttribute([
      0, 0, inwardSign, 0, 0, inwardSign, 0, 0, inwardSign, 0, 0, inwardSign
    ], 3));
    const u0 = rightDir * (lx0 / fullW) + 0.5;
    const u1 = rightDir * (lx1 / fullW) + 0.5;
    const vTop = (lyTop / fullH) + 0.5;
    const vBot = (lyBot / fullH) + 0.5;
    geo.setAttribute("uv", new T.Float32BufferAttribute([u0, vTop, u1, vTop, u1, vBot, u0, vBot], 2));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.push(geo);
    const mat = new T.MeshStandardMaterial({ map: tex, roughness: 0.78, metalness: 0.0 });
    return new T.Mesh(geo, mat);
  }
  const photoTexCache = new Map();
  function loadPhotoTex(id, flipY = true) {
    if (!id || !mediaLoader) return Promise.resolve(null);
    const key = `${id}:${flipY ? 1 : 0}`;
    if (!photoTexCache.has(key)) {
      photoTexCache.set(key, mediaLoader(id).then(url => url ? new Promise(resolve => {
        loader.load(url, tex => {
          tex.colorSpace = T.SRGBColorSpace;
          tex.flipY = flipY;
          tex.minFilter = T.LinearFilter;
          resolve(tex);
        }, undefined, () => resolve(null));
      }) : null));
    }
    return photoTexCache.get(key);
  }
  function applyFloorTexture(room, parent, floorMesh, points) {
    if (!room.floorTexture || !mediaLoader || room.group === "exampleHome") return;
    loadPhotoTex(room.floorTexture, false).then(tex => {
      if (!tex || parent !== root) return;
      const xs = points.map(p => p.x), zs = points.map(p => p.z);
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minZ = Math.min(...zs), maxZ = Math.max(...zs);
      const spanX = Math.max(0.1, maxX - minX), spanZ = Math.max(0.1, maxZ - minZ);
      floorMesh.geometry.setAttribute("uv", new T.Float32BufferAttribute(
        points.flatMap(p => [(p.x - minX) / spanX, (p.z - minZ) / spanZ]), 2
      ));
      floorMesh.material = new T.MeshStandardMaterial({ map: tex, roughness: 0.65, metalness: 0.0 });
      if (!loading) redraw();
    });
  }
  function applyWallTexture(room, s, panelInfos, parent, rc) {
    if (!s.texture || !mediaLoader || room.group === "exampleHome") return;
    loadPhotoTex(s.texture, true).then(tex => {
      if (!tex || parent !== root) return;
      const sign = inwardZSign(s.pose, rc);
      const z = sign * (Math.max(0.04, s.size.depth / 2) + 0.004);
      const holder = new T.Group();
      holder.position.set(s.pose.x, s.pose.y, s.pose.z);
      holder.rotation.y = s.pose.yaw;
      for (const p of panelInfos) {
        const quad = createTexturedQuad(p.width, p.height, Math.max(0.01, s.size.width), Math.max(0.01, s.size.height), p.x, p.y, z, sign, tex);
        quad.receiveShadow = true;
        holder.add(quad);
      }
      parent.add(holder);
      if (!loading) redraw();
    });
  }
  function applyFrontTexture(room, f, pose, parent, rc) {
    if (!f.frontTexture || !mediaLoader || room.group === "exampleHome") return;
    loadPhotoTex(f.frontTexture, true).then(tex => {
      if (!tex || parent !== root) return;
      const sign = inwardZSign(pose, rc);
      const z = sign * (f.size.depth / 2 + 0.005);
      const holder = new T.Group();
      holder.position.set(pose.x, pose.y, pose.z);
      holder.rotation.y = pose.yaw;
      const quad = createTexturedQuad(f.size.width, f.size.height, Math.max(0.01, f.size.width), Math.max(0.01, f.size.height), 0, 0, z, sign, tex);
      holder.add(quad);
      parent.add(holder);
      if (!loading) redraw();
    });
  }
  function applyFloorAO(room, parent, points, tris, floor) {
    if (!room.floorAO || !mediaLoader || room.group === "exampleHome") return;
    mediaLoader(room.floorAO).then(url => {
      if (!url || parent !== root) return;
      loader.load(url, tex => {
        if (parent !== root) { tex.dispose(); return; }
        tex.colorSpace = T.SRGBColorSpace;
        tex.flipY = false;
        tex.minFilter = T.LinearFilter;
        const xs = points.map(p => p.x), zs = points.map(p => p.z);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minZ = Math.min(...zs), maxZ = Math.max(...zs);
        const spanX = Math.max(0.1, maxX - minX), spanZ = Math.max(0.1, maxZ - minZ);
        const geo = new T.BufferGeometry();
        geo.setAttribute("position", new T.Float32BufferAttribute(points.flatMap(p => [p.x, floor + 0.004, p.z]), 3));
        geo.setAttribute("uv", new T.Float32BufferAttribute(points.flatMap(p => [(p.x - minX) / spanX, (p.z - minZ) / spanZ]), 2));
        geo.setIndex(tris);
        geo.computeVertexNormals();
        const mat = new T.MeshBasicMaterial({
          map: tex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1
        });
        geometry.push(geo);
        const layer = new T.Mesh(geo, mat);
        layer.renderOrder = 2;
        parent.add(layer);
        if (!loading) redraw();
      });
    });
  }

  const assets = new Map();
  const mediaAssets = new Map();
  const gltf = new T.GLTFLoader(manager);
  const cube = new T.BoxGeometry();
  const plane = new T.PlaneGeometry();
  let root, previous, previousActive, previousPoses;
  let geometry = [], lamps = [], rug;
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
    if (name === "rug") rug = {x:xyz[0], y:xyz[1], z:xyz[2]};
    const obj = mesh(root, cube, material(name, tint), xyz, yaw, name !== "lampGlow");
    obj.scale.set(...size);
    return obj;
  }
  function contact(x, y, z, w, d, yaw) {
    // Raise the contact decal above the living-room pile.
    if (rug && Math.abs(x-rug.x)<1.2 && Math.abs(z-rug.z)<1.5) y = rug.y + .009;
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
  function loadMediaAsset(mediaId) {
    if (!mediaLoader) return Promise.resolve(null);
    if (!mediaAssets.has(mediaId)) {
      mediaAssets.set(mediaId, mediaLoader(mediaId).then(url =>
        url ? gltf.loadAsync(url).then(result => result.scene) : null
      ).catch(error => {
        console.warn("生成模型载入失败", mediaId, error);
        return null;
      }));
    }
    return mediaAssets.get(mediaId);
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
    const rc = roomCenter(room.polygon);
    const fallback = () => {
      buildFurnitureModel(room, f, pose, floor, false, part, contact);
      applyFrontTexture(room, f, pose, root, rc);
    };
    const hasGenerated = !!f.generatedModel && !!mediaLoader;
    const sampleId = f.sampleAsset;
    const libId = f.asset;
    const bundleId = (room.group === "exampleHome" ? sampleId : (sampleId || libId));
    const validBundle = /^[a-z]+$/.test(bundleId || "");
    if (!hasGenerated && !validBundle) return fallback();
    const assetYaw = sampleId ? (f.sampleYaw || 0) : (f.assetYaw || 0);
    const parent = root;
    const {width:w, height:h, depth:d} = f.size;
    const placeholder = part([pose.x,pose.y,pose.z], [w,h,d], pose.yaw, "cabinetWhite");
    const promise = hasGenerated
      ? loadMediaAsset(f.generatedModel).then(asset => asset || (validBundle ? loadAsset(bundleId) : null))
      : loadAsset(bundleId);
    promise.then(asset => {
      if (parent !== root) return;
      placeholder.removeFromParent();
      if (!asset) fallback();
      else {
        const model = asset.clone();
        model.rotation.y = hasGenerated ? 0 : assetYaw;
        model.traverse(obj => {
          if (obj.isMesh) obj.castShadow = obj.receiveShadow = true;
        });
        const bounds = new T.Box3().setFromObject(model);
        const fitSize = bounds.getSize(new T.Vector3());
        if (fitSize.x > 1e-4 && fitSize.y > 1e-4 && fitSize.z > 1e-4) {
          const fit = new T.Group();
          fit.add(model);
          model.position.sub(bounds.getCenter(new T.Vector3()));
          fit.scale.set(w,h,d).divide(fitSize);
          fit.rotation.y = pose.yaw;
          fit.position.set(pose.x,pose.y,pose.z);
          parent.add(fit);
          if (pose.y-h/2 < floor+.08) contact(pose.x, floor+.003, pose.z, w*1.36,d*1.36,pose.yaw);
        } else {
          fallback();
        }
      }
      renderer.shadowMap.needsUpdate = true;
      if (!loading) redraw();
    });
  }

  // Shared parametric surface for folded cloth and turned lamp profiles.
  function surface(cols, rows, point, mat, origin, cast = true) {
    const positions = [], uvs = [], indices = [];
    for (let j=0; j<=rows; j++) {
      for (let i=0; i<=cols; i++) {
        const u=i/cols, v=j/rows;
        positions.push(...point(u,v,j));
        uvs.push(u,v);
        if (i && j) {
          const k=j*(cols+1)+i;
          indices.push(k-cols-2,k-cols-1,k,k-cols-2,k,k-1);
        }
      }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.Float32BufferAttribute(positions,3));
    geo.setAttribute("uv", new T.Float32BufferAttribute(uvs,2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    geometry.push(geo);
    return mesh(root,geo,mat,origin,0,cast);
  }

  function livingDetails(floor, ceiling, poses) {
    const tau = Math.PI*2;
    const linen = material("fabricCream",[.74,.68,.59]);
    for (const side of [-1,1]) {
      surface(112,28,(u,v) => {
        const phase = tau*(6*u+.085*Math.sin(v*4+u*7));
        const x = (u-.5)*(.89-.18*v)+side*(1.63+.05*v);
        const hem = .025+.012*Math.cos(phase);
        const z = .245+(.068+.018*(1-v))*Math.sin(phase)+.014*Math.sin(2*phase);
        return [x,hem+v*(ceiling-floor-.047-hem),z];
      },linen,[6.7,floor,0]);
    }
    part([6.7,ceiling-.038,.205],[4.36,.076,.37],0,"cabinetWhite");
    if (poses) return;
    placeDecor(root,{asset:"planter",x:4.47,y:floor,z:.67,scale:4.3});

    const brass = material("brass"), bronze = material("metalDark");
    const glow = material("lampGlow");
    const shade = material("fabricCream",[.93,.86,.71]);
    shade.emissive.setHex(0xffbe79);
    shade.emissiveMap = shade.map;
    shade.emissiveIntensity = .58;
    function turn(x,z,profile,mat,flutes=0) {
      surface(flutes ? 192 : 64,profile.length-1,(u,v,j)=>{
        const [r,y]=profile[j], radius=r*(1+.016*Math.sin(tau*u*flutes));
        return [radius*Math.sin(tau*u),y,radius*Math.cos(tau*u)];
      },mat,[x,floor,z],false);
    }
    // Pleated pendant above the dining table, with a recessed diffuser.
    turn(6.3,1.8,[[.084,ceiling-floor-.036],[.084,ceiling-floor]],bronze);
    turn(6.3,1.8,[[.006,1.92],[.006,ceiling-floor]],bronze);
    turn(6.3,1.8,[[.044,1.84],[.044,1.96],[.001,1.96]],brass);
    turn(6.3,1.8,[[.397,1.57],[.407,1.58],[.395,1.62],[.31,1.76],[.18,1.84],[.04,1.86]],linen,48);
    turn(6.3,1.8,[[.001,1.59],[.39,1.59]],glow);
    turn(6.3,1.8,[[.403,1.565],[.403,1.58]],brass);

    // Two clothbound volumes on the example coffee table.
    for (const [y,yaw,cover] of [[.469,.07,"metalDark"],[.508,.20,"woodDark"]]) {
      part([7.43,y,6.91],[.258,.03,.305],yaw,"cabinetWhite");
      for (const side of [-1,1]) {
        part([7.43,y+side*.017,6.91],[.266,.004,.312],yaw,cover);
      }
      part([7.43+.13*Math.cos(yaw),y,6.91-.13*Math.sin(yaw)],[.006,.035,.31],yaw,cover);
    }

    // A slender reading lamp beside the sofa.
    const x=6.17,z=8.81;
    turn(x,z,[[.19,0],[.19,.026],[.17,.037],[.001,.037]],bronze);
    turn(x,z,[[.016,.032],[.016,1.49]],brass);
    turn(x,z,[[.001,1.27],[.245,1.27],[.177,1.62],[.001,1.62]],shade,48);
    turn(x,z,[[.247,1.267],[.247,1.28]],brass);
    turn(x,z,[[.18,1.61],[.18,1.622]],brass);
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
      const slot = top ? "ceiling" : "floor";
      const name = top ? "ceiling" : /厨|卫|厕|浴/.test(room.name) ? "tile" : "woodFloor";
      const surface = mesh(root, geo, roomSurfaceMat(room, slot, name), [0,0,0], 0);
      if (!top && room.floorTexture && !poses) applyFloorTexture(room, root, surface, points);
      lightSurface(room, surface, top ? 1 : 0, poses);
    }
    if (!poses && !room.floorTexture) applyFloorAO(room, root, points, tris, floor);
    const rc = roomCenter(points);
    const apertures = room.surfaces.filter(s => s.kind !== "wall");
    const wallMat = roomSurfaceMat(room, "wall", "plaster");
    for (const s of room.surfaces) {
      const {width:w, height:h, depth:d} = s.size;
      const local = (x,y,size,name) => {
        const p = surfaceToWorld(s,x,y,0);
        return part([p.x,p.y,p.z], size, s.pose.yaw, name);
      };
      if (s.kind === "wall") {
        const panelInfos = [];
        for (const p of wallPanels(s, apertures)) {
          const width = p.x1-p.x0, height = p.y1-p.y0, x = (p.x0+p.x1)/2;
          const y = (p.y0+p.y1)/2;
          panelInfos.push({width, height, x, y});
          const panel = local(x, y, [width,height,Math.max(.08,d)], "plaster");
          panel.material = wallMat;
          // Adjacent rooms share a wall plane but have different light maps.
          // Each room owns only its inward half of the wall thickness.
          if (room.group === "exampleHome") {
            const inward = pointInPoly(points, panel.position.x+.1*Math.sin(s.pose.yaw),
              panel.position.z+.1*Math.cos(s.pose.yaw)) ? 1 : -1;
            panel.scale.z *= .5;
            panel.translateZ(inward*panel.scale.z/2);
          }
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
        if (!poses && s.texture) applyWallTexture(room, s, panelInfos, root, rc);
      } else {
        const window = s.kind === "window";
        const frame = window ? "metalDark" : "woodLight";
        for (const x of [-w/2,w/2]) local(x,-.014,[.055,h-.028,.15],frame);
        local(0,h/2,[w+.055,.055,.15],frame);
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
    const living = room.group === "exampleHome" && room.id === "exLiving";
    const lights = buildRoomDecor(room, floor, ceiling, part, contact, () => {}, living);
    if (living) livingDetails(floor,ceiling,poses);
    for (const pos of lights) lamps.push({room, pos});
    if (!poses) for (const item of room.sampleDecor || []) placeDecor(root, item);
    for (const f of room.furniture) furnish(room, f, poses?.[f.id] || f.pose, floor);
  }

  const reading = new T.SpotLight(0xffc485,0,2.5,1.22,.9);
  reading.position.set(6.17,1.44,8.81);
  reading.target.position.set(6.02,1.23,9.58);
  scene.add(reading,reading.target);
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
  // Use a stable drawing buffer while navigating. On slower devices skip
  // the AO passes during input, but never stretch a tiny navigation frame.
  const fullPost = composer && /GeForce RTX|Radeon RX/.test(device);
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
    rug = null;
    litRoom = null;
    presented = false;
    root = previous = previousActive = previousPoses = null;
    outline.visible = false;
  }
  overlay.parentElement.insertBefore(canvas, overlay);
  return {
    isInterior: true,
    deviceName,
    invalidate,
    show(on) { canvas.hidden = !on; },
    render(w,h,ratio,rooms,active,selected,poses,current,walk,fast) {

      const interactive = fast ?? (!fullPost && composer && moving(walk));
      // The frame server supplies an exact pixel size; browser targets use
      // device pixels with limits on both dimensions and total allocation.
      const scale = fast !== undefined ? 1 : Math.min(ratio, compact ? 1.35 : 2,
        2880/Math.max(w,h), Math.sqrt((compact ? 1600000 : 4100000)/(w*h)));
      const post = composer && !interactive;
      const width = Math.round(w*scale), height = Math.round(h*scale);
      if (canvas.width !== width || canvas.height !== height) {
        renderer.setSize(width,height,false);
      }
      // Navigation bypasses post-processing. Keep its full-size GPU buffers
      // alive across drag/idle transitions instead of reallocating twice.
      if (post && (postWidth !== width || postHeight !== height)) {
        composer.setSize(width,height);
        postWidth = width;
        postHeight = height;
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
        const isExample = rooms.some(r => r.group === "exampleHome");
        if (isExample) {
          sun.position.copy(center).add(new T.Vector3(1.95,3.8,-18));
        } else {
          const windows = rooms.flatMap(r => (r.surfaces || []).filter(s => s.kind === "window").map(s => ({ s, r })));
          if (windows.length) {
            windows.sort((a, b) => (b.s.size.width * b.s.size.height) - (a.s.size.width * a.s.size.height));
            const { s: win, r: wr } = windows[0];
            const rc = roomCenter(wr.polygon);
            let nx = Math.sin(win.pose.yaw), nz = Math.cos(win.pose.yaw);
            if ((win.pose.x - rc.x) * nx + (win.pose.z - rc.z) * nz < 0) { nx = -nx; nz = -nz; }
            sun.position.set(center.x + nx * 14, center.y + 5.2, center.z + nz * 14);
          } else {
            sun.position.copy(center).add(new T.Vector3(4.5, 9.5, -6.5));
          }
        }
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
        const hasAO = !!current?.floorAO && !poses;
        reading.intensity = baked && current.id === "exLiving" ? 2.7 : 0;
        fill.intensity = baked ? .46 : (hasAO ? .62 : .72);
        scene.environmentIntensity = baked ? .31 : (hasAO ? .38 : .36);
        const nearby = lamps.filter(l => l.room === current);
        bulbs.forEach((bulb,i) => {
          bulb.intensity = nearby[i] ? (baked ? 9 : 11) : 0;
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
      if (post) composer.render();
      else renderer.render(scene,camera);
    }
  };
}
