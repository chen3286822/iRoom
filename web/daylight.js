import {Vector3, CubeCamera, WebGLCubeRenderTarget, HalfFloatType, LinearMipmapLinearFilter} from "./three.js";

// Each room gets its own window uniforms. Share geometry, textures and shader
// programs across instances, but never write a room's lights into a cached GLB.
export function createWindowLighting(useProbes) {
  const variants = new Map();
  const lights = new Map();
  const probes = new Map();

  function probeFor(room) {
    if (!useProbes) return null;
    if (probes.has(room)) return probes.get(room);
    // Keep startup and GPU memory bounded on very large scans.
    if (probes.size >= 10) return null;
    const floor = roomFloor(room);
    const wall = room.surfaces.find(s => s.kind === "wall");
    const top = wall ? wall.pose.y + wall.size.height/2 : floor+2.8;
    const xs = room.polygon.map(p=>p.x), zs = room.polygon.map(p=>p.z);
    const lo = new Vector3(Math.min(...xs),floor,Math.min(...zs));
    const hi = new Vector3(Math.max(...xs),top,Math.max(...zs));
    const center = lo.clone().lerp(hi,.5);
    if (!pointInPoly(room.polygon,center.x,center.z)) return null;
    const probe = {
      probeMin:{value:lo}, probeMax:{value:hi}, probeMap:{value:null}, probeReady:{value:0}
    };
    probes.set(room,probe);
    return probe;
  }

  const targets = [];
  function capture(renderer,scene) {
    // Capture all rooms before binding any of the results. This prevents
    // framebuffer feedback and makes lighting independent of capture order.
    for (const probe of probes.values()) {
      probe.probeReady.value = 0;
      probe.probeMap.value = null;
    }
    let i = 0;
    for (const probe of probes.values()) {
      const target = targets[i++] ??= new WebGLCubeRenderTarget(128,{
        type:HalfFloatType,generateMipmaps:true,minFilter:LinearMipmapLinearFilter
      });
      const camera = new CubeCamera(.06,50,target);
      camera.position.copy(probe.probeMin.value).lerp(probe.probeMax.value,.5);
      camera.update(renderer,scene);
    }
    i = 0;
    for (const probe of probes.values()) {
      probe.probeMap.value = targets[i++].texture;
      probe.probeReady.value = 1;
    }
  }

  function windows(room) {
    if (!lights.has(room)) {
      const openings = room.surfaces.filter(s => s.kind === "window" &&
        s.size.width > 0 && s.size.height > 0)
        .sort((a,b) => b.size.width*b.size.height - a.size.width*a.size.height)
        .slice(0, 3);
      lights.set(room, openings.map(({pose:p, size:s}) => ({
        center: new Vector3(p.x,p.y,p.z),
        axis: new Vector3(Math.cos(p.yaw),0,-Math.sin(p.yaw)),
        extent: new Vector3(s.width/2,s.height/2,s.width*s.height)
      })));
    }
    return lights.get(room);
  }

  function adapt(room, source) {
    if (!source?.isMeshStandardMaterial || source.transparent || source.emissiveMap) return source;
    const key = room.id + "/" + source.uuid;
    if (variants.has(key)) return variants.get(key);
    const mat = source.clone();
    const probe = probeFor(room);
    const openings = windows(room);
    const fabric = /^(curtain|linen|sage|rust|sand|twill|silk|flax|wool|rug|fabric.*|.*_pillow)$/i.test(mat.name);
    const floor = /^(woodFloor|tile|photoFloor)$/.test(mat.name);
    const finish = source.name === "plaster" && source.map ? "plaster" :
      fabric ? "cloth" : floor ? "floor" : "solid";
    mat.customProgramCacheKey = () => "daylight-" + openings.length + finish + !!probe;
    mat.onBeforeCompile = shader => {
      if (probe) Object.assign(shader.uniforms,probe);
      const count = openings.length;
      if (count) {
        shader.uniforms.roomWindows = {value: openings};
        shader.uniforms.skyGain = {value: source.lightMap ? .24 : source.name.startsWith("photo") ? .42 : 1};
      }
      shader.vertexShader = "varying vec3 roomPoint;\n" + shader.vertexShader.replace(
        "#include <project_vertex>",
        "#include <project_vertex>\nroomPoint = (modelMatrix * vec4(transformed, 1.0)).xyz;");
      shader.fragmentShader = `
        varying vec3 roomPoint;
        #define WINDOW_COUNT ${count}
        #define FINISH_${finish}
        #define ROOM_PROBE ${probe ? 1 : 0}
        #if ROOM_PROBE
          uniform vec3 probeMin, probeMax;
          uniform samplerCube probeMap;
          uniform float probeReady;
        #endif
        #if WINDOW_COUNT > 0
          struct RoomWindow { vec3 center; vec3 axis; vec3 extent; };
          uniform RoomWindow roomWindows[WINDOW_COUNT];
          uniform float skyGain;
        #endif
      ` + shader.fragmentShader
        .replace("#include <shadowmap_pars_fragment>", softSun)
        .replace("#include <map_fragment>", `
          #include <map_fragment>
          #ifdef FINISH_plaster
            diffuseColor.rgb = mix(diffuseColor.rgb, diffuse*.55, .79);
          #endif
        `)
        .replace("#include <opaque_fragment>", daylight);
    };
    if (mat.name === "Curtain") {
      // Diffuse transmission through the linen softens the backlit folds.
      mat.emissive.copy(mat.color).multiplyScalar(.16);
    }
    variants.set(key, mat);
    return mat;
  }

  return {
    capture,
    apply(room, object) {
      object.traverse(node => {
        if (!node.isMesh) return;
        node.material = Array.isArray(node.material)
          ? node.material.map(m => adapt(room,m)) : adapt(room,node.material);
      });
    },
    dispose() {
      for (const target of targets) target.dispose();
      targets.length = 0;
      probes.clear();
      for (const mat of variants.values()) mat.dispose();
      variants.clear();
      lights.clear();
    }
  };
}

// Sun shadow bounds span 20 m with 49.8 m depth. Sample the blocker gap
// to widen distant penumbrae. Fixed disk offsets avoid temporal noise.
const softSun = `
  #include <shadowmap_pars_fragment>
  #ifdef USE_SHADOWMAP
    float roomShadow(sampler2D depths, vec2 size, float strength, float bias,
                     float radius, vec4 coord) {
      if (size.x < 2048.) return getShadow(depths,size,strength,bias,radius,coord);
      vec3 p = coord.xyz/coord.w;
      if (any(lessThan(p,vec3(0.))) || any(greaterThan(p,vec3(1.)))) return 1.;
      p.z += bias;
      mat2 spin = mat2(-.737369,.67549,-.67549,-.737369);
      vec2 axis = vec2(1.,0.);
      float gap = 0., count = 0.;
      for (int i=0;i<9;i++) {
        vec2 uv = p.xy + .0022*sqrt(float(i)/8.)*axis;
        float dz = p.z-unpackRGBAToDepth(texture2D(depths,uv));
        gap += max(dz,0.);
        count += step(.00001,dz);
        axis = spin*axis;
      }
      if (count < .5 || count > 8.5)
        return getShadow(depths,size,strength,bias,radius,coord);
      float spread = clamp(.005*49.8/20.*gap/count,1.25/size.x,.0022);
      float visibility = 0.;
      for (int i=0;i<32;i++) {
        vec2 uv = p.xy + spread*sqrt((float(i)+.5)/32.)*axis;
        visibility += texture2DCompare(depths,uv,p.z);
        axis = spin*axis;
      }
      return mix(1.,visibility/32.,strength);
    }
    #define getShadow roomShadow
  #endif
`;

// Approximate diffuse sky irradiance by projected solid angle. Only the
// direct sun uses the shadow map. Integrate a softened window silhouette
// along the reflection ray for rough flooring, before tone mapping and AO.
const daylight = `
  vec3 roomN = normalize(normal * mat3(viewMatrix));
  vec3 roomV = normalize(cameraPosition - roomPoint);
  float edgeView = 1.0 - saturate(dot(roomN,roomV));
  vec3 reflectedRay = reflect(-roomV,roomN);
  #if ROOM_PROBE
    if (probeReady > .5) {
      // Parallax-correct the reflection by intersecting the room bounds.
      vec3 bound = mix(probeMin,probeMax,step(vec3(0.),reflectedRay));
      vec3 dist = abs(bound-roomPoint)/max(abs(reflectedRay),vec3(.0001));
      vec3 sampleDir = roomPoint + reflectedRay*min(dist.x,min(dist.y,dist.z))
                       - .5*(probeMin+probeMax);
      float r = material.roughness;
      vec3 localSpec = textureLod(probeMap,sampleDir,1.5+5.*r).rgb;
      float gloss = 1.-smoothstep(.33,.85,r);
      vec3 fresnel = mix(material.specularColor,vec3(.62),pow(edgeView,5.));
      outgoingLight += min(localSpec,vec3(3.))*fresnel*gloss*.54;
      vec3 irradiance = textureLod(probeMap,roomN,6.6).rgb;
      outgoingLight += material.diffuseColor*min(irradiance,vec3(1.))*.11;
    }
  #endif
  #if WINDOW_COUNT > 0
    vec3 skyColor = vec3(.78,.88,1.0);
    for (int wi=0; wi<WINDOW_COUNT; wi++) {
      RoomWindow aperture = roomWindows[wi];
      vec3 delta = aperture.center - roomPoint;
      vec3 axis = aperture.axis;
      vec3 planeN = vec3(-axis.z,0.,axis.x);
      float area = aperture.extent.z;
      float dist2 = max(dot(delta,delta),.001);
      vec3 L = delta * inversesqrt(dist2);
      float flux = area * abs(dot(planeN,L)) / (dist2 + .38*area);
      float wrap = .10 + .90 * max(dot(roomN,L),0.);
      outgoingLight += skyGain * skyColor * material.diffuseColor * flux * wrap * 1.55;
      #ifdef FINISH_floor
        float den = dot(reflectedRay,planeN);
        float travel = dot(delta,planeN) * sign(den) / max(abs(den),.001);
        vec3 offset = reflectedRay*travel - delta;
        vec2 hit = vec2(dot(offset,axis),offset.y);
        float blur = .035 + abs(travel)*.42*pow(material.roughness,2.);
        vec2 d = abs(hit) - aperture.extent.xy;
        vec2 mask = 1. - smoothstep(vec2(-blur),vec2(blur),d);
        float energy = area/(area+blur*blur*4.);
        float spec = .035 + .58*pow(edgeView,5.);
        outgoingLight += skyColor * mask.x*mask.y * spec*energy*1.8*step(.01,travel);
      #endif
    }
  #endif
  #ifdef FINISH_cloth
    // World-scale yarn. Fade subpixel frequencies instead of aliasing in motion.
    vec2 yarn = vec2(roomPoint.x + roomPoint.z, roomPoint.y + roomPoint.z*.63)*350.;
    vec2 visibleYarn = 1. - smoothstep(vec2(.2),vec2(.49),fwidth(yarn));
    outgoingLight *= 1. + .065*dot(sin(6.283185*yarn),visibleYarn);
    outgoingLight += (.035 + .18*outgoingLight)*pow(edgeView,3.);
  #endif
  #include <opaque_fragment>
  // Opaque materials can carry their actual per-pixel finish into SSR.
  gl_FragColor.a = material.roughness;
`;
