import {Pass, FullScreenQuad, WebGLRenderTarget, ShaderMaterial, HalfFloatType, Vector2} from "./three.js";

// GTAO has already rendered view-space normals and depth at full resolution.
// Gather radiance in linear HDR, before OutputPass applies exposure and ACES.
const vertexShader = `
  varying vec2 uv0;
  void main() {
    uv0 = uv;
    gl_Position = vec4(position.xy,0.,1.);
  }
`;
const common = `
  varying vec2 uv0;
  uniform sampler2D colorMap, depthMap, normalMap;
  uniform mat4 projection, inverseProjection;
  uniform vec2 pixel;
  float depthAt(vec2 uv) {
    float z = texture2D(depthMap,uv).x*2.-1.;
    return 1./(inverseProjection[2].w*z + inverseProjection[3].w);
  }
  vec3 positionAt(vec2 uv,float d) {
    return vec3((2.*uv-1.)*vec2(inverseProjection[0].x,inverseProjection[1].y),-1.)*d;
  }
  vec3 normalAt(vec2 uv) { return texture2D(normalMap,uv).xyz*2.-1.; }
  float fadeEdge(vec2 uv) {
    vec2 d = min(uv,1.-uv);
    return smoothstep(0.,.055,min(d.x,d.y));
  }
`;

const trace = common + `
  vec2 projectPoint(vec3 p) {
    return .5-.5*p.xy*vec2(projection[0].x,projection[1].y)/p.z;
  }

  // Approximate a single diffuse bounce with a spiral of surface samples.
  // Reject back faces and attenuate across depth discontinuities.
  vec3 bounce(vec3 p,vec3 n) {
    vec2 radius = min(1.35/-p.z,.56)*.5*vec2(projection[0].x,projection[1].y);
    float angle = 1.5707963*mod(floor(gl_FragCoord.x)+2.*floor(gl_FragCoord.y),4.);
    vec2 axis = vec2(cos(angle),sin(angle));
    vec3 light = vec3(0.);
    for (int i=0; i<28; i++) {
      float t = (float(i)+.7)/28.;
      vec2 q = uv0 + axis*radius*t;
      axis = mat2(-.737369,.67549,-.67549,-.737369)*axis;
      vec3 v = positionAt(q,depthAt(q))-p;
      float r2 = dot(v,v);
      vec3 l = v*inversesqrt(r2+.0001);
      float facing = max(0.,dot(n,l)-.035)*max(0.,-dot(normalAt(q),l));
      float weight = facing*fadeEdge(q)*(1.-smoothstep(.1,2.8,r2));
      light += min(vec3(3.), texture2D(colorMap,q).rgb)*weight;
    }
    return light*(4./28.);
  }

  // March a view-space ray, then refine the first depth crossing. Fading
  // unreliable hits leaves the underlying PBR environment reflection intact.
  vec3 reflection(vec3 p,vec3 n,float rough) {
    vec3 ray = reflect(normalize(p),n);
    vec3 start = p+n*.018;
    float prev = 0.;
    for (int i=1; i<=40; i++) {
      float t = float(i)*(.036+.0038*float(i));
      vec3 point = start+t*ray;
      if (point.z>-.06) break;
      vec2 q = projectPoint(point);
      if (fadeEdge(q)<=0.) break;
      float gap = -point.z-depthAt(q);
      if (gap>0. && gap<.10+.055*t) {
        for (int j=0;j<5;j++) {
          float mid = (t+prev)*.5;
          vec3 test = start+mid*ray;
          if (-test.z>depthAt(projectPoint(test))) t=mid;
          else prev=mid;
        }
        point = start+t*ray;
        q = projectPoint(point);
        float error = abs(-point.z-depthAt(q));
        float confidence = fadeEdge(q)*(1.-smoothstep(.015,.095,error))
                         * smoothstep(.02,.25,-dot(ray,normalAt(q)));
        vec2 spread = rough*rough*min(t/-point.z,.9)*.09*vec2(projection[0].x,projection[1].y);
        vec3 sum = vec3(0.);
        vec2 disk = vec2(1.,0.);
        for (int j=0;j<12;j++) {
          vec2 tap = q+disk*spread*sqrt((float(j)+.5)/12.);
          sum += min(vec3(4.),texture2D(colorMap,tap).rgb);
          disk = mat2(-.737369,.67549,-.67549,-.737369)*disk;
        }
        float fresnel = .052+.55*pow(1.-clamp(dot(n,normalize(-p)),0.,1.),5.);
        return (sum/12.)*confidence*fresnel*(1.-smoothstep(.24,.62,rough));
      }
      prev=t;
    }
    return vec3(0.);
  }

  void main() {
    float d = depthAt(uv0);
    if (d>80.) { gl_FragColor=vec4(0.); return; }
    vec3 p = positionAt(uv0,d), n = normalAt(uv0);
    vec4 src = texture2D(colorMap,uv0);
    vec3 indirect = bounce(p,n)*sqrt(clamp(src.rgb,vec3(.015),vec3(.8)));
    if (src.a<.62) indirect += reflection(p,n,src.a);
    gl_FragColor = vec4(indirect,d);
  }
`;

const resolve = common + `
  uniform sampler2D indirectMap;
  void main() {
    vec3 src = texture2D(colorMap,uv0).rgb;
    float d = depthAt(uv0);
    vec3 n = normalAt(uv0);
    vec3 sum = vec3(0.);
    float weights = .0001;
    vec2 base = floor(uv0/pixel)+.5;
    for (int y=-1;y<=1;y++) for (int x=-1;x<=1;x++) {
      vec2 q = (base+vec2(float(x),float(y)))*pixel;
      vec4 s = texture2D(indirectMap,q);
      vec2 delta = (q-uv0)/pixel;
      float w = exp2(-.7*dot(delta,delta)-abs(s.a-d)*75./max(1.,d));
      w *= smoothstep(.76,.98,dot(n,normalAt(q)));
      sum += s.rgb*w;
      weights += w;
    }
    gl_FragColor = vec4(src+sum/weights,1.);
  }
`;

export class IndirectPass extends Pass {
  constructor(camera,ao) {
    super();
    this.target = new WebGLRenderTarget(1,1,{type:HalfFloatType,depthBuffer:false});
    this.uniforms = {
      colorMap:{value:null}, normalMap:{value:ao.normalTexture}, depthMap:{value:ao.depthTexture},
      projection:{value:camera.projectionMatrix}, inverseProjection:{value:camera.projectionMatrixInverse},
      pixel:{value:new Vector2()}
    };
    const quad = (fragmentShader,uniforms) => new FullScreenQuad(new ShaderMaterial({
      uniforms,vertexShader,fragmentShader,depthTest:false,depthWrite:false
    }));
    this.trace = quad(trace,this.uniforms);
    this.resolve = quad(resolve,{...this.uniforms,indirectMap:{value:this.target.texture}});
  }
  setSize(width,height) {
    const w=Math.ceil(width/2), h=Math.ceil(height/2);
    this.target.setSize(w,h);
    this.uniforms.pixel.value.set(1/w,1/h);
  }
  render(renderer,write,read) {
    this.uniforms.colorMap.value = read.texture;
    renderer.setRenderTarget(this.target);
    this.trace.render(renderer);
    renderer.setRenderTarget(write);
    this.resolve.render(renderer);
  }
  dispose() {
    this.target.dispose();
    for (const quad of [this.trace,this.resolve]) {
      quad.material.dispose();
      quad.dispose();
    }
  }
}
