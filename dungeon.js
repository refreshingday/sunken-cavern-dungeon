import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { SMAAPass } from 'three/addons/postprocessing/SMAAPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

// ---- height-aware fog (patched into every built-in material): exp2 distance fog + a pale mist layer hugging the water ----
THREE.ShaderChunk.fog_pars_vertex = '#ifdef USE_FOG\n varying float vFogDepth; varying float vFogY;\n#endif';
THREE.ShaderChunk.fog_vertex = '#ifdef USE_FOG\n vFogDepth = - mvPosition.z; vFogY = ( inverse( viewMatrix ) * mvPosition ).y;\n#endif';
THREE.ShaderChunk.fog_pars_fragment = '#ifdef USE_FOG\n uniform vec3 fogColor; uniform float fogDensity; varying float vFogDepth; varying float vFogY;\n#endif';
THREE.ShaderChunk.fog_fragment = `#ifdef USE_FOG
  float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );
  float mistH = smoothstep( 5.0, -15.0, vFogY );
  float mistF = mistH * ( 1.0 - exp( - vFogDepth * 0.013 ) ) * 0.5;
  vec3 fogC = mix( fogColor, vec3( 0.05, 0.17, 0.36 ), mistH * 0.75 );
  gl_FragColor.rgb = mix( gl_FragColor.rgb, fogC, clamp( fogFactor + mistF, 0.0, 1.0 ) );
#endif`;
const NOISE_GLSL = `
float h21(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1., 0.)), f.x), mix(h21(i + vec2(0., 1.)), h21(i + vec2(1., 1.)), f.x), f.y); }
`;
const FOG_U = () => THREE.UniformsUtils.clone(THREE.UniformsLib.fog);
const TIME = { value: 0 };     // shared clock uniform for every animated shader
const WATER_Y = -14;

// ======================= renderer / scene =======================
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.95;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const FOG = 0x0b1a3a;
scene.background = new THREE.Color(FOG);
scene.fog = new THREE.FogExp2(FOG, 0.0082);
const camera = new THREE.PerspectiveCamera(58, innerWidth / innerHeight, 0.1, 400);
const aniso = renderer.capabilities.getMaxAnisotropy();

// ---- AI-generated tileable textures (OpenAI images) ----
const loader = new THREE.TextureLoader();
const baseTex = {};
await Promise.all(['floor', 'wall', 'rock', 'vine'].map(async n => {
  const t = await loader.loadAsync(`./tex/${n}.png`);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = aniso; baseTex[n] = t;
}));
const vineHang = await loader.loadAsync('./tex/vine_hang.png');
// height maps baked from the albedo (joints low, blocks pillowed): they shade every course of stone
const hTex = {};
await Promise.all(['floor', 'wall'].map(async n => { const t = await loader.loadAsync(`./tex/${n}_h.png`); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = aniso; hTex[n] = t; }));
const RELIEF = { value: 0.07 };     // joint depth in world units (the normal maps below now carry most of the bumps)
// tangent-space normal maps, derived from the same height maps (Sobel, OpenGL convention: +v is up the image)
const nTex = {};
for (const n of ['floor', 'wall']) {
  const img = hTex[n].image, W = img.width, H = img.height, c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const src = g.getImageData(0, 0, W, H), hs = new Float32Array(W * H), out = g.createImageData(W, H), K = n === 'floor' ? 3.2 : 2.8;
  for (let i = 0; i < W * H; i++) hs[i] = src.data[i * 4] / 255;
  const at = (x, y) => hs[((y + H) % H) * W + ((x + W) % W)];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const dx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
    const dy = (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1)) - (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1));
    let nx = -dx * K, ny = -dy * K, nz = 1; const l = Math.hypot(nx, ny, nz); nx /= l; ny /= l; nz /= l;
    const o = (y * W + x) * 4; out.data[o] = (nx * 0.5 + 0.5) * 255; out.data[o + 1] = (ny * 0.5 + 0.5) * 255; out.data[o + 2] = (nz * 0.5 + 0.5) * 255; out.data[o + 3] = 255;
  }
  g.putImageData(out, 0, 0);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = aniso; t.colorSpace = THREE.NoColorSpace; nTex[n] = t;
}
const NSCALE = new THREE.Vector2(1, 1);
const nCache = {};
function NT(name, rx = 1, ry = 1) {
  const k = `${name}|${rx.toFixed(2)}|${ry.toFixed(2)}`; if (nCache[k]) return nCache[k];
  const t = nTex[name].clone(); t.repeat.set(rx, ry); t.needsUpdate = true; return (nCache[k] = t);
}
window.__texReady = true;

// ======================= helpers =======================
const rnd = (() => { let s = 11; return () => (s = (s * 16807) % 2147483647) / 2147483647; })();
const hash = (x, y, z) => { const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453; return s - Math.floor(s); };
const sm = t => t * t * (3 - 2 * t);
function vnoise(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z), xf = sm(x - xi), yf = sm(y - yi), zf = sm(z - zi);
  const l = (a, b, t) => a + (b - a) * t;
  return l(l(l(hash(xi, yi, zi), hash(xi + 1, yi, zi), xf), l(hash(xi, yi + 1, zi), hash(xi + 1, yi + 1, zi), xf), yf),
           l(l(hash(xi, yi, zi + 1), hash(xi + 1, yi, zi + 1), xf), l(hash(xi, yi + 1, zi + 1), hash(xi + 1, yi + 1, zi + 1), xf), yf), zf);
}
const fbm = (x, y, z) => { let a = 0.5, f = 1, s = 0; for (let i = 0; i < 4; i++) { s += a * vnoise(x * f, y * f, z * f); f *= 2; a *= 0.5; } return s; };

const gradient = (() => {
  // four cel bands with hand-placed edges (in N.L): shade | grazing | lit | full.
  // With the moon below, a box shows a different value on its top, its left side and its front.
  const N = 64, d = new Uint8Array(N * 4);
  for (let i = 0; i < N; i++) { const nl = (i + 0.5) / N * 2 - 1, v = nl < -0.15 ? 104 : nl < 0.38 ? 166 : nl < 0.66 ? 216 : 255; d.set([v, v, v, 255], i * 4); }
  const t = new THREE.DataTexture(d, N, 1, THREE.RGBAFormat); t.minFilter = t.magFilter = THREE.NearestFilter; t.needsUpdate = true; return t;
})();
const texCache = {};
function T(name, rx = 1, ry = 1) {
  const k = `${name}|${rx.toFixed(2)}|${ry.toFixed(2)}`; if (texCache[k]) return texCache[k];
  const t = baseTex[name].clone(); t.repeat.set(rx, ry); t.needsUpdate = true; return (texCache[k] = t);
}
// ---- shared toon upgrade: fresnel rim light + lit-from-above tint on everything;
//      rock also gets world-space triplanar texturing and moss on its up-facing planes ----
function patchToon(m, o = {}) {
  const rock = !!o.rock, local = !!o.local, sway = !!o.sway, upN = !!o.upN, plates = !!o.plates, relief = o.relief || null, soft = !!o.soft, rim = (o.rim ?? (rock ? 0.5 : 0.62)).toFixed(3), tri = (o.tri ?? 0.075).toFixed(4);
  m.customProgramCacheKey = () => `toonfx|${rock}|${local}|${sway}|${upN}|${plates}|${rim}|${tri}|${relief ? relief.id : 0}|${soft}`;
  m.onBeforeCompile = s => {
    if (sway) s.uniforms.t = TIME;
    if (plates) s.uniforms.plateMap = { value: o.plates };
    if (relief) { s.uniforms.hMap = { value: relief }; s.uniforms.reliefK = RELIEF; }
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vWPos;' + (sway ? '\nuniform float t;' : '') + (plates ? '\nattribute float aShelf; varying float vShelf;' : ''))
      .replace('#include <begin_vertex>', '#include <begin_vertex>' + (sway ? `
      #ifdef USE_INSTANCING
        transformed.x += sin( t * 1.7 + instanceMatrix[3].x * 0.7 + instanceMatrix[3].z * 0.9 ) * 0.14 * uv.y;
        transformed.z += cos( t * 1.3 + instanceMatrix[3].x * 0.5 - instanceMatrix[3].z * 0.8 ) * 0.08 * uv.y;
      #endif` : ''))
      .replace('#include <project_vertex>', `#include <project_vertex>
      { vec4 wp = vec4( transformed, 1.0 );
      #ifdef USE_INSTANCING
        wp = instanceMatrix * wp;
      #endif
      vWPos = ${local ? 'wp.xyz' : '( modelMatrix * wp ).xyz'};${plates ? ' vShelf = aShelf;' : ''} }`);
    let f = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vWPos;\n' + (plates ? 'uniform sampler2D plateMap; varying float vShelf;\n' : '') + (relief ? 'uniform sampler2D hMap; uniform float reliefK;\n' : '') + NOISE_GLSL);
    if (upN) f = f.replace('#include <normal_fragment_begin>', 'float faceDirection = 1.0; vec3 normal = normalize( mat3( viewMatrix ) * vec3( 0.0, 1.0, 0.0 ) ); vec3 nonPerturbedNormal = normal;');
    if (rock) f = f.replace('#include <map_fragment>', `
      vec3 gN = normalize( cross( dFdx( vWPos ), dFdy( vWPos ) ) );
      vec3 bw = pow( abs( gN ), vec3( 4.0 ) ); bw /= ( bw.x + bw.y + bw.z );
      vec3 rt = ( texture2D( map, vWPos.zy * ${tri} ) * bw.x + texture2D( map, vWPos.xz * ${tri} ) * bw.y + texture2D( map, vWPos.xy * ${tri} ) * bw.z ).rgb;
      float rl = dot( rt, vec3( 0.30, 0.55, 0.15 ) ), rk = smoothstep( 0.012, 0.115, rl );
      vec3 ramp = mix( vec3( 0.035, 0.050, 0.100 ), vec3( 0.16, 0.22, 0.38 ), smoothstep( 0.0, 0.55, rk ) );     // painted navy: deep creases -> slate -> pale chipped edges
      ramp = mix( ramp, vec3( 0.48, 0.57, 0.72 ), smoothstep( 0.55, 1.0, rk ) );
      ramp = max( ramp + ( rt - rl ) * 1.6, vec3( 0.0 ) );                                                         // keep the texture's moss / teal-vein hues
      diffuseColor.rgb = vec3( dot( diffuseColor.rgb, vec3( 0.3333 ) ) * 1.25 ) * ramp;
      float macroV = 0.8 + 0.4 * vnoise2( vWPos.xz * 0.045 + vWPos.y * 0.06 );
      float strataV = 0.88 + 0.24 * vnoise2( vec2( vWPos.y * 0.85 + vnoise2( vWPos.xz * 0.07 ) * 4.0, 1.7 ) );
      diffuseColor.rgb *= macroV * strataV;${plates ? `
      vec2 pUV = vec2( atan( vWPos.z, vWPos.x ) / 6.2831853 + 0.5, ( vWPos.y + 50.0 ) / 160.0 );
      float uB = fract( pUV.x + 0.5 );                                           // second parametrisation: clean derivatives across the atan seam
      vec2 pdx = vec2( dFdx( pUV.x ), dFdx( pUV.y ) ), pdy = vec2( dFdy( pUV.x ), dFdy( pUV.y ) ), bd = vec2( dFdx( uB ), dFdy( uB ) );
      if ( abs( pdx.x ) + abs( pdy.x ) > abs( bd.x ) + abs( bd.y ) ) { pdx.x = bd.x; pdy.x = bd.y; }
      vec4 pl = textureGrad( plateMap, pUV, pdx, pdy );
      float plE = pl.g * 0.25;                                                   // distance to the plate's border, in cells
      float plUp = textureGrad( plateMap, pUV + vec2( 0.0, 0.0025 ), pdx, pdy ).g * 0.25 - plE;
      float crack = smoothstep( 0.02, 0.075, plE );
      float bevel = ( 1.0 - smoothstep( 0.075, 0.2, plE ) ) * clamp( - plUp * 22.0, -1.0, 1.0 );     // top edges catch the light, bottom edges fall into shade
      diffuseColor.rgb *= ( 0.58 + 0.8 * pl.r ) * mix( 0.34, 1.0, crack ) * ( 1.0 + 0.45 * bevel ) * mix( vec3( 0.92, 0.98, 1.08 ), vec3( 1.08, 1.02, 0.93 ), fract( pl.r * 7.31 ) );` : ''}`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
      { vec3 wNm = inverseTransformDirection( normal, viewMatrix );
        float mossN = vnoise2( vWPos.xz * 0.21 ) * 0.6 + vnoise2( vWPos.xz * 0.83 + 7.0 ) * 0.4;
        ${plates ? `float mossMask = smoothstep( 0.50, 0.68, vnoise2( vWPos.xz * 0.045 + 23.0 ) * 0.65 + vnoise2( vWPos.xz * 0.13 + vWPos.y * 0.05 ) * 0.35 );
        float moss = smoothstep( 0.55, 0.78, vShelf + ( vnoise2( vWPos.xz * 0.9 + 7.0 ) - 0.5 ) * 0.5 ) * mossMask;
        diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.10, 0.24, 0.12 ) * ( 0.6 + 0.8 * vnoise2( vWPos.xz * 1.3 + 3.0 ) ), moss * 0.85 );`
        : `float moss = smoothstep( 0.5, 0.86, wNm.y ) * smoothstep( 0.34, 0.6, mossN );
        diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.14, 0.32, 0.12 ) * ( 0.65 + 0.7 * vnoise2( vWPos.xz * 2.3 ) ), moss * 0.85 );`} }`);
    if (!rock && (relief || soft)) f = f.replace('#include <map_fragment>', '#include <map_fragment>' + (soft ? `
      diffuseColor.rgb = mix( diffuse * vec3( 0.150, 0.196, 0.228 ), diffuseColor.rgb, 0.36 );     // dressed stone: only a ghost of the block pattern` : '') + (relief ? `
      // joints sink into shade (the bevel itself now comes from the normal map, lit by the real lights: no second, fixed-direction emboss)
      diffuseColor.rgb *= mix( 0.66, 1.0, smoothstep( 0.05, 0.6, texture2D( hMap, vMapUv ).r ) );` : ''));
    s.fragmentShader = f.replace('vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;', `
      vec3 wN = inverseTransformDirection( normal, viewMatrix );
      float upF = smoothstep( -0.35, 0.9, wN.y );
      vec3 lit = ( reflectedLight.directDiffuse + reflectedLight.indirectDiffuse ) * mix( vec3( 0.80, 0.86, 1.0 ), vec3( 1.1, 1.07, 0.98 ), upF );${rock ? `
      lit *= mix( 0.58, 1.16, smoothstep( -0.6, 0.7, wN.y ) );                   // chiselled rock: tops catch the sky, overhangs fall into shade` : ''}
      float fres = pow( 1.0 - saturate( dot( normal, normalize( vViewPosition ) ) ), 3.2 );
      vec3 rimC = vec3( 0.30, 0.72, 1.0 ) * fres * ${rim} * ( 1.0 - 0.85 * smoothstep( 0.55, 1.0, wN.y ) ) * ( 0.18 + diffuseColor.rgb );
      vec3 outgoingLight = lit + totalEmissiveRadiance + rimC;`);
  };
  return m;
}
const matCache = new Map();
function M(name, rx, ry, color = 0xffffff, side = THREE.FrontSide, local = false) {
  const k = `${name}|${rx.toFixed(2)}|${ry.toFixed(2)}|${color}|${side}|${local}`; if (matCache.has(k)) return matCache.get(k);
  const m = patchToon(new THREE.MeshToonMaterial({ map: T(name, rx, ry), color, gradientMap: gradient, side, emissive: name === 'rock' ? 0x050b1c : 0x000000, ...(nTex[name] ? { normalMap: NT(name, rx, ry), normalScale: NSCALE } : {}) }), { rock: name === 'rock', local, relief: hTex[name] });
  if (name !== 'rock') m.userData.rep = [rx, ry];
  matCache.set(k, m); return m;
}
const flat = (color, extra = {}) => patchToon(new THREE.MeshToonMaterial({ color, gradientMap: gradient, ...extra }));
function canvasTex(w, h, draw) { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; return t; }
const radialCache = {};
const radial = (c0, c1 = 'rgba(0,0,0,0)') => radialCache[c0] ??= canvasTex(128, 128, (g, w, h) => { const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64); gr.addColorStop(0, c0); gr.addColorStop(1, c1); g.fillStyle = gr; g.fillRect(0, 0, w, h); });
// a box that wears ONE tiled material: carry the texel density of its main face onto the others
// (the full repeat squeezed across a 0.6-wide rail top or an end cap reads as stretched streaks)
function evenBoxUV(g, rx, ry) {
  const { width: w, height: h, depth: d } = g.parameters, uv = g.attributes.uv;
  const F = [[d, h, 0], [w, d, 2], [w, h, 4]].map(([a, b, i]) => ({ a, b, i, area: a * b, skew: Math.abs(Math.log((a / rx) / (b / ry))) }));   // x / y / z face pairs: u extent, v extent, first face
  const ref = F.filter(f => f.skew < Math.LN2).sort((p, q) => q.area - p.area)[0] ?? [...F].sort((p, q) => p.skew - q.skew)[0];   // the biggest face whose tiles are about square
  const TU = ref.a / rx, TV = ref.b / ry;                                    // world size of one tile on that face
  for (const f of F) {
    if (f === ref) continue;
    const swap = f.i === 2 && d > w;                                         // top of a box that is long in z: run the courses along its length
    const su = (swap ? f.b : f.a) / (TU * rx), sv = (swap ? f.a : f.b) / (TV * ry);
    for (let k = f.i * 4; k < f.i * 4 + 8; k++) { const u = uv.getX(k), v = uv.getY(k); if (swap) uv.setXY(k, v * su, u * sv); else uv.setXY(k, u * su, v * sv); }
  }
}
function mesh(geo, mat, x = 0, y = 0, z = 0, o = {}) {
  if (geo.type === 'BoxGeometry' && mat.userData?.rep && !geo.userData.wuv) evenBoxUV(geo, ...mat.userData.rep);
  const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z);
  m.castShadow = o.cast ?? true; m.receiveShadow = o.rec ?? true; (o.parent || scene).add(m); return m;
}
const glowSprite = (c0, size, op, x, y, z, parent = scene) => { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: radial(c0), blending: THREE.AdditiveBlending, transparent: true, depthWrite: false, opacity: op })); s.scale.setScalar(size); s.position.set(x, y, z); parent.add(s); return s; };
const faceted = g => { const n = g.toNonIndexed(); n.computeVertexNormals(); return n; };
// ---- trim kit: copings, caps, plinths, nosings, string courses. Dressed stone, world-space UVs (never stretched), one material = one batch ----
const trimM = patchToon(new THREE.MeshToonMaterial({ map: T('wall', 1, 1), gradientMap: gradient, normalMap: NT('wall', 1, 1), normalScale: new THREE.Vector2(0.6, 0.6) }), { soft: true });
const wallM = M('wall', 1, 1);
// ---- weathered stone: a box with a worn (rounded) edge, a gently wandering silhouette and the odd chipped bite.
//      Built face by face on a tensor grid that is dense near every edge, so the damage has something to bend. ----
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
function wornBox(w, h, d, o = {}) {
  const Hh = [w / 2, h / 2, d / 2], mn = Math.min(w, h, d), r = Math.min(0.1, mn * 0.32), wear = o.wear ?? 1, [ox, oy, oz] = o.at || [0, 0, 0];
  const sd = hash(ox * 1.7 + (o.seed || 0), oy * 2.3, oz * 3.1 + w * 0.37) * 97, Rw = Math.min(0.5, mn * 0.5), maxChip = Math.min(0.34, mn * 0.3) * wear, wob = Math.min(0.035, mn * 0.12) * wear;
  const pts = Hh.map(half => {
    const e = [0, r, r + 0.22].filter(v => v < half - 0.01), a = e[e.length - 1], L = 2 * half, set = new Set(e), n = Math.min(90, Math.max(1, Math.ceil((L - 2 * a) / 0.85)));
    for (const v of e) set.add(L - v);
    for (let i = 1; i < n; i++) set.add(a + (L - 2 * a) * i / n);
    return [...set].sort((p, q) => p - q).map(t => t - half);
  });
  const pos = [], uvs = [], idx = [], g = new THREE.BufferGeometry(), P = [0, 0, 0], W = [0, 0, 0];
  const uvRaw = (f, X, Y, Z) => f < 2 ? [f === 0 ? -Z : Z, Y] : f < 4 ? [X, -Z] : [f === 4 ? X : -X, Y];
  const ext = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]];
  let base = 0;
  for (let f = 0; f < 6; f++) {
    const ax = f >> 1, sg = f & 1 ? -1 : 1, u = (ax + 1) % 3, v = (ax + 2) % 3, PU = pts[u], PV = pts[v], nv = PV.length, start = idx.length;
    for (let i = 0; i < PU.length; i++) for (let j = 0; j < nv; j++) {
      P[ax] = sg * Hh[ax]; P[u] = PU[i]; P[v] = PV[j];
      const [ur, vr] = o.world ? uvRaw(f, P[0] + ox, P[1] + oy, P[2] + oz) : uvRaw(f, P[0], P[1], P[2]);
      if (o.world) uvs.push(ur / (o.tile || 4), vr / (o.tile || 4)); else uvs.push(ur / ext[f][0] + 0.5, vr / ext[f][1] + 0.5);
      const q = [Hh[0] - Math.abs(P[0]), Hh[1] - Math.abs(P[1]), Hh[2] - Math.abs(P[2])];
      let ew = 0; for (const [i1, i2] of [[0, 1], [0, 2], [1, 2]]) ew = Math.max(ew, 1 - sstep(0, Rw, Math.hypot(q[i1], q[i2])));
      for (let k = 0; k < 3; k++) W[k] = P[k] + [ox, oy, oz][k] + sd;
      // rounded edge
      const inn = [0, 1, 2].map(k => Math.max(-(Hh[k] - r), Math.min(Hh[k] - r, P[k]))), dl = Math.hypot(P[0] - inn[0], P[1] - inn[1], P[2] - inn[2]);
      const Q = dl > r + 1e-6 ? [0, 1, 2].map(k => inn[k] + (P[k] - inn[k]) * (r / dl)) : [P[0], P[1], P[2]];
      if (ew > 0 && wear > 0) {
        const chip = sstep(0.56, 0.8, vnoise(W[0] * 1.5, W[1] * 1.5, W[2] * 1.5)) * (0.45 + 0.55 * vnoise(W[0] * 5 + 9, W[1] * 5, W[2] * 5)) * maxChip * ew;
        for (let k = 0; k < 3; k++) {
          const wk = 1 - sstep(0, Rw, q[k]);
          Q[k] += (vnoise(W[0] * 1.3 + k * 17, W[1] * 1.3, W[2] * 1.3) - 0.5) * 2 * wob * ew - Math.sign(P[k] || 1) * chip * wk;
        }
      }
      pos.push(Q[0], Q[1], Q[2]);
    }
    for (let i = 0; i < PU.length - 1; i++) for (let j = 0; j < nv - 1; j++) {
      const a = base + i * nv + j, b = a + nv, c = b + 1, e = a + 1;
      if (sg > 0) idx.push(a, b, c, a, c, e); else idx.push(a, c, b, a, e, c);
    }
    if (o.groups) g.addGroup(start, idx.length - start, f);
    base = pos.length / 3;
  }
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2)); g.setIndex(idx); g.computeVertexNormals();
  g.userData.wuv = true;     // mapped here: mesh() must not re-space it
  return g;
}
function wbox(w, h, d, x, y, z, parent, mat = trimM, tile = 4) {
  return mesh(wornBox(w, h, d, { world: true, tile, at: [x, y, z] }), mat, x, y, z, parent ? { parent } : {});
}
// worn cylinder rim: radial wobble plus bites out of the top edge (noise is a function of the vertex position, so shared rim vertices stay welded)
function wearCyl(g, amt = 1, bites = true) {     // bites = false keeps the top flat (walkable floors: a bitten cap fan turns into a shallow cone of wedges)
  const p = g.attributes.position, hh = g.parameters.height / 2;
  for (let k = 0; k < p.count; k++) {
    const x = p.getX(k), y = p.getY(k), z = p.getZ(k), rr = Math.hypot(x, z); if (rr < 0.05) continue;
    const sd = Math.atan2(z, x) * 4.0, n = vnoise(sd + g.parameters.radiusTop, 0.5, 3.1), n2 = vnoise(sd * 2.7 + 5, 1.5, g.parameters.height);
    const sc = 1 + (n - 0.5) * 0.03 * amt, bite = bites ? sstep(0.6, 0.82, n2) * Math.min(0.2, hh * 0.9) * amt : 0;
    p.setXYZ(k, x * sc, y > 0 ? y - bite : y, z * sc);
  }
  g.computeVertexNormals(); return g;
}
const ring = (rT, rB, h, seg, x, y, z, parent) => mesh(seg >= 14 ? wearCyl(new THREE.CylinderGeometry(rT, rB, h, seg)) : new THREE.CylinderGeometry(rT, rB, h, seg), trimM, x, y, z, parent ? { parent } : {});
// rubble: a few fallen, chipped lumps of the same dressed stone
function rubble(x, y, z, R, n, parent) {
  for (let i = 0; i < n; i++) {
    const a = rnd() * 6.283, dd = R * (0.55 + rnd() * 0.7), sz = 0.1 + rnd() * rnd() * 0.5;
    const g = faceted(new THREE.IcosahedronGeometry(sz, 0)), pp = g.attributes.position;
    for (let k = 0; k < pp.count; k++) { const hx = hash(pp.getX(k) * 9, pp.getY(k) * 9, pp.getZ(k) * 9 + i); pp.setXYZ(k, pp.getX(k) * (0.75 + hx * 0.5), pp.getY(k) * (0.5 + hx * 0.4), pp.getZ(k) * (0.75 + (1 - hx) * 0.5)); }
    g.computeVertexNormals();
    const m = mesh(g, trimM, x + Math.cos(a) * dd, y + sz * 0.28, z + Math.sin(a) * dd, parent ? { parent } : {}); m.rotation.set(rnd() * 3, rnd() * 6, rnd() * 3);
  }
}

// cavern wall radius function (shared by the shell, waterfalls and wall ledges)
const STRATA = 12.5;
const strataOff = (ca, sa) => 10 * vnoise(ca * 1.5 + 9, 0.5, sa * 1.5 + 9);        // per-angle vertical shift of the rock strata
const strataAmp = (ca, sa) => 2 + 6 * vnoise(ca * 2.6 + 20, 0.5, sa * 2.6 + 20);     // per-angle depth of the terraces
// chunky rock plates: a cellular pattern (70 cells around, ~10 units tall) that steps in and out of the wall
const PC = new Float32Array(256 * 70 * 3).fill(-1); let plateEdge = 0;
function blockId(ang, wy) {
  const u = ang * 70 / (Math.PI * 2), v = wy / 10 + 20, ui = Math.floor(u), vi = Math.floor(v); let f1 = 9, f2 = 9, id = 0;
  for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
    const cu = ui + di, cv = vi + dj, cw = ((cu % 70) + 70) % 70, k = (((cv + 64) & 255) * 70 + cw) * 3;
    if (PC[k] < 0) { PC[k] = hash(cw, cv, 3.1); PC[k + 1] = hash(cw, cv, 7.7); PC[k + 2] = hash(cw, cv, 11.3); }
    const d = (u - cu - PC[k]) ** 2 + ((v - cv - PC[k + 1]) * 1.25) ** 2;
    if (d < f1) { f2 = f1; f1 = d; id = PC[k + 2]; } else if (d < f2) f2 = d;
  }
  plateEdge = Math.sqrt(f2) - Math.sqrt(f1);     // ~distance to the nearest plate border (cell units)
  return id;
}
// the same plates baked per pixel (R = plate id, G = edge distance): crisp cracks and per-plate tone in the wall shader
const plateTex = (() => {
  const W = 4096, H = 1024, d = new Uint8Array(W * H * 2);
  for (let j = 0; j < H; j++) { const wy = -50 + (j + 0.5) / H * 160;
    for (let i = 0; i < W; i++) { const id = blockId((i + 0.5) / W * Math.PI * 2 - Math.PI, wy), k = (j * W + i) * 2; d[k] = id * 255; d[k + 1] = Math.min(1, plateEdge * 4) * 255; } }
  const t = new THREE.DataTexture(d, W, H, THREE.RGFormat); t.wrapS = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = aniso; t.needsUpdate = true; return t;
})();
function shellR(ang, wy) {
  const ca = Math.cos(ang), sa = Math.sin(ang);
  let r = 100 + 26 * (fbm(ca * 2.2 + 5, wy * 0.045, sa * 2.2 + 5) - 0.5) * 2;
  r += 6 * Math.sin(wy * 0.16 + ang * 3) * Math.max(0, Math.sin(wy * 0.05));
  r -= Math.max(0, wy - 60) * 0.55;
  r += 4 * (fbm(ca * 9, wy * 0.2, sa * 9) - 0.5);
  // terraces: a flat shelf, then a riser leaning back in until the next shelf
  const band = (wy + 40 + strataOff(ca, sa)) / STRATA, fr = band - Math.floor(band);
  r += strataAmp(ca, sa) * (fr < 0.1 ? fr / 0.1 - 0.5 : 0.5 - (fr - 0.1) / 0.9);
  r += (blockId(ang, wy) - 0.5) * 4.6;
  return r;
}

// ======================= collision registry =======================
const shore = [];    // everything that meets the water (drives foam + shallows in the water shader)
const boxes = [], discs = [], circles = [];
const plat = (x, z, hw, hd, y) => boxes.push({ x, z, hw, hd, y });
const platDisc = (x, z, r, y) => discs.push({ x, z, r, y });
const WORLD_R = 96;
function groundY(x, z) {
  let best = -999;
  for (const b of boxes) if (Math.abs(x - b.x) <= b.hw && Math.abs(z - b.z) <= b.hd && b.y > best) best = b.y;
  for (const d of discs) if ((x - d.x) ** 2 + (z - d.z) ** 2 <= d.r * d.r && d.y > best) best = d.y;
  if (best < -900) return 99;
  for (const c of circles) if ((x - c.x) ** 2 + (z - c.z) ** 2 < c.r * c.r && best >= c.y - 0.5 && best <= c.y + 4) return 99;
  return best;
}

// ======================= lights =======================
scene.add(new THREE.HemisphereLight(0xb0c4ff, 0x46506e, 1.35));
const moon = new THREE.DirectionalLight(0xeef0f4, 2.0);
moon.position.set(-50.6, 92.4, 11.9); moon.target.position.set(0, 0, -20); scene.add(moon, moon.target);   // direction to the moon (-0.46, 0.84, 0.29)
moon.castShadow = true; moon.shadow.mapSize.set(4096, 4096);
Object.assign(moon.shadow.camera, { left: -80, right: 80, top: 80, bottom: -80, near: 10, far: 260 });
moon.shadow.bias = -0.0004; moon.shadow.normalBias = 0.06; moon.shadow.radius = 3;
const rim = new THREE.DirectionalLight(0xffb27a, 0.6); rim.position.set(30, 20, 50); scene.add(rim);

// ======================= cavern shell =======================
const FALL_DEFS = [[-1.57, 62, 0.085], [-1.57 - 0.4, 54, 0.06], [-1.57 + 0.42, 58, 0.07], [-2.5, 50, 0.06], [-0.65, 48, 0.055], [0.7, 52, 0.07], [2.5, 54, 0.075], [-3.0, 46, 0.055]];
const boulderGeo = (() => {   // chipped, angular boulder: every vertex of an icosphere pushed in or out (shared corners move together)
  const g = new THREE.IcosahedronGeometry(1, 1), p = g.attributes.position;
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i), k = 0.8 + 0.4 * hash(Math.round(x * 40), Math.round(y * 40), Math.round(z * 40)); p.setXYZ(i, x * k, y * k, z * k); }
  return faceted(g);
})();
{
  // terraced shell: mesh rows sit exactly on the strata break lines, so every shelf edge stays crisp
  const SEG = 256, ROWS = 136, g = new THREE.CylinderGeometry(1, 1, 1, SEG, ROWS, true), p = g.attributes.position, col = new Float32Array(p.count * 3);
  for (let i = 0; i < p.count; i++) {
    const ang = Math.atan2(p.getZ(i), p.getX(i)), ca = Math.cos(ang), sa = Math.sin(ang), j = Math.round((p.getY(i) + 0.5) * ROWS);
    const wy = j * STRATA / 10 - 45 - strataOff(ca, sa), r = shellR(ang, wy);
    p.setXYZ(i, ca * r, wy, sa * r);
    const mid = Math.exp(-(((wy - 6) / 46) ** 2)), b = 0.5 + 0.5 * mid, low = Math.max(0, Math.min(1, (10 - wy) / 25));
    col[i * 3] = b * (1 - 0.2 * low); col[i * 3 + 1] = b * (1 + 0.05 * low); col[i * 3 + 2] = b * (1 + 0.18 * low);
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.computeVertexNormals();
  const n = g.attributes.normal;     // weld the normals across the seam
  for (let j = 0; j <= ROWS; j++) { const a = j * (SEG + 1), b = a + SEG, x = n.getX(a) + n.getX(b), y = n.getY(a) + n.getY(b), z = n.getZ(a) + n.getZ(b), l = Math.hypot(x, y, z) || 1; n.setXYZ(a, x / l, y / l, z / l); n.setXYZ(b, x / l, y / l, z / l); }
  const shelf = new Float32Array(p.count); for (let i = 0; i < p.count; i++) shelf[i] = -n.getY(i);     // 1 on the terrace tops (smooth, unlike the facet normals)
  g.setAttribute('aShelf', new THREE.BufferAttribute(shelf, 1));
  const shellMat = patchToon(new THREE.MeshToonMaterial({ map: T('rock', 1, 1), color: 0xc4cce0, vertexColors: true, emissive: 0x060c1c, gradientMap: gradient, side: THREE.BackSide }), { rock: true, tri: 0.045, plates: plateTex });
  shellMat.flatShading = true;     // chiselled facets: every plate of rock takes its own cel band
  mesh(g, shellMat, 0, 0, 0, { cast: false, rec: false });
}
// fallen boulders resting on the terraces (one instanced draw)
{
  const N = 70, im = new THREE.InstancedMesh(boulderGeo, M('rock', 2, 2, 0xbccaee), N), d = new THREE.Object3D(); let n = 0;
  for (let i = 0; i < 600 && n < N; i++) {
    const a = rnd() * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), y = (3 + Math.floor(rnd() * 8)) * STRATA + STRATA * 0.1 - 40 - strataOff(ca, sa);
    if (y < -11 || y > 84 || FALL_DEFS.some(f => Math.abs(Math.atan2(Math.sin(a - f[0]), Math.cos(a - f[0]))) < 0.14 && y < f[1] + 6)) continue;
    const s = 2.2 + rnd() * 4.2, R = shellR(a, y) - strataAmp(ca, sa) * (0.15 + rnd() * 0.5) - s * 0.3;
    d.position.set(ca * R, y + s * 0.3, sa * R); d.scale.set(s * (0.8 + rnd() * 0.9), s * (0.6 + rnd() * 0.7), s * (0.8 + rnd() * 0.9)); d.rotation.set(rnd() * 3, rnd() * 3, rnd() * 3); d.updateMatrix(); im.setMatrixAt(n++, d.matrix);
  }
  im.count = n; im.castShadow = false; im.receiveShadow = false; scene.add(im);
}

// ceiling with a glowing opening + light shaft
const SKY = { x: 8, y: 100, z: -34 };
const holeR = a => 24 + 5 * (fbm(Math.cos(a) * 1.7 + 40, 3, Math.sin(a) * 1.7 + 40) - 0.5) * 2 + 2.2 * Math.sin(a * 7 + 1);
{
  const rg = new THREE.RingGeometry(20, 160, 96, 1), p = rg.attributes.position;   // ring with an irregular, rocky opening
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i); if (Math.hypot(x, y) < 40) { const a = Math.atan2(y, x), r = holeR(a); p.setXY(i, Math.cos(a) * r, Math.sin(a) * r); } }
  rg.computeVertexNormals();
  mesh(rg, M('rock', 18, 18, 0xa4b4de, THREE.DoubleSide), SKY.x, SKY.y + 1, SKY.z, { cast: false, rec: false }).rotation.x = Math.PI / 2;
}
const skyTex = canvasTex(256, 256, (g, w, h) => { const gr = g.createRadialGradient(128, 128, 0, 128, 128, 128); gr.addColorStop(0, '#ffffff'); gr.addColorStop(0.45, '#d4f1ff'); gr.addColorStop(0.8, '#8cc8f0'); gr.addColorStop(1, '#6aa6dc'); g.fillStyle = gr; g.fillRect(0, 0, w, h); });
const skyDisc = mesh(new THREE.CircleGeometry(34, 56), new THREE.MeshBasicMaterial({ map: skyTex, color: new THREE.Color(1.15, 1.28, 1.42), fog: false }), SKY.x, SKY.y + 1.1, SKY.z, { cast: false, rec: false });
skyDisc.rotation.x = Math.PI / 2; skyDisc.userData.noG = true;
for (let i = 0; i < 26; i++) {   // rocky lip hanging around the opening
  const a = (i / 26) * Math.PI * 2 + rnd() * 0.2, r0 = holeR(a) + 1.5, len = 4 + rnd() * 9, rr = 1.2 + rnd() * 2.2;
  const m = mesh(faceted(new THREE.ConeGeometry(rr, len, 6, 2)), M('rock', 1.2, 1.2, 0xc0d0f2), SKY.x + Math.cos(a) * r0, SKY.y + 1 - len / 2, SKY.z + Math.sin(a) * r0, { cast: false, rec: false }); m.rotation.x = Math.PI; m.rotation.y = rnd() * 6;
}
for (let i = 0; i < 70; i++) {   // stalactites
  const a = rnd() * Math.PI * 2, rr = Math.sqrt(rnd()) * 74, x = Math.cos(a) * rr, z = Math.sin(a) * rr; if (Math.hypot(x - SKY.x, z - SKY.z) < 34) continue;
  const len = 8 + rnd() * 26, r = 1.5 + rnd() * 3.5, m = mesh(faceted(new THREE.ConeGeometry(r, len, 7, 3)), M('rock', 1.5, len / 9, 0xb4c4e8), x, 100 - len / 2, z, { cast: false, rec: false }); m.rotation.x = Math.PI; m.rotation.y = rnd() * 6;
}
const bigShaft = mesh(new THREE.CylinderGeometry(24, 46, 114, 48, 1, true), new THREE.ShaderMaterial({
  transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: false,
  uniforms: { col: { value: new THREE.Color(0.5, 0.85, 1.0) }, k: { value: 0.09 } },
  vertexShader: 'varying vec3 vN; varying vec3 vV; varying float vH; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vH = uv.y; gl_Position = projectionMatrix * mv; }',
  fragmentShader: 'uniform vec3 col; uniform float k; varying vec3 vN; varying vec3 vV; varying float vH; void main(){ float f = abs(dot(normalize(vN), normalize(vV))); float a = pow(f, 3.0) * k * (0.15 + 0.85 * vH * vH); gl_FragColor = vec4(col, a); }'
}), 6, 42, -32, { cast: false, rec: false });
// god rays: a fan of camera-facing streaks pouring through the opening (axial billboards built in the vertex shader)
const rays = (() => {
  const N = 24, top = [], bot = [], prm = [], sd = [], idx = [];
  for (let i = 0; i < N; i++) {
    const a = rnd() * Math.PI * 2, rr = Math.sqrt(rnd()) * 19, dx = Math.cos(a) * rr, dz = Math.sin(a) * rr, spread = 1.5 + rnd() * 0.6;
    const wT = 1.5 + rnd() * 3.0, wB = wT * (2.2 + rnd() * 1.5), seed = rnd() * 10;
    for (const [s, v] of [[-1, 0], [1, 0], [-1, 1], [1, 1]]) { top.push(SKY.x + dx, SKY.y + 1, SKY.z + dz); bot.push(8 + dx * spread, WATER_Y - 1, -26 + dz * spread); prm.push(s, v, wT, wB); sd.push(seed); }
    const k = i * 4; idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(top, 3)); g.setAttribute('aBot', new THREE.Float32BufferAttribute(bot, 3));
  g.setAttribute('aPrm', new THREE.Float32BufferAttribute(prm, 4)); g.setAttribute('aSeed', new THREE.Float32BufferAttribute(sd, 1)); g.setIndex(idx);
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
    transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { t: TIME, col: { value: new THREE.Color(0.42, 0.78, 1.0) }, k: { value: 0.2 } },
    vertexShader: `attribute vec3 aBot; attribute vec4 aPrm; attribute float aSeed; varying vec2 vQ; varying float vSeed; varying float vAx;
      void main(){ vec3 p = mix(position, aBot, aPrm.y); vec3 ax = normalize(aBot - position); vec3 tc = normalize(cameraPosition - p);
        vec3 sd = cross(ax, tc); sd = length(sd) > 1e-4 ? normalize(sd) : vec3(1.0, 0.0, 0.0);
        p += sd * aPrm.x * mix(aPrm.z, aPrm.w, aPrm.y);
        vQ = aPrm.xy; vSeed = aSeed; vAx = abs(dot(ax, tc)); gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0); }`,
    fragmentShader: `uniform float t, k; uniform vec3 col; varying vec2 vQ; varying float vSeed; varying float vAx;
      void main(){ float x = 1.0 - abs(vQ.x); float a = x * x * (3.0 - 2.0 * x);
        a *= smoothstep(0.0, 0.04, vQ.y) * pow(max(1.0 - vQ.y, 0.0), 1.3);
        a *= 0.6 + 0.4 * sin(t * 0.35 + vSeed * 6.0);
        a *= 1.0 - smoothstep(0.8, 0.98, vAx);
        gl_FragColor = vec4(col, a * k); }`
  }));
  m.frustumCulled = false; scene.add(m); return m;
})();

// ======================= building blocks =======================
function rockColumn(cx, cz, rTop, rBot, yTop, yBot, seg = 18, tint = 0xb4c6f0, sx = 1, sz = 1) {
  const h = yTop - yBot, g0 = new THREE.CylinderGeometry(rTop, rBot, h, seg, 8, false), p = g0.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i), ang = Math.atan2(z, x), k = (y / h + 0.5);
    const n = 1 + 0.3 * (fbm(Math.cos(ang) * 2 + cx, y * 0.12, Math.sin(ang) * 2 + cz) - 0.5) * 2 * (0.15 + 0.85 * (1 - k));
    const r = Math.hypot(x, z) * n; p.setXYZ(i, Math.cos(ang) * r, y + (k < 0.97 ? (hash(x, y, z) - 0.5) * 0.9 : 0), Math.sin(ang) * r);
  }
  const g = faceted(g0);
  if (yBot < WATER_Y) {   // waterline outline of this column, for the foam field
    const yl = WATER_Y - (yTop + yBot) / 2, k = yl / h + 0.5, rb = rBot + (rTop - rBot) * k;
    shore.push({ t: 'col', cx, cz, sx, sz, rW: rb, rad: ang => rb * (1 + 0.3 * (fbm(Math.cos(ang) * 2 + cx, yl * 0.12, Math.sin(ang) * 2 + cz) - 0.5) * 2 * (0.15 + 0.85 * (1 - k))) });
  }
  const m = mesh(g, M('rock', Math.max(2, rTop / 3.2), h / 9, tint), cx, (yTop + yBot) / 2, cz); m.scale.set(sx, 1, sz); return m;
}
function slab(cx, cz, w, d, top, thick) {
  const sx = M('wall', d / 7, thick / 7), sz = M('wall', w / 7, thick / 7), tp = M('floor', w / 9, d / 9), bt = M('rock', 2, 2);
  mesh(wornBox(w, thick, d, { groups: true, at: [cx, top - thick / 2, cz], wear: 1.3 }), [sx, sx, tp, bt, sz, sz], cx, top - thick / 2, cz);
  for (const [qx, qz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) if (hash(cx + qx, cz + qz, w) > 0.45) rubble(cx + qx * (w / 2 - 0.5), top, cz + qz * (d / 2 - 0.5), 0.9, 2 + (rnd() * 3 | 0));
  wbox(w + 0.56, 0.44, d + 0.56, cx, top - 0.24, cz); wbox(w + 0.3, 0.36, d + 0.3, cx, top - thick + 0.24, cz);
  plat(cx, cz, w / 2, d / 2, top);
}
function disc(cx, cz, r, top, thick) {
  mesh(wearCyl(new THREE.CylinderGeometry(r, r, thick, 64), 1.2, false), [M('wall', r * 0.9, thick / 7), M('floor', r / 3, r / 3), M('rock', 2, 2)], cx, top - thick / 2, cz);
  ring(r + 0.28, r + 0.28, 0.44, 64, cx, top - 0.24, cz); ring(r + 0.16, r + 0.16, 0.36, 64, cx, top - thick + 0.24, cz);
  platDisc(cx, cz, r, top);
}
const stoneSide = M('wall', 0.5, 0.5);
const darkM = flat(0x34426a, { emissive: 0x0c1428 });
const gold = flat(0xc79a3c, { emissive: 0x3a2a08 });
const lampMat = new THREE.MeshBasicMaterial({ color: 0x6af4ff, fog: false });
const flames = [];
// flame shader: licks sideways as it rises, hot core fading to a soft orange edge and a thin tip
const flameMat = (cBase, cTip) => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, uniforms: { t: TIME, cBase: { value: cBase }, cTip: { value: cTip } },
  vertexShader: `uniform float t; varying float vK; varying vec3 vN; varying vec3 vV;
    void main(){ float k = uv.y, ph = modelMatrix[3].x * 1.7 + modelMatrix[3].z * 2.3; vec3 p = position;
      p.x += sin(t * 10.0 + ph + k * 5.0) * 0.17 * k * k; p.z += cos(t * 8.3 + ph * 1.3 + k * 4.0) * 0.14 * k * k;
      vec4 mv = modelViewMatrix * vec4(p, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vK = k; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform vec3 cBase, cTip; varying float vK; varying vec3 vN; varying vec3 vV;
    void main(){ float f = abs(dot(normalize(vN), normalize(vV)));
      vec3 c = mix(cBase, cTip, smoothstep(0.12, 0.95, vK));
      float a = smoothstep(0.0, 0.5, f) * (1.0 - 0.6 * smoothstep(0.65, 1.0, vK));
      gl_FragColor = vec4(c * (0.72 + 0.28 * f), a); }`
});
const flameOuter = flameMat(new THREE.Color(1.75, 0.5, 0.08), new THREE.Color(1.45, 0.17, 0.03)), flameInner = flameMat(new THREE.Color(2.1, 1.35, 0.42), new THREE.Color(1.9, 0.72, 0.12));
function flame(x, y, z, s = 1, light = false) {
  const drop = (w, hgt) => new THREE.LatheGeometry([[0, 0], [0.52, 0.06], [0.62, 0.3], [0.5, 0.6], [0.3, 0.95], [0.12, 1.25], [0, 1.5]].map(([r, yy]) => new THREE.Vector2(r * w, yy * hgt)), 14);
  const o = mesh(drop(0.62 * s, 0.95 * s), flameOuter, x, y, z, { cast: false, rec: false }); o.renderOrder = 1;
  const i = mesh(drop(0.34 * s, 0.6 * s), flameInner, x, y + 0.04 * s, z, { cast: false, rec: false }); i.renderOrder = 2;
  const h = glowSprite('rgba(255,160,60,.9)', 4.6 * s, 0.3, x, y + 0.9 * s, z);
  flames.push({ o, i, h, s, ph: rnd() * 6 });
  if (light) { const l = new THREE.PointLight(0xff9a40, 60, 28, 1.7); l.position.set(x, y + 1.6, z); scene.add(l); }
}
function torchBlock(x, z, y0, light = false) {
  mesh(wornBox(1.7, 2.6, 1.7, { groups: true, at: [x, y0 + 1.3, z] }), [stoneSide, stoneSide, M('wall', 0.3, 0.3), stoneSide, stoneSide, stoneSide], x, y0 + 1.3, z); rubble(x, y0, z, 1.6, 3);
  wbox(2.2, 0.5, 2.2, x, y0 + 2.85, z);
  wbox(2.14, 0.4, 2.14, x, y0 + 0.2, z); wbox(1.92, 0.2, 1.92, x, y0 + 2.46, z); wbox(1.9, 0.14, 1.9, x, y0 + 0.9, z);
  mesh(new THREE.CylinderGeometry(0.8, 0.45, 0.6, 10), darkM, x, y0 + 3.3, z);
  flame(x, y0 + 3.5, z, 1.0, light); circles.push({ x, z, r: 1.35, y: y0, h: 3.6 });
}
// hanging ivy: a generated cutout (real alpha: a leafy band along the top that splits into strands of different lengths, open gaps between)
const ivyMat = (() => {
  const t = vineHang; t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; t.anisotropy = aniso;
  return new THREE.MeshToonMaterial({ map: t, gradientMap: gradient, transparent: true, alphaTest: 0.35, side: THREE.DoubleSide });
})();
// ivy as foliage with depth, not a decal: three bulged, noise-warped sheets stacked off the wall (back darker, front lit), each sampling a different window of the leaf texture,
// tucked in at the top so it grows out from under the coping instead of ending in a straight edge. Unit-sized: scale x/y to fit.
const ivyGeo = (() => {
  const NX = 9, NY = 13, pos = [], uv = [], col = [], idx = [], LAYERS = [[0.04, 0.55, 0.0, 1.0, 0.0, 1.0], [0.15, 0.78, 0.15, 0.7, 0.12, 0.7], [0.27, 1.0, 1.0, 0.8, 0.1, 0.85]];   // z0, tint, u0 (neg = mirror), uw, v0, vw
  LAYERS.forEach(([z0, tint, u0, uw, v0, vw], L) => {
    const base = pos.length / 3;
    for (let j = 0; j <= NY; j++) for (let i = 0; i <= NX; i++) {
      const u = i / NX, v = j / NY, n = vnoise(u * 3.1 + L * 7, v * 3.1, L * 3.3), n2 = vnoise(u * 9 + L * 2, v * 9, 5.5);
      const tuck = Math.min(1, (1 - v) / 0.1), sag = (n2 - 0.5) * 0.09;
      pos.push((u - 0.5) + (n - 0.5) * 0.05, (v - 0.5) + sag, (z0 + 0.14 * n + 0.05 * n2) * tuck);
      const uu = u0 === 1 ? 1 - (0.1 + u * 0.85) : u0 + u * uw;
      uv.push(Math.min(1, Math.max(0, uu)), Math.min(1, Math.max(0, v0 + v * vw))); col.push(tint, tint, tint);
    }
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const a = base + j * (NX + 1) + i, b = a + 1, c = a + NX + 1, d = c + 1; idx.push(a, c, b, b, c, d); }
  });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
  return g;
})();
ivyMat.vertexColors = true;
const ivy = (x, y, z, ry, w, h, parent = scene) => { const m = mesh(ivyGeo, ivyMat, x, y, z, { cast: false, parent }); m.rotation.y = ry; m.scale.set(w, h, 1); return m; };
function pillar(x, z, y0, h, glow = true, withIvy = false) {
  const g = new THREE.Group(); g.position.set(x, y0, z); scene.add(g);
  wbox(3.6, 1.1, 3.6, 0, 0.55, 0, g, wallM, 5); rubble(0, 0, 0, 2.5, 5, g);
  mesh(new THREE.CylinderGeometry(1.15, 1.35, h, 14), M('wall', 2, h / 4), 0, h / 2 + 0.5, 0, { parent: g });
  wbox(3.4, 1.0, 3.4, 0, h + 0.5, 0, g, wallM, 5);
  wbox(2.6, 0.7, 2.6, 0, h + 1.35, 0, g, wallM, 5);
  wbox(3.0, 0.42, 3.0, 0, 1.3, 0, g); ring(1.56, 1.66, 0.34, 14, 0, 1.68, 0, g); ring(1.42, 1.5, 0.22, 14, 0, 2.1, 0, g);
  ring(1.34, 1.34, 0.24, 14, 0, h - 0.95, 0, g); ring(1.66, 1.2, 0.62, 14, 0, h - 0.3, 0, g); wbox(3.72, 0.24, 3.72, 0, h + 0.9, 0, g);
  if (glow) {
    const gm = new THREE.MeshBasicMaterial({ color: 0x59f6ff, fog: false });
    for (const [dx, dz, ry] of [[0, 1.36, 0], [0, -1.36, 0], [1.36, 0, 1], [-1.36, 0, 1]]) {
      const s = mesh(new THREE.BoxGeometry(0.22, h * 0.55, 0.07), gm, dx * 0.93, h * 0.55, dz * 0.93, { parent: g, cast: false, rec: false }); s.rotation.y = ry * Math.PI / 2;
      for (let k = 0; k < 4; k++) { const d = mesh(new THREE.BoxGeometry(0.5, 0.5, 0.08), gm, dx * 0.93, 3 + k * (h * 0.13), dz * 0.93, { parent: g, cast: false, rec: false }); d.rotation.y = ry * Math.PI / 2; d.rotation.z = Math.PI / 4; }
    }
  }
  if (withIvy) ivy(0, h * 0.62, 1.55, 0, 3.2, h * 0.6, g);
  circles.push({ x, z, r: 2.0, y: y0, h: h + 1.1 });
  return g;
}
// arch wall (extruded). span along local z, thickness along local x
function archGeo(span, H, hole, depth) {
  const s = new THREE.Shape(); s.moveTo(-span / 2, 0); s.lineTo(-hole, 0); s.absarc(0, 0, hole, Math.PI, 0, true); s.lineTo(span / 2, 0); s.lineTo(span / 2, H); s.lineTo(-span / 2, H); s.closePath();
  const g = new THREE.ExtrudeGeometry(s, { depth, bevelEnabled: false, curveSegments: 20 }); g.translate(0, 0, -depth / 2); g.rotateY(Math.PI / 2); return g;
}
function post(x, y, z, parent, lamp = true) {     // y = the surface it stands on
  wbox(0.9, 1.8, 0.9, x, y + 0.9, z, parent, wallM, 3);
  wbox(1.22, 0.34, 1.22, x, y + 0.17, z, parent); wbox(1.06, 0.14, 1.06, x, y + 1.42, z, parent); wbox(1.26, 0.22, 1.26, x, y + 1.91, z, parent);
  mesh(faceted(new THREE.ConeGeometry(0.76, 0.44, 4)), trimM, x, y + 2.24, z, parent ? { parent } : {}).rotation.y = Math.PI / 4;
  if (lamp) { const l = mesh(new THREE.OctahedronGeometry(0.26), postLampMat, x, y + 2.88, z, { parent, cast: false, rec: false }); l.scale.y = 1.5; }
}
function bridge(cx, cz, len, width, top, alongX) {
  const g = new THREE.Group(); g.position.set(cx, 0, cz); g.rotation.y = alongX ? Math.PI / 2 : 0; scene.add(g);
  const thick = 1.7;
  mesh(wornBox(width, thick, len, { groups: true, at: [cx, top - thick / 2, cz], wear: 1.2 }), [M('wall', len / 7, 0.25), M('wall', len / 7, 0.25), M('floor', width / 9, len / 9), M('rock', 1, 1), M('wall', width / 7, 0.25), M('wall', width / 7, 0.25)], 0, top - thick / 2, 0, { parent: g });
  for (const sx of [-1, 1]) {
    const rx = sx * (width / 2 - 0.3), n = Math.floor(len / 5), bay = len / n;
    wbox(0.64, 0.26, len, rx, top + 0.13, 0, g);                               // plinth course
    wbox(0.86, 0.2, len, rx, top + 1.0, 0, g);                                 // coping, proud of the balusters
    for (let i = 0; i <= n; i++) post(rx, top, -len / 2 + bay * i, g);
    for (let i = 0; i < n; i++) {                                              // open balustrade between the posts
      const m = Math.max(2, Math.round((bay - 0.9) / 0.66)), z0 = -len / 2 + bay * i + 0.45, st = (bay - 0.9) / m;
      for (let k = 0; k < m; k++) wbox(0.3, 0.66, 0.3, rx, top + 0.58, z0 + st * (k + 0.5), g);
    }
    wbox(0.26, 0.3, len, sx * (width / 2 + 0.11), top - 0.17, 0, g);           // cornice under the parapet
    wbox(0.2, 0.34, len, sx * (width / 2 + 0.07), top - thick + 0.22, 0, g);   // string course along the deck's lower edge
    for (let z = -len / 2 + 0.8; z < len / 2 - 0.4; z += 1.6) wbox(0.24, 0.42, 0.42, sx * (width / 2 + 0.09), top - 0.52, z, g);   // corbels carrying the cornice
  }
  const n = Math.max(1, Math.round(len / 8)), sp = len / n, hole = sp / 2 - 0.9, spring = top - thick - hole - 0.6;
  for (let i = 0; i < n; i++) {
    const z = -len / 2 + sp * (i + 0.5);
    mesh(archGeo(sp, hole + 0.6, hole, width - 0.4), M('wall', 0.22, 0.22), 0, spring, z, { parent: g });
    wbox(width - 0.04, 0.8, 0.66, 0, spring + hole + 0.3, z, g);               // keystone, proud of the arch face
  }
  for (let i = 0; i <= n; i++) {
    const pz = -len / 2 + sp * i;
    wbox(width - 0.4, spring + 14.5, 1.8, 0, (spring - 14.5) / 2, pz, g, wallM, 6);
    wbox(width, 0.44, 2.3, 0, spring - 0.04, pz, g);                           // impost band where the arches spring
    shore.push(alongX ? { t: 'b', x: cx + pz, z: cz, hw: 0.9, hd: (width - 0.4) / 2 } : { t: 'b', x: cx, z: cz + pz, hw: (width - 0.4) / 2, hd: 0.9 });
  }
  if (alongX) plat(cx, cz, len / 2, width / 2 - 0.7, top); else plat(cx, cz, width / 2 - 0.7, len / 2, top);
}
// crystal shader: self-lit facets (3 cel steps), brighter tips and a fresnel edge — never clips to white under its own lamp
const crystalMaterial = glow => new THREE.ShaderMaterial({
  fog: true, uniforms: { ...FOG_U(), t: TIME, glow: { value: glow } },
  vertexShader: `varying vec3 vWN; varying vec3 vWP; varying float vK;
    #include <fog_pars_vertex>
    void main(){ vec4 wp = modelMatrix * vec4(position, 1.0); vWP = wp.xyz; vWN = normalize(mat3(modelMatrix) * normal); vK = uv.y;
      vec4 mvPosition = viewMatrix * wp; gl_Position = projectionMatrix * mvPosition;
      #include <fog_vertex>
    }`,
  fragmentShader: `uniform float t, glow; varying vec3 vWN; varying vec3 vWP; varying float vK;
    #include <fog_pars_fragment>
    void main(){ vec3 N = normalize(vWN), V = normalize(cameraPosition - vWP);
      float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
      float fr = pow(1.0 - ndv, 2.0);
      float facet = dot(N, normalize(vec3(-0.35, 0.8, 0.45))) * 0.5 + 0.5;
      float band = floor(facet * 3.0 + 0.5) / 3.0;
      float pulse = 1.0 + 0.16 * sin(t * 1.6 + vWP.x * 0.7 + vWP.z * 0.5);
      vec3 c = mix(vec3(0.01, 0.13, 0.36), vec3(0.05, 0.38, 0.72), band);       // self-lit facets (HDR, so bloom picks them up)
      c = mix(c, vec3(0.15, 0.62, 0.95), pow(ndv, 2.0) * 0.4);                    // inner core: bright where you look straight in
      c *= 0.8 + 0.5 * smoothstep(0.0, 1.0, vK);
      c += vec3(0.15, 0.5, 0.7) * smoothstep(0.62, 1.0, vK) * 0.4;                // hot tip
      c += vec3(0.12, 0.45, 0.65) * fr * 0.6;                                       // rim
      c *= mix(1.0, glow, 0.2) * pulse;
      gl_FragColor = vec4(c, 1.0);
      #include <fog_fragment>
    }`
});
const crystalMat = crystalMaterial(1.0), postLampMat = crystalMaterial(2.1);
function crystalCluster(x, y, z, s = 1, n = 6, big = false, parent = scene) {
  const g = new THREE.Group(); g.position.set(x, y, z); parent.add(g);
  for (let i = 0; i < n; i++) {
    const h = (1.8 + rnd() * 3.2) * s, r = (0.35 + rnd() * 0.35) * s;
    const pts = [new THREE.Vector2(0, 0), new THREE.Vector2(r, 0), new THREE.Vector2(r * 1.05, h * 0.66), new THREE.Vector2(0, h)];
    const m = mesh(faceted(new THREE.LatheGeometry(pts, 6)), crystalMat, (rnd() - 0.5) * 2 * s, -0.2, (rnd() - 0.5) * 2 * s, { parent: g, cast: false });
    m.rotation.set((rnd() - 0.5) * 0.8, rnd() * 3, (rnd() - 0.5) * 0.8);
  }
  glowSprite('rgba(80,235,255,.8)', 8.5 * s, 0.22, 0, 1.8 * s, 0, g);
  if (big) { const l = new THREE.PointLight(0x3fe0ff, 36, 30, 1.7); l.position.set(0, 3, 0); g.add(l); }
  return g;
}
const banners = [];
function banner(x, y, z, ry, w = 3.4, h = 9) {
  const t = canvasTex(128, 320, (g, W, H) => {
    g.fillStyle = '#18266a'; g.fillRect(0, 0, W, H); g.strokeStyle = '#d9a441'; g.lineWidth = 7; g.strokeRect(7, 7, W - 14, H - 14);
    g.fillStyle = '#d9a441'; g.beginPath(); g.moveTo(64, 70); g.lineTo(104, 150); g.lineTo(64, 230); g.lineTo(24, 150); g.closePath(); g.fill();
    g.fillStyle = '#18266a'; g.beginPath(); g.moveTo(64, 108); g.lineTo(84, 150); g.lineTo(64, 192); g.lineTo(44, 150); g.closePath(); g.fill();
  });
  const m = mesh(new THREE.PlaneGeometry(w, h, 8, 12), new THREE.MeshToonMaterial({ map: t, gradientMap: gradient, side: THREE.DoubleSide }), x, y, z); m.rotation.y = ry; m.castShadow = false;
  m.userData = { sway: rnd() * 6, h, base: m.geometry.attributes.position.array.slice() }; banners.push(m);
  mesh(new THREE.CylinderGeometry(0.12, 0.12, w + 0.8, 6), gold, x, y + h / 2 + 0.1, z, { cast: false }).rotation.set(0, ry, Math.PI / 2);
}
const runeTex = canvasTex(512, 512, (g, w, h) => {
  g.strokeStyle = '#7ff'; g.shadowColor = '#4ff'; g.shadowBlur = 20;
  g.lineWidth = 9; for (const k of [0.96, 0.82, 0.56]) { g.beginPath(); g.arc(256, 256, 256 * k - 14, 0, 7); g.stroke(); }
  g.lineWidth = 6; for (let i = 0; i < 12; i++) { const a = i * Math.PI / 6; g.beginPath(); g.moveTo(256 + Math.cos(a) * 146, 256 + Math.sin(a) * 146); g.lineTo(256 + Math.cos(a) * 214, 256 + Math.sin(a) * 214); g.stroke(); }
  g.beginPath(); for (let i = 0; i < 6; i++) { const a = i * Math.PI / 3; g.lineTo(256 + Math.cos(a) * 136, 256 + Math.sin(a) * 136); } g.closePath(); g.stroke();
  g.beginPath(); for (let i = 0; i < 6; i++) { const a = i * Math.PI / 3 + Math.PI / 6; g.lineTo(256 + Math.cos(a) * 136, 256 + Math.sin(a) * 136); } g.closePath(); g.stroke();
  for (let i = 0; i < 24; i++) { const a = i * Math.PI / 12; g.fillStyle = '#9ff'; g.beginPath(); g.arc(256 + Math.cos(a) * 232, 256 + Math.sin(a) * 232, 4, 0, 7); g.fill(); }
});
const runeMat = new THREE.MeshBasicMaterial({ map: runeTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false });
const runeCircle = (x, y, z, size) => { mesh(new THREE.PlaneGeometry(size, size), runeMat, x, y + 0.06, z, { cast: false, rec: false }).rotation.x = -Math.PI / 2; };
const stepWall = M('wall', 1, 1);
function stepGeo(w, h, d, x, y, z, i, tile = 5) {
  const g = new THREE.BoxGeometry(w, h, d), p = g.attributes.position, uv = g.attributes.uv;
  for (let k = 0; k < 24; k++) {
    const f = k >> 2, X = p.getX(k) + x, Y = p.getY(k) + y, Z = p.getZ(k) + z;
    if (f === 2) uv.setY(k, uv.getY(k) + i);                                 // tread: next strip of the floor texture
    else if (f < 2) uv.setXY(k, (f === 0 ? -Z : Z) / tile, Y / tile);        // cheeks
    else if (f > 3) uv.setXY(k, (f === 4 ? X : -X) / tile, Y / tile);        // riser
  }
  return g;
}
function stepTrim(zc, top, dep, dir, yb) {     // dir: the way the flight descends along z
  wbox(10.4, 0.14, 0.2, 0, top - 0.05, zc + dir * (dep / 2 - 0.02));                              // nosing
  for (const sx of [-1, 1]) {
    wbox(1.0, top + 0.72 - yb, dep, sx * 5.7, (top + 0.72 + yb) / 2, zc, null, stepWall, 5);     // cheek wall
    wbox(1.18, 0.17, dep + 0.08, sx * 5.7, top + 0.8, zc);                                        // its coping
  }
}
function stairPosts(zs, lamps = true) { for (const sx of [-1, 1]) for (const [zc, top] of zs) post(sx * 5.7, top + 0.885, zc, null, lamps); }

// ======================= THE WORLD =======================
// ---- A: spawn plaza (high) ----
slab(0, 34, 36, 18, 6, 3);
rockColumn(0, 34, 16.6, 8, 4, -14.5, 24, 0xb4c6f0, 1, 0.5);
for (const sx of [-1, 1]) {
  pillar(sx * 14, 31, 6, 26, true, true); banner(sx * 11.4, 20, 31, sx > 0 ? Math.PI / 2 : -Math.PI / 2, 3.4, 10);
  torchBlock(sx * 9, 40, 6, true); torchBlock(sx * 15.5, 37, 6);
  crystalCluster(sx * 16, 6, 41, 1.2, 7);
}
// stairs down to the bridge
const pS = [];
for (let i = 0; i < 15; i++) {
  const zc = 25 - 0.75 * (i + 0.5), top = 6 - 0.4 * (i + 1), hh = Math.max(top + 4, 1);
  mesh(stepGeo(10.4, hh, 0.75, 0, top - hh / 2, zc, i), [stepWall, stepWall, M('floor', 1.15, 0.083), stoneSide, stepWall, stepWall], 0, top - hh / 2, zc);
  stepTrim(zc, top, 0.75, -1, top - hh);
  plat(0, zc, 5.2, 0.395, top); if (i % 4 === 1) pS.push([zc, top]);
}
stairPosts(pS);
// ---- main bridge ----
bridge(0, 4.2, 19.1, 9.8, 0.03, false);
// ---- C: central rune island ----
rockColumn(0, -22, 16.3, 7, -1.5, -14.5, 28);
disc(0, -22, 17, 0, 3);
for (const [px, pz, h] of [[-13, -12, 15], [13, -12, 18], [-16, -22, 14], [16, -22, 17], [-12, -33, 16]]) pillar(px, pz, 0, h, true, h === 14);
for (const [x, z, l] of [[-7, -7, false], [7, -7, false], [0, -4.5, false], [-9, -37, true], [9, -37, false]]) torchBlock(x, z, 0, l);
crystalCluster(-13, 0, -17, 1.3, 7); crystalCluster(13, 0, -28, 1.1, 6);
banner(-12.9, 11, -10.2, 0, 3, 8); banner(13, 12, -10.2, 0, 3, 9);
// ---- stairs up to the dais ----
const pD = [];
for (let i = 0; i < 13; i++) {
  const zc = -31 - 0.78 * (i + 0.5), top = 0.42 * (i + 1);
  mesh(stepGeo(10.4, top + 4, 0.78, 0, top - (top + 4) / 2, zc, i), [stepWall, stepWall, M('floor', 1.15, 0.087), stoneSide, stepWall, stepWall], 0, top - (top + 4) / 2, zc);
  stepTrim(zc, top, 0.78, 1, -4);
  plat(0, zc, 5.2, 0.4, top); if (i % 4 === 2) pD.push([zc, top]);
}
stairPosts(pD);
mesh(new THREE.BoxGeometry(9.6, 16, 3.2), M('wall', 1.3, 2), 0, -6.5, -41.6); shore.push({ t: 'b', x: 0, z: -41.6, hw: 4.8, hd: 1.6 });
// ---- D: dais ----
const DT = 5.5, Z0 = -53;
rockColumn(0, Z0, 13.8, 8, DT - 2, -14.5, 26, 0xb4c6f0, 1, 0.8);
slab(0, Z0, 30, 24, DT, 4);
pillar(-10, Z0 - 4, DT, 21, true, true); pillar(10, Z0 - 4, DT, 17, true);
const archMat = M('wall', 4, 1.6), shardMat = M('wall', 0.3, 0.25);
const arch = mesh(new THREE.TorusGeometry(10, 1.25, 12, 48, Math.PI * 0.62), archMat, 0, DT + 22.7, Z0 - 4); arch.rotation.z = Math.PI * 0.38;
const archShard = [];
for (const [x, y, z, s] of [[5.5, 27, 0, 1.4], [8, 24.5, 0.5, 1.0], [3.8, 31.5, -0.4, 0.9], [9.2, 21, 1.2, 0.8], [6.8, 29.5, 0.2, 0.7]]) {
  const sh = mesh(new THREE.BoxGeometry(1.6 * s, 1.2 * s, 1.5 * s), shardMat, x, DT + y, Z0 - 4 + z); sh.rotation.set(rnd() * 3, rnd() * 3, rnd() * 3); sh.userData = { by: sh.position.y, ph: rnd() * 6 }; archShard.push(sh);
}
const heroMat = crystalMaterial(1.4);
const hero = new THREE.Group(); hero.position.set(0, DT + 15, Z0 - 4); scene.add(hero);
const heroCore = mesh(new THREE.OctahedronGeometry(2.4, 0), heroMat, 0, 0, 0, { parent: hero, cast: false }); heroCore.scale.y = 2.4;
const heroTip = mesh(new THREE.OctahedronGeometry(1.2, 0), new THREE.MeshBasicMaterial({ color: 0xe2feff }), 0, 0, 0, { parent: hero, cast: false, rec: false }); heroTip.scale.y = 2.6;
const orbiters = [];
for (let i = 0; i < 9; i++) { const o = mesh(new THREE.OctahedronGeometry(0.4 + rnd() * 0.5, 0), heroMat, 0, 0, 0, { parent: hero, cast: false }); o.userData = { a: i / 9 * Math.PI * 2, r: 4.5 + rnd() * 3, y: (rnd() - 0.5) * 7, sp: 0.2 + rnd() * 0.3 }; o.scale.y = 1.8; orbiters.push(o); }
const heroHalo = glowSprite('rgba(110,250,255,.9)', 24, 0.45, 0, DT + 15, Z0 - 4);
const heroLight = new THREE.PointLight(0x4ff0ff, 95, 70, 1.5); heroLight.position.set(0, DT + 14, Z0 - 2); scene.add(heroLight);
crystalCluster(-12, DT, Z0 + 5, 1.4, 8, true); crystalCluster(12, DT, Z0 + 5, 1.4, 8); crystalCluster(0, DT, Z0 - 10, 1.5, 9);
for (const [x, z, l] of [[-6, Z0 + 9.5, false], [6, Z0 + 9.5, false], [-13, Z0 - 8, true], [13, Z0 - 8, true]]) torchBlock(x, z, DT, l);
banner(-4.6, DT + 12, Z0 - 11.6, 0, 3.6, 10); banner(4.6, DT + 12, Z0 - 11.6, 0, 3.6, 10);
// ---- side bridges + islands ----
bridge(-26, -22, 26, 7, 0.03, true);
rockColumn(-48, -22, 10.4, 5.5, -1.5, -14.5, 20); disc(-48, -22, 11, 0, 3); runeCircle(-48, 0, -22, 12);
torchBlock(-52, -17, 0, true); torchBlock(-52, -27, 0); pillar(-44, -28, 0, 12); pillar(-44, -16, 0, 12);
crystalCluster(-54, 0, -22, 1.5, 8, true); banner(-55.6, 8, -22, Math.PI / 2, 3.4, 9);
bridge(26, -24, 26, 7, 0.03, true);
rockColumn(48, -24, 10.4, 5.5, -1.5, -14.5, 20); disc(48, -24, 11, 0, 3);
torchBlock(52, -19, 0, true); torchBlock(52, -29, 0); pillar(44, -30, 0, 14); pillar(44, -18, 0, 14);
crystalCluster(54, 0, -24, 1.4, 7, true); banner(55.6, 8, -24, -Math.PI / 2, 3.4, 9);

// ---- ruins attached to the cavern wall ----
function tower(x, z, y, w, h, ry = 0) {
  const g = new THREE.Group(); g.position.set(x, y, z); g.rotation.y = ry; scene.add(g);
  mesh(new THREE.BoxGeometry(w, h, w), M('wall', w / 6, h / 7), 0, h / 2, 0, { parent: g });
  mesh(new THREE.BoxGeometry(w + 1.2, 1.2, w + 1.2), M('wall', 1, 0.3), 0, h + 0.6, 0, { parent: g });
  wbox(w + 0.8, 1.0, w + 0.8, 0, 0.5, 0, g); wbox(w + 0.44, 0.46, w + 0.44, 0, h * 0.4, 0, g); wbox(w + 0.6, 0.42, w + 0.6, 0, h - 0.22, 0, g);
  for (let i = 0; i < 4; i++) for (const s of [-1, 1]) {
    mesh(new THREE.BoxGeometry(1.2, 1.4, 1.2), M('wall', 0.3, 0.3), s * (w / 2 + 0.3), h + 1.9, -w / 2 + 1 + i * (w - 2) / 3, { parent: g });
    mesh(new THREE.BoxGeometry(1.2, 1.4, 1.2), M('wall', 0.3, 0.3), -w / 2 + 1 + i * (w - 2) / 3, h + 1.9, s * (w / 2 + 0.3), { parent: g });
  }
  for (const [pz, r] of [[w / 2 + 0.05, 0], [-w / 2 - 0.05, Math.PI]]) {
    const win = mesh(new THREE.PlaneGeometry(1.6, 3), new THREE.MeshBasicMaterial({ color: 0xffb257, side: THREE.DoubleSide }), 0, h * 0.6, pz, { parent: g, cast: false, rec: false }); win.rotation.y = r;
    wbox(2.5, 0.32, 0.5, 0, h * 0.6 - 1.66, pz, g); wbox(2.5, 0.38, 0.5, 0, h * 0.6 + 1.69, pz, g); for (const jx of [-0.98, 0.98]) wbox(0.36, 3.0, 0.4, jx, h * 0.6, pz, g);
  }
  return g;
}
function arcade(x, y, z, ry, n, span = 9, H = 10) {
  const g = new THREE.Group(); g.position.set(x, y, z); g.rotation.y = ry; scene.add(g);
  for (let i = 0; i < n; i++) { mesh(archGeo(span, H, span / 2 - 1, 3.2), M('wall', 0.2, 0.2), 0, 0, (i - (n - 1) / 2) * span, { parent: g }); wbox(3.6, 1.0, 0.8, 0, span / 2 - 1 + 0.4, (i - (n - 1) / 2) * span, g); }
  wbox(3.56, 0.34, n * span + 0.3, 0, H - 0.2, 0, g); wbox(4.6, 0.38, n * span + 1.6, 0, H + 1.4 + 0.17, 0, g);
  mesh(new THREE.BoxGeometry(4, 1.4, n * span + 1), M('wall', 1, 4), 0, H + 0.7, 0, { parent: g });
  return g;
}
const LEDGES = [ // [angle, y, radius, kind]   angle: x=cos a, z=sin a   (a = -PI/2 is the far wall)
  [-1.57 - 0.62, 18, 11, 't'], [-1.57 + 0.62, 26, 10, 'a'], [-1.57 - 1.1, 34, 9, 't'], [-1.57 + 1.15, 40, 9, 'a'],
  [-3.14, 12, 10, 'a'], [-3.14 + 0.5, 26, 10, 't'], [-0.05, 14, 10, 't'], [0.45, 30, 9, 'a'],
  [1.57 + 0.6, 12, 10, 'a'], [1.57 - 0.6, 20, 10, 't'], [1.57, 32, 9, 't'], [-2.4, 44, 8, 'a'], [-0.7, 46, 8, 't'],
];
const ledgeInfo = [];
for (const [a, y, r, kind] of LEDGES) {
  const R = shellR(a, y) - r * 0.55, x = Math.cos(a) * R, z = Math.sin(a) * R; ledgeInfo.push({ a, x, y, z, r });
  rockColumn(x, z, r * 0.88, r * 0.35, y - 1, -14.5, 14);
  mesh(new THREE.CylinderGeometry(r, r, 1.6, 22), [M('wall', r, 0.3), M('floor', r / 4, r / 4), M('rock', 1, 1)], x, y - 0.8, z);
  ring(r + 0.26, r + 0.26, 0.42, 22, x, y - 0.24, z);
  platDisc(x, z, r, y);
  const ix = Math.cos(a) * (R - r * 0.25), iz = Math.sin(a) * (R - r * 0.25);
  if (kind === 't') tower(ix, iz, y, 5 + (r > 9.5 ? 2 : 0.5), 12 + (r * 1.3), -a);
  else arcade(ix, y, iz, -a, 2, 8.5, 9 + (r > 9.5 ? 3 : 0));
  const ta = a + 0.5; torchBlock(Math.cos(ta) * (R - r * 0.55), Math.sin(ta) * (R - r * 0.55), y, false);
  if (kind === 'a') crystalCluster(Math.cos(a - 0.45) * (R - r * 0.6), y, Math.sin(a - 0.45) * (R - r * 0.6), 1.3, 6);
}

// ---- waterfalls: sheets that free-fall straight down and only step inward where a terrace catches them ----
const fallMat = seed => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, side: THREE.DoubleSide, fog: true, uniforms: { ...FOG_U(), t: TIME, seed: { value: seed } },
  vertexShader: `attribute float aH; varying vec2 vUv; varying float vH; varying vec3 vW;
    #include <fog_pars_vertex>
    void main(){ vUv = uv; vH = aH; vec4 wp = modelMatrix * vec4(position, 1.0); vW = wp.xyz; vec4 mvPosition = viewMatrix * wp; gl_Position = projectionMatrix * mvPosition;
      #include <fog_vertex>
    }`,
  fragmentShader: `uniform float t, seed; varying vec2 vUv; varying float vH; varying vec3 vW;
    #include <fog_pars_fragment>
    ${NOISE_GLSL}
    void main(){
      float x = vUv.x, d = vUv.y, sp = d - t * 15.0;
      float n1 = vnoise2(vec2(x * 7.0 + seed, sp * 0.085));
      float n2 = vnoise2(vec2(x * 19.0 + seed * 2.3, sp * 0.19 + 3.0));
      float n3 = vnoise2(vec2(x * 43.0 - seed, sp * 0.34));
      float s = n1 * 0.5 + n2 * 0.33 + n3 * 0.17;
      float edge = min(x, 1.0 - x) * 2.0;
      float body = smoothstep(0.0, 0.5, edge + (n1 - 0.5) * 0.5);
      float streak = smoothstep(0.57, 0.68, s), soft = smoothstep(0.3, 0.6, s);
      vec3 col = mix(vec3(0.03, 0.12, 0.34), vec3(0.09, 0.27, 0.56), soft);
      col = mix(col, vec3(0.40, 0.60, 0.84), streak * 0.85);
      float flatness = abs(normalize(cross(dFdx(vW), dFdy(vW))).y);
      float foam = max(smoothstep(2.5, 0.0, d), smoothstep(7.0, 0.5, vH + (n2 - 0.5) * 5.0));
      foam = max(foam, smoothstep(0.35, 0.8, flatness));
      col = mix(col, vec3(0.60, 0.78, 0.92), foam * 0.8);
      float a = body * mix(0.5, 0.92, max(streak, foam)) * smoothstep(0.0, 0.8, d);
      #ifdef USE_FOG
        col = mix(col, vec3(0.16, 0.36, 0.66), (1.0 - exp(-fogDensity * fogDensity * vFogDepth * vFogDepth)) * 0.5);
      #endif
      gl_FragColor = vec4(col, a);
    }`
});
const falls = [], fallBases = [], puffs = [];
for (const [a, y1, wr] of FALL_DEFS) {
  const cols = 12, rows = 84, pos = [], uv = [], aH = [], idx = [], rMin = new Array(cols + 1).fill(1e9), len = new Array(cols + 1).fill(0), prev = [];
  const ox = Math.cos(a) * 88, oz = Math.sin(a) * 88; let baseR = 88;
  for (let j = 0; j <= rows; j++) {
    const y = y1 - (y1 - WATER_Y + 0.4) * j / rows, fallen = y1 - y;
    for (let i = 0; i <= cols; i++) {
      const aa = a + (i / cols - 0.5) * wr * (1 + 0.3 * Math.min(1, fallen / 45));
      rMin[i] = Math.min(rMin[i], shellR(aa, y) - 0.8);          // never moves back toward the wall once it has left it
      const r = rMin[i] - 1.6 * (1 - Math.exp(-fallen / 5)), x = Math.cos(aa) * r, z = Math.sin(aa) * r;
      if (prev[i]) len[i] += Math.hypot(x - prev[i][0], y - prev[i][1], z - prev[i][2]);
      prev[i] = [x, y, z]; pos.push(x - ox, y, z - oz); uv.push(i / cols, len[i]); aH.push(y - WATER_Y);
      if (j === rows && i === cols / 2) baseR = r;
    }
  }
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) { const k = j * (cols + 1) + i; idx.push(k, k + cols + 1, k + 1, k + 1, k + cols + 1, k + cols + 2); }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); geo.setAttribute('aH', new THREE.Float32BufferAttribute(aH, 1)); geo.setIndex(idx);
  falls.push(mesh(geo, fallMat(rnd() * 20), ox, 0, oz, { cast: false, rec: false }));
  const bx = Math.cos(a) * baseR, bz = Math.sin(a) * baseR, w = wr * baseR * 1.3;
  fallBases.push({ x: bx, z: bz, a, w });
  // the rock spout the water pours out from under
  for (const [da, dy, s] of [[-wr * 0.62, 0.4, 3.2], [wr * 0.62, 0.1, 3.6], [0, 3.6, 4.4]]) {
    const R = shellR(a + da, y1 + dy) - 0.4, m = mesh(boulderGeo, M('rock', 2, 2, 0xbccaee), Math.cos(a + da) * R, y1 + dy, Math.sin(a + da) * R, { cast: false, rec: false });
    m.scale.set(s, s * 0.8, s * 1.1); m.rotation.set(rnd() * 3, rnd() * 3, rnd() * 3);
  }
  const rt0 = shellR(a, y1) - 3; glowSprite('rgba(210,244,255,.85)', 8, 0.14, Math.cos(a) * rt0, y1 - 1.5, Math.sin(a) * rt0);
  // mist billowing off the impact
  for (let k = 0; k < 6; k++) {
    const off = (rnd() - 0.5) * w, inn = 1 + rnd() * 5;
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: radial('rgba(226,243,255,1)'), transparent: true, depthWrite: false, opacity: 0 }));
    s.position.set(bx - Math.sin(a) * off - Math.cos(a) * inn, WATER_Y, bz + Math.cos(a) * off - Math.sin(a) * inn);
    s.userData = { ph: rnd(), sp: 0.1 + rnd() * 0.09, size: 9 + rnd() * 9, rise: 6 + rnd() * 7 }; scene.add(s); puffs.push(s);
  }
}

// ---- rocks breaking the waterline (one instanced draw) ----
{
  const spots = [], addRock = (x, z, s) => { spots.push([x, z, s]); shore.push({ t: 'c', x, z, r: s * 0.78 }); };
  for (const c of shore.filter(o => o.t === 'col')) { const n = 5 + Math.floor(rnd() * 4); for (let k = 0; k < n; k++) { const a = rnd() * Math.PI * 2, rr = c.rW * (1.0 + rnd() * 0.5); addRock(c.cx + Math.cos(a) * rr * c.sx, c.cz + Math.sin(a) * rr * c.sz, 0.9 + rnd() * 1.9); } }
  for (let i = 0; i < 84; i++) { const a = rnd() * Math.PI * 2, R = shellR(a, WATER_Y) - 0.5 - rnd() * 5; addRock(Math.cos(a) * R, Math.sin(a) * R, 1.6 + rnd() * 3.6); }
  for (const b of fallBases) for (let k = 0; k < 4; k++) { const a = rnd() * 6.28, rr = 4 + rnd() * 6; addRock(b.x + Math.cos(a) * rr, b.z + Math.sin(a) * rr, 1.2 + rnd() * 2); }
  const im = new THREE.InstancedMesh(boulderGeo, M('rock', 2, 2, 0xb4c6f0), spots.length), d = new THREE.Object3D();
  spots.forEach(([x, z, s], i) => { d.position.set(x, WATER_Y - s * 0.12, z); d.scale.set(s * (0.8 + rnd() * 0.6), s * (0.5 + rnd() * 0.5), s * (0.8 + rnd() * 0.6)); d.rotation.set(rnd() * 0.5, rnd() * 6, rnd() * 0.5); d.updateMatrix(); im.setMatrixAt(i, d.matrix); });
  im.castShadow = false; im.receiveShadow = true; scene.add(im);
}

// ---- water: a baked shore-distance field drives foam, ripple rings and shallows; cel caustics drift on top ----
const HALF = 128;
const shoreTex = (() => {
  const N = 512, cell = 2 * HALF / N, ds = new Float32Array(N * N), df = new Float32Array(N * N).fill(28);
  const wallR = new Float32Array(1025); for (let k = 0; k <= 1024; k++) wallR[k] = shellR(k / 1024 * Math.PI * 2 - Math.PI, WATER_Y);
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const x = (i + 0.5) * cell - HALF, z = (j + 0.5) * cell - HALF; ds[j * N + i] = Math.min(16, wallR[Math.round((Math.atan2(z, x) + Math.PI) / (Math.PI * 2) * 1024)] - Math.hypot(x, z)); }
  const stamp = (arr, x0, z0, ext, fn) => {
    const i0 = Math.max(0, Math.floor((x0 - ext + HALF) / cell)), i1 = Math.min(N - 1, Math.ceil((x0 + ext + HALF) / cell)), j0 = Math.max(0, Math.floor((z0 - ext + HALF) / cell)), j1 = Math.min(N - 1, Math.ceil((z0 + ext + HALF) / cell));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) { const q = fn((i + 0.5) * cell - HALF, (j + 0.5) * cell - HALF), k = j * N + i; if (q < arr[k]) arr[k] = q; }
  };
  for (const o of shore) {
    if (o.t === 'c') stamp(ds, o.x, o.z, o.r + 16, (x, z) => Math.hypot(x - o.x, z - o.z) - o.r);
    else if (o.t === 'b') stamp(ds, o.x, o.z, Math.max(o.hw, o.hd) + 16, (x, z) => { const ax = Math.abs(x - o.x) - o.hw, az = Math.abs(z - o.z) - o.hd; return Math.hypot(Math.max(ax, 0), Math.max(az, 0)) + Math.min(Math.max(ax, az), 0); });
    else stamp(ds, o.cx, o.cz, o.rW * 1.5 * Math.max(o.sx, o.sz) + 16, (x, z) => { const dx = (x - o.cx) / o.sx, dz = (z - o.cz) / o.sz; return (Math.hypot(dx, dz) - o.rad(Math.atan2(dz, dx))) * Math.min(o.sx, o.sz); });
  }
  for (const b of fallBases) stamp(df, b.x, b.z, b.w / 2 + 28, (x, z) => { const px = x - b.x, pz = z - b.z, u = Math.max(-b.w / 2, Math.min(b.w / 2, -px * Math.sin(b.a) + pz * Math.cos(b.a))); return Math.hypot(px + Math.sin(b.a) * u, pz - Math.cos(b.a) * u); });
  const d = new Uint8Array(N * N * 4);
  for (let k = 0; k < N * N; k++) { d[k * 4] = Math.max(0, Math.min(255, ds[k] / 16 * 255)); d[k * 4 + 1] = Math.max(0, Math.min(255, df[k] / 28 * 255)); d[k * 4 + 3] = 255; }
  const t = new THREE.DataTexture(d, N, N, THREE.RGBAFormat); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
})();
const water = mesh(new THREE.CircleGeometry(134, 96), new THREE.ShaderMaterial({
  fog: true, uniforms: { ...FOG_U(), t: TIME, shoreTex: { value: shoreTex }, uHalf: { value: HALF } },
  vertexShader: `varying vec3 vW;
    #include <fog_pars_vertex>
    void main(){ vec4 wp = modelMatrix * vec4(position, 1.0); vW = wp.xyz; vec4 mvPosition = viewMatrix * wp; gl_Position = projectionMatrix * mvPosition;
      #include <fog_vertex>
    }`,
  fragmentShader: `uniform float t, uHalf; uniform sampler2D shoreTex; varying vec3 vW;
    #include <fog_pars_fragment>
    ${NOISE_GLSL}
    vec2 h22(vec2 p){ return vec2(h21(p), h21(p + 17.31)); }
    float voro(vec2 p){ vec2 i = floor(p), f = fract(p); float f1 = 9.0, f2 = 9.0;
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){ vec2 g = vec2(float(x), float(y)); vec2 o = 0.5 + 0.42 * sin(t * 0.8 + 6.2831 * h22(i + g)); float dd = length(g + o - f); if (dd < f1){ f2 = f1; f1 = dd; } else if (dd < f2) f2 = dd; }
      return f2 - f1; }
    void main(){
      vec2 p = vW.xz; vec4 sh = texture2D(shoreTex, p / (2.0 * uHalf) + 0.5); float ds = sh.r * 16.0, df = sh.g * 28.0;
      vec3 toC = cameraPosition - vW; float dist = length(toC); vec3 V = toC / dist;
      vec2 w = vec2(vnoise2(p * 0.045 + t * 0.05), vnoise2(p * 0.045 + 31.7 - t * 0.04)) * 5.0;
      float wide = dist * 0.0005, lod = smoothstep(210.0, 70.0, dist);
      vec2 w2 = (vec2(vnoise2(p * 0.33 + 3.0), vnoise2(p * 0.33 + 41.0)) - 0.5) * 1.7;      // wobble, so the cells never read as straight-edged tiles
      float cm = smoothstep(0.42, 0.70, vnoise2(p * 0.06 + 11.0 + t * 0.03) * 0.7 + vnoise2(p * 0.17 - t * 0.02) * 0.3);                   // caustics come and go in patches
      float l1 = smoothstep(0.07 + wide, 0.0, voro((p + w + w2) * 0.21));
      float l2 = smoothstep(0.06 + wide, 0.0, voro((p - w * 0.7 + w2) * 0.43 + 7.3)) * lod;
      float fres = pow(1.0 - max(V.y, 0.0), 3.0);
      float tone = vnoise2(p * 0.03 + t * 0.02) * 0.6 + vnoise2(p * 0.09 - t * 0.03) * 0.4;
      vec3 col = mix(vec3(0.006, 0.045, 0.27), vec3(0.014, 0.16, 0.60), smoothstep(0.25, 0.8, tone));
      col = mix(col, vec3(0.05, 0.42, 0.78), smoothstep(7.0, 0.5, ds) * 0.7);                       // shallows
      float pool = smoothstep(60.0, 6.0, distance(p, vec2(8.0, -28.0)));                            // moonlight pooling under the opening
      col += vec3(0.02, 0.12, 0.20) * pool;
      col += vec3(0.02, 0.30, 0.34) * exp(-distance(p, vec2(0.0, -57.0)) * 0.07);                   // glow under the great crystal
      col += vec3(0.35, 0.85, 1.0) * (l1 * 0.5 + l2 * 0.3) * ((0.05 + 0.5 * cm) * (0.75 + 0.6 * pool) + 0.4 * smoothstep(8.0, 0.0, ds));
      col = mix(col, vec3(0.10, 0.30, 0.62), fres * 0.5);                                           // mist reflected at grazing angles
      float fn = vnoise2(p * 0.9 + t * 0.15), fn2 = vnoise2(p * 2.6 - t * 0.25);
      float edgeFoam = smoothstep(1.1, 0.25, ds + (fn - 0.5) * 1.2);
      float ring = smoothstep(0.65, 0.92, sin(ds * 2.4 - t * 1.6 + fn * 2.5)) * smoothstep(6.0, 1.2, ds) * 0.4;
      float churn = smoothstep(7.5, 1.0, df + (fn - 0.5) * 3.0 + (fn2 - 0.5) * 2.0);
      float fring = smoothstep(0.6, 0.94, sin(df * 1.1 - t * 2.6 + fn * 3.0)) * smoothstep(24.0, 6.0, df) * 0.45;
      float foam = clamp(edgeFoam + ring + churn + fring, 0.0, 1.0);
      col = mix(col, vec3(0.62, 0.82, 0.95), foam * 0.92);
      float spk = smoothstep(0.80, 0.86, vnoise2(p * 2.3 + w) * vnoise2(p * 5.1 - t * 0.7 + 3.0) * 2.0) * smoothstep(95.0, 30.0, dist);
      col += vec3(0.7, 1.0, 1.0) * spk * (0.25 + 0.8 * pool);
      #ifdef USE_FOG
        col = mix(col, vec3(0.10, 0.30, 0.60), (1.0 - exp(-fogDensity * fogDensity * vFogDepth * vFogDepth)) * 0.8);
      #endif
      gl_FragColor = vec4(col, 1.0);
    }`
}), 0, WATER_Y, 0, { cast: false, rec: false });
water.rotation.x = -Math.PI / 2;

// ---- foliage: instanced grass tufts on the platform rims + vines hanging off the stone edges ----
const tuftTex = canvasTex(256, 256, (g, w, h) => {
  for (let i = 0; i < 46; i++) {
    const x0 = w * (0.3 + rnd() * 0.4), lean = (rnd() - 0.5) * 1.5, len = h * (0.45 + rnd() * 0.5), x1 = x0 + lean * len * 0.6, y1 = h - len, bw = 7 + rnd() * 9, L = rnd();
    const gr = g.createLinearGradient(0, h, 0, y1); gr.addColorStop(0, '#1d4a2c'); gr.addColorStop(0.55, L < 0.5 ? '#3f8f3e' : '#4d9d48'); gr.addColorStop(1, L < 0.3 ? '#a8e070' : '#7cc95a');
    g.fillStyle = gr; g.beginPath(); g.moveTo(x0 - bw / 2, h); g.quadraticCurveTo(x0 - bw / 2 + lean * len * 0.15, h - len * 0.55, x1, y1); g.quadraticCurveTo(x0 + bw / 2 + lean * len * 0.15, h - len * 0.55, x0 + bw / 2, h); g.closePath(); g.fill();
  }
});
tuftTex.wrapS = tuftTex.wrapT = THREE.ClampToEdgeWrapping;
const tuftGeo = mergeGeometries([0, 1, 2].map(k => { const p = new THREE.PlaneGeometry(1, 1); p.translate(0, 0.5, 0); p.rotateY(k * Math.PI / 3); return p; }));
const tuftMat = patchToon(new THREE.MeshToonMaterial({ map: tuftTex, gradientMap: gradient, alphaTest: 0.4, side: THREE.DoubleSide }), { sway: true, upN: true, rim: 0 });
function tufts(list, parent = scene) {   // list of [x, y, z, size]
  const im = new THREE.InstancedMesh(tuftGeo, tuftMat, list.length), d = new THREE.Object3D();
  list.forEach(([x, y, z, s], i) => { d.position.set(x, y - 0.05, z); d.rotation.set(0, rnd() * 6.28, 0); d.scale.set(s * 1.5, s * (0.8 + rnd() * 0.5), s * 1.5); d.updateMatrix(); im.setMatrixAt(i, d.matrix); });
  im.castShadow = false; im.receiveShadow = true; im.userData.noG = true; parent.add(im); return im;
}
{
  const L = [], ok = (x, z) => !circles.some(c => Math.hypot(x - c.x, z - c.z) < c.r + 0.6), S = () => 0.55 + rnd() * 0.65;
  const ring = (cx, cz, y, r0, r1, n, skip) => { for (let k = 0, tries = 0; k < n && tries < n * 8; tries++) { const a = rnd() * Math.PI * 2, rr = r0 + rnd() * (r1 - r0), x = cx + Math.cos(a) * rr, z = cz + Math.sin(a) * rr; if (skip(a, x, z) || !ok(x, z)) continue; L.push([x, y, z, S()]); k++; } };
  const edge = (x0, x1, z0, z1, y, n) => { for (let k = 0; k < n; k++) { const x = x0 + rnd() * (x1 - x0), z = z0 + rnd() * (z1 - z0); if (ok(x, z)) L.push([x, y, z, S()]); } };
  ring(0, -22, 0, 15.3, 16.6, 52, a => Math.abs(Math.sin(2 * a)) < 0.6);
  ring(-48, -22, 0, 9.6, 10.6, 22, a => Math.abs(Math.atan2(Math.sin(a), Math.cos(a))) < 0.5);
  ring(48, -24, 0, 9.6, 10.6, 22, a => Math.abs(Math.atan2(Math.sin(a - Math.PI), Math.cos(a - Math.PI))) < 0.5);
  edge(-17.4, 17.4, 42.2, 42.7, 6, 20); edge(-17.5, -16.9, 25.6, 42.5, 6, 10); edge(16.9, 17.5, 25.6, 42.5, 6, 10); edge(-17.4, -6.4, 25.4, 26, 6, 7); edge(6.4, 17.4, 25.4, 26, 6, 7);
  edge(-14.5, 14.5, -64.6, -64.0, DT, 16); edge(-14.6, -14.0, -64.5, -41.5, DT, 11); edge(14.0, 14.6, -64.5, -41.5, DT, 11); edge(-14.4, -6.2, -42.0, -41.4, DT, 5); edge(6.2, 14.4, -42.0, -41.4, DT, 5);
  for (const l of ledgeInfo) ring(l.x, l.z, l.y, l.r - 1.3, l.r - 0.4, 9, (a, x, z) => Math.hypot(x, z) > shellR(Math.atan2(z, x), l.y + 1) - 1.5);
  tufts(L);
}
{
  const V = [], add = (x, yTop, z, ry, w, h) => V.push([x, yTop, z, ry, w, h]);
  for (const l of ledgeInfo) for (const da of [-1.0, -0.35, 0.3, 0.95]) { const d = l.a + Math.PI + da + (rnd() - 0.5) * 0.2, cx = Math.cos(d), cz = Math.sin(d); add(l.x + cx * (l.r + 0.07), l.y, l.z + cz * (l.r + 0.07), Math.atan2(cx, cz), 3.6 + rnd() * 2.6, 5 + rnd() * 5); }
  for (let k = 0; k < 9; k++) { const d = k / 9 * Math.PI * 2 + 0.35 + rnd() * 0.2; if (Math.abs(Math.sin(2 * d)) < 0.5) continue; add(Math.cos(d) * 17.07, 0, -22 + Math.sin(d) * 17.07, Math.atan2(Math.cos(d), Math.sin(d)), 4 + rnd() * 2, 4 + rnd() * 3.5); }
  for (const sx of [-1, 1]) {
    add(sx * 4.97, 0.03, rnd() * 2, sx * Math.PI / 2, 3.6, 3.5 + rnd() * 2); add(sx * 4.97, 0.03, 9 + rnd() * 2, sx * Math.PI / 2, 4.2, 3 + rnd() * 2);                                     // main bridge
    add(sx * 18.07, 6, 30 + rnd() * 8, sx * Math.PI / 2, 5, 5 + rnd() * 3); add(sx * (9 + rnd() * 6), 6, 24.93, Math.PI, 5, 4.5 + rnd() * 3); add(sx * (4 + rnd() * 10), 6, 43.07, 0, 5, 5 + rnd() * 3);   // plaza
    add(sx * 15.07, DT, -48 - rnd() * 10, sx * Math.PI / 2, 5, 5 + rnd() * 4); add(sx * (8 + rnd() * 5), DT, -40.93, 0, 4.6, 5 + rnd() * 3);                                                  // dais
    for (const [bx, bz] of [[-26, -22], [26, -24]]) { add(bx - 6 + rnd() * 3, 0.03, bz + sx * 3.57, sx > 0 ? 0 : Math.PI, 4, 3 + rnd() * 2.5); add(bx + 4 + rnd() * 4, 0.03, bz + sx * 3.57, sx > 0 ? 0 : Math.PI, 3.6, 3 + rnd() * 2); }   // side bridges
  }
  const ivyCut = ivyMat.clone(); ivyCut.transparent = false; ivyCut.alphaTest = 0.5; ivyCut.vertexColors = true;
  const im = new THREE.InstancedMesh(ivyGeo, ivyCut, V.length), d = new THREE.Object3D();
  V.forEach(([x, yTop, z, ry, w, h], i) => { d.position.set(x, yTop - 0.12 - h / 2, z); d.rotation.set(0, ry, 0); d.scale.set(w, h, 1); d.updateMatrix(); im.setMatrixAt(i, d.matrix); });
  im.castShadow = false; im.receiveShadow = true; im.userData.noG = true; scene.add(im);
}

// ---- floating islands ----
const floaters = [];
for (const [x, y, z, s] of [[-30, 22, 8, 1.1], [32, 18, 12, 1], [-46, 30, -50, 1.4], [44, 34, -54, 1.2], [-22, 42, -30, 0.8], [20, 48, -22, 0.7], [-6, 30, 58, 1.0]]) {
  const g0 = new THREE.IcosahedronGeometry(5 * s, 1), p = g0.attributes.position;
  for (let i = 0; i < p.count; i++) { let px = p.getX(i), py = p.getY(i), pz = p.getZ(i); if (py < 0) { py *= 1.9; const k = 1 + py / (9 * s) * 0.5; px *= Math.max(0.2, k); pz *= Math.max(0.2, k); } else py *= 0.45; const n = 1 + (hash(px, py, pz) - 0.5) * 0.25; p.setXYZ(i, px * n, py * n, pz * n); }
  g0.computeVertexNormals();
  const grp = new THREE.Group(); grp.position.set(x, y, z); scene.add(grp);
  mesh(g0, M('rock', 2, 2, 0xc4d2f4, THREE.FrontSide, true), 0, 0, 0, { parent: grp });   // object-space triplanar: the texture rides with the bobbing island
  mesh(new THREE.CylinderGeometry(4.3 * s, 4.6 * s, 0.7, 16), [M('wall', 4.6 * s, 0.14), M('floor', 1.5, 1.5), M('floor', 1.5, 1.5)], 0, 2.1 * s, 0, { parent: grp });
  crystalCluster(0, 2.4 * s, 0, 0.9 * s, 5, false, grp);
  const tl = []; for (let k = 0; k < 9; k++) { const ta = rnd() * 6.28, tr = (3.1 + rnd() * 1.0) * s; tl.push([Math.cos(ta) * tr, 2.1 * s + 0.35, Math.sin(ta) * tr, 0.5 + rnd() * 0.6]); }
  tufts(tl, grp);
  for (const va of [rnd() * 6.28, rnd() * 6.28 + 2]) { const vh = (4 + rnd() * 4) * s; ivy(Math.cos(va) * 4.5 * s, 2.1 * s + 0.5 - vh / 2, Math.sin(va) * 4.5 * s, Math.atan2(Math.cos(va), Math.sin(va)), 4 * s, vh, grp); }
  grp.userData = { by: y, ph: rnd() * 6, sp: 0.3 + rnd() * 0.3 }; floaters.push(grp);
}
// ---- hanging chains + cages ----
for (const [x, z, cy] of [[-22, 24, 56], [26, 20, 62], [-6, 4, 66], [32, -6, 58]]) {
  const top = 100, len = top - cy;
  mesh(new THREE.CylinderGeometry(0.25, 0.25, len, 6), darkM, x, (top + cy) / 2, z, { cast: false });
  for (let k = 0; k < 22; k++) { const l = mesh(new THREE.TorusGeometry(0.5, 0.14, 6, 10), darkM, x, cy + 2 + k * (len / 22), z, { cast: false }); l.rotation.y = k % 2 ? 0 : Math.PI / 2; }
  mesh(new THREE.BoxGeometry(2.2, 2.8, 2.2), new THREE.MeshToonMaterial({ color: 0x0f1422, wireframe: true, gradientMap: gradient }), x, cy, z, { cast: false });
  mesh(new THREE.SphereGeometry(0.6, 10, 8), new THREE.MeshBasicMaterial({ color: 0xffd27a, fog: false }), x, cy, z, { cast: false, rec: false });
  glowSprite('rgba(255,200,110,.9)', 7, 0.5, x, cy, z);
}
// ---- mist, motes ----
const mist = [];
for (let i = 0; i < 90; i++) {
  const s = 14 + rnd() * 22, m = mesh(new THREE.PlaneGeometry(s, s), new THREE.MeshBasicMaterial({ map: radial('rgba(150,205,255,.55)'), transparent: true, depthWrite: false, opacity: 0.18, blending: THREE.AdditiveBlending, fog: false }), (rnd() - 0.5) * 170, -13 + rnd() * 9, (rnd() - 0.5) * 170, { cast: false, rec: false });
  m.rotation.x = -Math.PI / 2; m.userData = { ph: rnd() * 6, sp: 0.2 + rnd() * 0.3 }; mist.push(m);
}
const moteN = 1200, mp = new Float32Array(moteN * 3);
for (let i = 0; i < moteN; i++) { mp[i * 3] = (rnd() - 0.5) * 120; mp[i * 3 + 1] = -10 + rnd() * 70; mp[i * 3 + 2] = (rnd() - 0.5) * 120; }
const motes = new THREE.Points(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(mp, 3)), new THREE.PointsMaterial({ color: 0xaaf4ff, size: 0.3, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false, map: radial('rgba(255,255,255,1)') }));
scene.add(motes);

// ======================= player (placeholder box) =======================
const player = new THREE.Group(); scene.add(player);
const body = mesh(new THREE.BoxGeometry(1, 1.8, 1), flat(0xd89a34), 0, 0.9, 0, { parent: player });
mesh(new THREE.BoxGeometry(0.4, 0.4, 0.5), flat(0xd4482a), 0, 1.3, -0.7, { parent: player });
// carry light hangs well above the head: close over the box it blew the top face out into a bloom glow (same pool on the floor: brighter, farther)
const plLight = new THREE.PointLight(0xffe0a0, 6, 14, 1.8); plLight.position.set(0, 5.2, 0); player.add(plLight);
const SPAWN = [0, 6, 37];
player.position.set(...SPAWN);
const cam = { yaw: 0, pitch: 0.34, dist: 11, free: null };

// ======================= static batching =======================
// ~1000 small props share ~100 materials: bake every static, opaque mesh into one geometry per material (cuts draw calls ~10x)
{
  const dyn = new Set([player, hero, ...floaters, ...archShard, ...banners, ...falls, water, bigShaft, rays, skyDisc]);
  const buckets = new Map(), gone = [], _m = new THREE.Matrix4();
  scene.updateMatrixWorld(true);
  scene.traverse(o => {
    if (!o.isMesh || o.isInstancedMesh || o.renderOrder !== 0 || o.userData.noG) return;
    for (let q = o; q; q = q.parent) if (dyn.has(q)) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    if (mats.some(m => m.transparent || m.wireframe || m.vertexColors || (m.isShaderMaterial && m !== crystalMat)) || o.matrixWorld.determinant() < 0) return;
    const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry, n = g.attributes.position.count;
    if (!g.attributes.normal || !g.attributes.uv) return;
    const groups = Array.isArray(o.material) ? (g.groups.length ? g.groups : [{ start: 0, count: n, materialIndex: 0 }]) : [{ start: 0, count: n, materialIndex: 0 }];
    for (const gr of groups) {
      const mat = mats[gr.materialIndex]; if (!mat) continue;
      const start = gr.start, count = Math.min(gr.count, n - gr.start), part = new THREE.BufferGeometry();
      for (const [name, size] of [['position', 3], ['normal', 3], ['uv', 2]]) part.setAttribute(name, new THREE.BufferAttribute(g.attributes[name].array.slice(start * size, (start + count) * size), size));
      part.applyMatrix4(_m.copy(o.matrixWorld));
      const key = mat.uuid + (o.castShadow ? 'c' : '-') + (o.receiveShadow ? 'r' : '-');
      if (!buckets.has(key)) buckets.set(key, { mat, cast: o.castShadow, rec: o.receiveShadow, parts: [] });
      buckets.get(key).parts.push(part);
    }
    gone.push(o);
  });
  gone.forEach(o => { o.removeFromParent(); });
  for (const b of buckets.values()) { const m = new THREE.Mesh(mergeGeometries(b.parts), b.mat); m.castShadow = b.cast; m.receiveShadow = b.rec; scene.add(m); }
  window.__baked = { meshes: gone.length, batches: buckets.size };
}

// ======================= post-processing =======================
const rt = new THREE.WebGLRenderTarget(innerWidth, innerHeight, { samples: 2, type: THREE.HalfFloatType });     // SMAA finishes the edges: 2x MSAA is enough underneath
const composer = new EffectComposer(renderer, rt);
composer.addPass(new RenderPass(scene, camera));
// shared G-buffer (view normals + depth) feeding both the ambient occlusion and the optional ink outlines
const nTarget = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthTexture: new THREE.DepthTexture(4, 4) });
nTarget.depthTexture.type = THREE.UnsignedIntType;
const normalMat = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
// ground-truth ambient occlusion: grounds every prop, darkens the creases between terraces and under bridges
const gtao = new GTAOPass(scene, camera, innerWidth, innerHeight, { depthTexture: nTarget.depthTexture, normalTexture: nTarget.texture });
gtao.updateGtaoMaterial({ radius: 4.5, distanceExponent: 1.35, thickness: 0.9, distanceFallOff: 1.0, scale: 1.5, samples: 24, screenSpaceRadius: false });
gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 7.5, rings: 2, samples: 17 });
gtao.blendIntensity = 1.0;      // heavy contact shadow in every crease, corner and under every overhang
// GTAO is physically mild: double how much light it takes away (a linear gain keeps the falloff long and soft, unlike a power curve),
// floored at 0.2 so no face goes black
gtao.blendMaterial.uniforms.aoGain = { value: 1.9 };
gtao.blendMaterial.uniforms.aoFloor = { value: 0.51 };
gtao.blendMaterial.fragmentShader = 'uniform float aoGain, aoFloor;\n' + gtao.blendMaterial.fragmentShader.replace('vec4 texel = texture2D( tDiffuse, vUv );', 'vec4 texel = texture2D( tDiffuse, vUv ); texel.rgb = max(1.0 - (1.0 - clamp(texel.rgb, 0.0, 1.0)) * aoGain, vec3(aoFloor));');
gtao.blendMaterial.needsUpdate = true;
composer.addPass(gtao);
const inkPass = new ShaderPass({
  uniforms: { tDiffuse: { value: null }, tNormal: { value: null }, tDepth: { value: null }, res: { value: new THREE.Vector2(1, 1) }, px: { value: 1.6 }, near: { value: 0.1 }, far: { value: 400 }, ink: { value: new THREE.Color(0x070d22) } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
  fragmentShader: `
    uniform sampler2D tDiffuse, tNormal, tDepth; uniform vec2 res; uniform float px, near, far; uniform vec3 ink; varying vec2 vUv;
    float lin(vec2 uv){ float z = texture2D(tDepth, uv).x; return (near * far) / (far - z * (far - near)); }
    void main(){
      vec4 c = texture2D(tDiffuse, vUv); vec2 o = px / res;
      vec2 d[4]; d[0]=vec2(o.x,0.); d[1]=vec2(-o.x,0.); d[2]=vec2(0.,o.y); d[3]=vec2(0.,-o.y);
      vec3 n0 = texture2D(tNormal, vUv).xyz; float z0 = lin(vUv); float e = 0.;
      for (int i=0;i<4;i++){ vec3 n = texture2D(tNormal, vUv + d[i]).xyz; float z = lin(vUv + d[i]); e += length(n - n0) * 0.9; e += abs(z - z0) / max(z0, 0.5) * 9.0; }
      e = smoothstep(0.6, 1.2, e) * clamp(1.3 - z0 / 110., 0.12, 1.);
      gl_FragColor = vec4(mix(c.rgb, ink, e * 0.92), c.a);
    }`
});
inkPass.uniforms.tNormal.value = nTarget.texture; inkPass.uniforms.tDepth.value = nTarget.depthTexture;   // ShaderPass clones uniforms and drops RT textures: reassign
composer.addPass(inkPass);
composer.addPass(new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.34, 0.8, 0.8));
composer.addPass(new OutputPass());
const gradePass = new ShaderPass({   // lens + grade: chromatic fringe, unsharp mask, saturation / contrast, split toning, vignette, film grain
  uniforms: { tDiffuse: { value: null }, res: { value: new THREE.Vector2(1, 1) }, time: { value: 0 }, ca: { value: 1.0 }, sharp: { value: 0.35 }, grain: { value: 0.035 }, vig: { value: 1.0 } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
  fragmentShader: `uniform sampler2D tDiffuse; uniform vec2 res; uniform float time, ca, sharp, grain, vig; varying vec2 vUv;
    float h21(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
    void main(){
      vec2 q = vUv - .5; float r2 = dot(q, q);
      vec3 c = texture2D(tDiffuse, vUv).rgb;                                                   // no chromatic fringe: it smeared blue/orange along every stone edge
      vec2 px = 1.0 / res;                                                                     // unsharp mask: crisper stone joints and painted edges
      vec3 bl = ( texture2D(tDiffuse, vUv + vec2(px.x, 0.)).rgb + texture2D(tDiffuse, vUv - vec2(px.x, 0.)).rgb + texture2D(tDiffuse, vUv + vec2(0., px.y)).rgb + texture2D(tDiffuse, vUv - vec2(0., px.y)).rgb ) * .25;
      c += clamp(c - bl, -.12, .12) * sharp * 2.0;
      c = max(c, vec3(0.));
      float l = dot(c, vec3(.299,.587,.114));
      c = mix(vec3(l), c, 1.14); c = (c - .42) * 1.28 + .42; c = mix(c, c * c * (3.0 - 2.0 * clamp(c, 0., 1.)), .35);
      c *= mix(vec3(.94,.98,1.06), vec3(1.06,1.0,.93), smoothstep(.22,.8,l));
      float v = smoothstep(.95,.3,length(q * vec2(1.15,1.))); c *= mix(1.0 - .5 * vig, 1., v);
      c += (h21(vUv * res + fract(time * 7.13) * 91.7) - .5) * grain * (1.0 - .5 * l);        // fine grain, strongest in the shadows
      gl_FragColor = vec4(max(c, vec3(0.)),1.); }`
});
composer.addPass(gradePass);
composer.addPass(new SMAAPass());
let outlines = false, aoOn = true;          // outlines default OFF (toggle with O), ambient occlusion default ON (toggle with G)
let gHide = null;
const _sz = new THREE.Vector2(), _cc = new THREE.Color(), G_CLEAR = new THREE.Color().setRGB(0.5, 0.5, 1.0);
renderer.info.autoReset = false;
function renderGBuffer() {
  // everything see-through or self-lit stays out of the normal/depth buffer (cached once: the scene is static)
  gHide ??= (() => { const l = []; scene.traverse(o => { const m = o.material; if (o.isSprite || o.isPoints || o.userData.noG || (m && !Array.isArray(m) && (m.transparent || m.wireframe || m.blending === THREE.AdditiveBlending))) l.push(o); }); return l; })();
  const vis = gHide.map(o => o.visible); gHide.forEach(o => o.visible = false);
  renderer.getDrawingBufferSize(_sz);
  if (nTarget.width !== _sz.x || nTarget.height !== _sz.y) nTarget.setSize(_sz.x, _sz.y);
  inkPass.uniforms.res.value.copy(_sz); inkPass.uniforms.px.value = 1.5 * Math.max(1, _sz.y / 800);
  inkPass.uniforms.near.value = camera.near; inkPass.uniforms.far.value = camera.far;
  const bg = scene.background, fog = scene.fog, sh = renderer.shadowMap.autoUpdate, ca = renderer.getClearAlpha(); renderer.getClearColor(_cc);
  scene.overrideMaterial = normalMat; scene.background = null; scene.fog = null; renderer.shadowMap.autoUpdate = false; renderer.setClearColor(G_CLEAR, 1);
  renderer.setRenderTarget(nTarget); renderer.clear(); renderer.render(scene, camera); renderer.setRenderTarget(null);
  scene.overrideMaterial = null; scene.background = bg; scene.fog = fog; renderer.shadowMap.autoUpdate = sh; renderer.setClearColor(_cc, ca);
  gHide.forEach((o, i) => o.visible = vis[i]);
}
function renderAll() {
  renderer.info.reset();
  if (outlines || aoOn) renderGBuffer();
  inkPass.enabled = outlines; gtao.enabled = aoOn; gradePass.uniforms.time.value = TIME.value; renderer.getDrawingBufferSize(_sz); gradePass.uniforms.res.value.copy(_sz);
  composer.render();
}

// ======================= input =======================
const keys = {}; let flying = false;
const hud = document.getElementById('hud');
const setHud = () => hud.textContent = (flying ? '[FLY] ' : '[WALK] ') + 'WASD move · Shift run · F fly · Space up / C down · O outlines ' + (outlines ? 'ON' : 'off') + ' · G ambient occlusion ' + (aoOn ? 'ON' : 'off') + ' · P AO panel · drag orbit · wheel zoom';
setHud();
addEventListener('keydown', e => { keys[e.code] = true; if (e.repeat) return; if (e.code === 'KeyF') { flying = !flying; setHud(); } if (e.code === 'KeyO') { outlines = !outlines; setHud(); } if (e.code === 'KeyG') { aoOn = !aoOn; setHud(); } if (e.code === 'Space') e.preventDefault(); });
addEventListener('keyup', e => keys[e.code] = false);
let drag = false;
// ---- AO tuning panel (toggle with P) ----
const AO_PARAMS = [
  // [label, initial, min, max, step, apply]
  ['Radius', 4.5, 0.5, 12, 0.1, v => gtao.updateGtaoMaterial({ radius: v })],
  ['Distance exponent', 1.35, 0.5, 4, 0.05, v => gtao.updateGtaoMaterial({ distanceExponent: v })],
  ['Thickness', 0.9, 0.2, 10, 0.1, v => gtao.updateGtaoMaterial({ thickness: v })],
  ['Distance falloff', 1.0, 0, 1, 0.01, v => gtao.updateGtaoMaterial({ distanceFallOff: v })],
  ['Scale', 1.5, 0.2, 4, 0.05, v => gtao.updateGtaoMaterial({ scale: v })],
  ['Samples', 24, 2, 32, 1, v => gtao.updateGtaoMaterial({ samples: v })],
  ['Strength (gain)', 1.9, 0.5, 5, 0.05, v => gtao.blendMaterial.uniforms.aoGain.value = v],
  ['Darkest (floor)', 0.51, 0, 1, 0.01, v => gtao.blendMaterial.uniforms.aoFloor.value = v],
  ['Blend intensity', 1.0, 0, 1, 0.01, v => gtao.blendIntensity = v],
  ['Denoise radius', 7.5, 0, 16, 0.5, v => gtao.updatePdMaterial({ radius: v })],
  ['Denoise samples', 17, 2, 32, 1, v => gtao.updatePdMaterial({ samples: v })],
];
const aoPanel = document.createElement('div');
aoPanel.style.cssText = 'position:fixed;right:10px;top:8px;width:250px;padding:8px 10px;background:rgba(6,10,24,.82);border:1px solid #2a3d66;border-radius:6px;color:#bcd;font:11px monospace;z-index:10;user-select:none';
aoPanel.innerHTML = '<div style="display:flex;justify-content:space-between;margin-bottom:4px;color:#9cf"><b>Ambient occlusion</b><span style="opacity:.6">P hide</span></div>';
const aoInputs = [];
for (const [label, init, min, max, step, apply] of AO_PARAMS) {
  const row = document.createElement('label');
  row.style.cssText = 'display:block;margin:3px 0';
  row.innerHTML = `<div style="display:flex;justify-content:space-between"><span>${label}</span><span class="v"></span></div><input type="range" min="${min}" max="${max}" step="${step}" value="${init}" style="width:100%;margin:0">`;
  const input = row.querySelector('input'), out = row.querySelector('.v');
  const set = () => { const v = +input.value; out.textContent = v; apply(v); };
  input.addEventListener('input', set); input.addEventListener('change', () => input.blur()); set();   // blur so WASD goes back to the player
  aoInputs.push({ label, init, input, set });
  aoPanel.appendChild(row);
}
const btn = (txt, fn) => { const b = document.createElement('button'); b.textContent = txt; b.style.cssText = 'margin:6px 6px 0 0;font:11px monospace;background:#1a2a4a;color:#cde;border:1px solid #3a5a8a;border-radius:3px;padding:2px 8px;cursor:pointer'; b.onclick = fn; aoPanel.appendChild(b); return b; };
btn('Reset', () => aoInputs.forEach(p => { p.input.value = p.init; p.set(); }));
const copyBtn = btn('Copy values', () => { navigator.clipboard?.writeText(aoInputs.map(p => `${p.label}: ${p.input.value}`).join('\n')); copyBtn.textContent = 'Copied'; setTimeout(() => copyBtn.textContent = 'Copy values', 1200); });
// keep slider drags / scrolls from orbiting or zooming the camera, and arrow keys from moving the player
for (const ev of ['mousedown', 'wheel', 'keydown']) aoPanel.addEventListener(ev, e => e.stopPropagation());
document.body.appendChild(aoPanel);
addEventListener('keydown', e => { if (e.code === 'KeyP' && !e.repeat) aoPanel.style.display = aoPanel.style.display === 'none' ? '' : 'none'; });

addEventListener('mousedown', () => drag = true); addEventListener('mouseup', () => drag = false);
addEventListener('mousemove', e => { if (!drag) return; cam.yaw -= e.movementX * 0.005; cam.pitch = Math.min(1.35, Math.max(-0.35, cam.pitch + e.movementY * 0.004)); cam.free = null; });
addEventListener('wheel', e => { cam.dist = Math.min(40, Math.max(3, cam.dist + e.deltaY * 0.012)); });
addEventListener('resize', () => { renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); });

function tryMove(dx, dz) {
  const p = player.position;
  for (const [mx, mz] of [[dx, dz], [dx, 0], [0, dz]]) { const nx = p.x + mx, nz = p.z + mz, g = groundY(nx, nz); if (g - p.y <= 0.62) { p.x = nx; p.z = nz; return true; } }
  return false;
}
const _t = new THREE.Vector3();
let auto = null, facing = Math.PI;
// the follow camera never sits inside a platform, a step or a bridge deck: it first tips up over the obstacle, then shortens its boom
const solidAt = (x, y, z, m, cyl) => {     // m = clearance kept above the ground; cyl = also test pillars and braziers
  const g = groundY(x, z); if (g < 50 && y < g + m && y > g - 3.4) return true;
  if (cyl) for (const c of circles) if (c.h && y > c.y - 0.3 && y < c.y + c.h + 0.3 && (x - c.x) ** 2 + (z - c.z) ** 2 < (c.r * 0.75) ** 2) return true;
  return false;
};
function boomFree(pitch, drop = 0, m = 0.5, cyl = false) {     // fraction of the camera boom that is clear, from the look-at point in _t (or `drop` below it: the knees) out to the camera
  const cp = Math.cos(pitch), ox = Math.sin(cam.yaw) * cp * cam.dist, oy = Math.sin(pitch) * cam.dist + drop, oz = Math.cos(cam.yaw) * cp * cam.dist, N = 28, y0 = _t.y - drop;
  for (let i = 1; i <= N; i++) if (solidAt(_t.x + ox * i / N, y0 + oy * i / N, _t.z + oz * i / N, m, cyl)) {
    let a = (i - 1) / N, b = i / N;
    for (let k = 0; k < 5; k++) { const h = (a + b) / 2; if (solidAt(_t.x + ox * h, y0 + oy * h, _t.z + oz * h, m, cyl)) b = h; else a = h; }
    return Math.max(0.05, a - 0.4 / cam.dist);
  }
  return 1;
}
let camLift = 0, boom = 1;
const wallLimit = (x, y, z) => Math.min(WORLD_R, shellR(Math.atan2(z, x), y) - 3);   // stay inside the terraced wall
function update(dt, t) {
  TIME.value = t;
  let mx = 0, mz = 0;
  if (auto) {
    const dx = auto.x - player.position.x, dz = auto.z - player.position.z, d = Math.hypot(dx, dz);
    if (d < 0.3 || performance.now() > auto.deadline) { const r = auto.resolve; auto = null; r(); } else { mx = dx / d; mz = dz / d; }
  } else {
    const f = (keys.KeyW ? 1 : 0) - (keys.KeyS ? 1 : 0), s = (keys.KeyD ? 1 : 0) - (keys.KeyA ? 1 : 0), sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw);
    mx = -sy * f + cy * s; mz = -cy * f - sy * s; const l = Math.hypot(mx, mz); if (l > 0) { mx /= l; mz /= l; }
  }
  const run = keys.ShiftLeft || keys.ShiftRight || (auto && auto.run);
  if (mx || mz) {
    if (flying) { const sp = (run ? 40 : 18) * dt, nx = player.position.x + mx * sp, nz = player.position.z + mz * sp; if (Math.hypot(nx, nz) < wallLimit(nx, player.position.y, nz)) { player.position.x = nx; player.position.z = nz; } }
    else tryMove(mx * (run ? 15 : 7) * dt, mz * (run ? 15 : 7) * dt);
    facing = Math.atan2(-mx, -mz); player.rotation.y += Math.atan2(Math.sin(facing - player.rotation.y), Math.cos(facing - player.rotation.y)) * Math.min(1, dt * 14);
    if (!flying) body.position.y = 0.9 + Math.abs(Math.sin(t * (run ? 20 : 14))) * 0.12;
  }
  if (flying) {
    const up = (keys.Space ? 1 : 0) - ((keys.KeyC || keys.ControlLeft) ? 1 : 0), sp = (keys.ShiftLeft || keys.ShiftRight) ? 30 : 14;
    player.position.y = Math.min(88, Math.max(-12, player.position.y + up * sp * dt)); body.rotation.z = Math.sin(t * 4) * 0.06; body.position.y = 0.9 + Math.sin(t * 3) * 0.1;
  } else {
    body.rotation.z = 0; const g = groundY(player.position.x, player.position.z);
    if (g > 50) player.position.set(...SPAWN); else player.position.y += (g - player.position.y) * Math.min(1, dt * (g < player.position.y ? 7 : 22));
  }
  // animation
  hero.position.y = DT + 15 + Math.sin(t * 0.9) * 0.8; heroCore.rotation.y = t * 0.5; heroTip.rotation.y = -t * 0.8;
  orbiters.forEach(o => { const a = o.userData.a + t * o.userData.sp; o.position.set(Math.cos(a) * o.userData.r, o.userData.y + Math.sin(t + o.userData.a) * 0.6, Math.sin(a) * o.userData.r); o.rotation.y = t; });
  heroLight.intensity = 95 + Math.sin(t * 2) * 9; heroHalo.position.y = hero.position.y; heroHalo.scale.setScalar(24 + Math.sin(t * 2) * 2);
  archShard.forEach(s => { s.position.y = s.userData.by + Math.sin(t * 0.8 + s.userData.ph) * 0.5; s.rotation.y += dt * 0.1; });
  flames.forEach(f => { const k = 0.85 + Math.sin(t * 9 + f.ph) * 0.14 + Math.sin(t * 17 + f.ph) * 0.06; f.o.scale.set(1, k, 1); f.i.scale.set(1, 1.05 - (k - 0.85), 1); f.h.scale.setScalar(4.6 * f.s * (0.92 + k * 0.1)); });
  floaters.forEach(g => { g.position.y = g.userData.by + Math.sin(t * g.userData.sp + g.userData.ph) * 1.4; g.rotation.y += dt * 0.05; });
  puffs.forEach(s => { const u = s.userData, k = (t * u.sp + u.ph) % 1; s.position.y = WATER_Y + 1 + k * u.rise; s.scale.setScalar(u.size * (0.5 + k * 0.9)); s.material.opacity = Math.sin(k * Math.PI) * 0.34; });
  mist.forEach(m => { m.position.x += Math.sin(t * 0.1 + m.userData.ph) * dt * m.userData.sp; m.material.opacity = 0.09 + Math.sin(t * 0.4 + m.userData.ph) * 0.035; });
  const a = motes.geometry.attributes.position; for (let i = 0; i < moteN; i++) { a.array[i * 3 + 1] += dt * (0.25 + (i % 5) * 0.08); if (a.array[i * 3 + 1] > 62) a.array[i * 3 + 1] = -10; } a.needsUpdate = true;
  banners.forEach(b => { const p = b.geometry.attributes.position, base = b.userData.base, h = b.userData.h; for (let i = 0; i < p.count; i++) { const y = base[i * 3 + 1]; p.setZ(i, base[i * 3 + 2] + Math.sin(t * 1.6 + b.userData.sway + y * 0.5) * 0.28 * Math.max(0, 0.5 - y / h) * 2); } p.needsUpdate = true; });
  bigShaft.material.uniforms.k.value = 0.09 + Math.sin(t * 0.5) * 0.012;
  // camera
  if (cam.free) { camera.position.copy(cam.free.pos); camera.lookAt(cam.free.look); }
  else {
    _t.set(player.position.x, player.position.y + 1.6, player.position.z);
    // liftHead: the least tilt that clears the ground between head and camera (a hard floor, continuous as the player moves);
    // liftKnee: the tilt that also shows the legs (eased toward, so stairs do not make the camera bob)
    let liftHead = 0, liftKnee = 0, best = 0, clear = false;
    for (let k = 0; k <= 24; k++) {
      const dp = k * 0.035; if (cam.pitch + dp > 1.45) break;
      if (!clear) {
        const fh = boomFree(cam.pitch + dp);
        if (fh > best + 0.02) { best = fh; liftHead = dp; }
        if (fh >= 1) { clear = true; if (k > 0) { let a = dp - 0.035, b = dp; for (let j = 0; j < 5; j++) { const h = (a + b) / 2; if (boomFree(cam.pitch + h) >= 1) b = h; else a = h; } liftHead = b; } }
      }
      if (clear) { liftKnee = Math.max(dp, liftHead); if (boomFree(cam.pitch + liftKnee, 1.0, 0.3) >= 1 || liftKnee > liftHead + 0.5) break; }
    }
    if (!clear) liftKnee = liftHead;
    camLift = dt === 0 ? liftKnee : camLift + (liftKnee - camLift) * Math.min(1, dt * (liftKnee > camLift ? 7 : 2));
    if (camLift < liftHead) camLift = liftHead;
    const pitch = cam.pitch + camLift, fr = boomFree(pitch, 0, 0.5, true);
    boom = (dt === 0 || fr < boom) ? fr : boom + (fr - boom) * Math.min(1, dt * 4);
    const cp = Math.cos(pitch), bd = cam.dist * boom;
    camera.position.set(_t.x + Math.sin(cam.yaw) * cp * bd, _t.y + Math.sin(pitch) * bd, _t.z + Math.cos(cam.yaw) * cp * bd);
    camera.position.y = Math.min(camera.position.y, 92);
    const rr = Math.hypot(camera.position.x, camera.position.z), lim = wallLimit(camera.position.x, camera.position.y, camera.position.z); if (rr > lim) { camera.position.x *= lim / rr; camera.position.z *= lim / rr; }
    camera.lookAt(_t);
  }
}
let last = performance.now(), clock = 0;
// dynamic resolution: the frame is fill-rate bound, so when it runs slow, render fewer pixels (and claw them back when there is headroom)
const PR_MAX = Math.min(devicePixelRatio, 1.5), PR_MIN = Math.min(PR_MAX, 0.75);
// cost is measured, not guessed from the frame interval (which lies whenever the browser caps rAF: background tab, battery saver):
// every 20th frame is rendered to completion (a 1-pixel read forces the GPU to finish) and timed; decide on the median of 7 such samples
let prNow = PR_MAX, fN = 0, warm = 90;
const glc = renderer.getContext(), px1 = new Uint8Array(4), costs = [];
function renderTimed() {
  if (warm > 0 || ++fN % 20) { warm--; renderAll(); return; }      // skip load hitches (shader compiles, first shadow bake)
  glc.readPixels(0, 0, 1, 1, glc.RGBA, glc.UNSIGNED_BYTE, px1);    // drain the queue first, so only this frame is timed
  const t0 = performance.now(); renderAll(); glc.readPixels(0, 0, 1, 1, glc.RGBA, glc.UNSIGNED_BYTE, px1);
  costs.push(performance.now() - t0); if (costs.length < 7) return;
  const ms = costs.sort((a, b) => a - b)[3]; costs.length = 0;
  let next = prNow;
  // timed inside rAF the sample also carries the compositor's share of the GPU (~4-5 ms), and shadows/geometry do not scale with pixels:
  // so only a clearly slow frame (> 20 ms) gives pixels up, in small steps, and anything comfortably fast wins them back
  if (ms > 20) next = Math.max(PR_MIN, prNow * (ms > 32 ? 0.8 : 0.9));
  else if (ms < 12 && prNow < PR_MAX) next = Math.min(PR_MAX, prNow * 1.08);
  if (Math.abs(next - prNow) < 0.02) return;
  prNow = next; renderer.setPixelRatio(prNow); composer.setPixelRatio(prNow); renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight);
}
const frame = () => { const n = performance.now(), dt = Math.min(0.05, (n - last) / 1000); last = n; clock += dt; update(dt, clock); renderTimed(); };
renderer.setAnimationLoop(frame);

// ======================= automation API =======================
const wait = ms => new Promise(r => setTimeout(r, ms));
window.dungeon = {
  walkTo: (x, z, run = true) => new Promise(res => { auto = { x, z, resolve: res, run, deadline: performance.now() + 25000 }; }),
  setCam: o => { Object.assign(cam, o); cam.free = null; },
  freeCam: (pos, look) => { cam.free = { pos: new THREE.Vector3(...pos), look: new THREE.Vector3(...look) }; },
  place: (x, z, y) => { const g = groundY(x, z); player.position.set(x, y ?? (g > 50 ? 0 : g), z); },
  fly: v => { flying = v; setHud(); }, outlines: v => { outlines = v; setHud(); }, ao: v => { aoOn = v; setHud(); },
  aoView: v => { gtao.output = v === true ? GTAOPass.OUTPUT.Denoise : (v || GTAOPass.OUTPUT.Default); }, gtao, gradePass, THREE, composer, nTarget, render: () => renderAll(),
  loop: v => { last = performance.now(); renderer.setAnimationLoop(v ? frame : null); }, tick: dt => { clock += dt; update(dt, clock); },
  info: () => ({ calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, geometries: renderer.info.memory.geometries, textures: renderer.info.memory.textures, pixelRatio: +prNow.toFixed(2) }),
  async capture(name, w = 1536, h = 1024) {
    renderer.setPixelRatio(1); renderer.setSize(w, h); composer.setPixelRatio(1); composer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
    await wait(150); update(0, clock); renderAll(); renderAll();
    const url = renderer.domElement.toDataURL('image/png'); await fetch('/save/' + name, { method: 'POST', body: url });
    renderer.setPixelRatio(prNow); renderer.setSize(innerWidth, innerHeight); composer.setPixelRatio(prNow); composer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
    return name;
  },
  wait, player, cam, scene, renderer, groundY, relief: RELIEF, nscale: v => NSCALE.set(v, v), moon, boomState: () => ({ camLift, boom, pos: camera.position.toArray().map(v => +v.toFixed(2)) }),
};
