import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';
import { EffectComposer } from '/vendor/postprocessing/EffectComposer.js';
import { RenderPass } from '/vendor/postprocessing/RenderPass.js';
import { UnrealBloomPass } from '/vendor/postprocessing/UnrealBloomPass.js';
import { OutputPass } from '/vendor/postprocessing/OutputPass.js';

// CEFR is ordered data -> one-hue ordinal ramp (dim = easy, bright = hard).
// Validated with the dataviz validator in --ordinal mode against the backdrop
// below: monotone lightness, adjacent dL >= 0.06, dark end 2.86:1, 37 deg spread.
export const CEFR_RAMP = {
  A1: '#1c5f86', A2: '#2280a8', B1: '#2aa3c4',
  B2: '#3ec6dc', C1: '#71e0ea', C2: '#b4f4f9',
};
export const CEFR_FALLBACK = '#2f4a63';

// backdrop: near-black at the edges, lifted toward the middle so the cloud
// sits in something rather than on a flat field
export const BG_OUTER = '#070a12';
export const BG_CORE = '#111d33';

const OPPOSITE_COLOR = 0x9aa1b4;   // muted grey -- these are context, not the subject
const OPPOSITE_CSS = '#c3c8d6';

const STARFIELD = true;            // far dim points, purely for depth
const LABEL_DPR = 3;               // label canvases oversampled so 3x exports stay sharp

// ---------------------------------------------------------------- textures

// Soft additive halo -- turns a marker into something bloom can catch.
function makeHaloTexture() {
  const s = 128;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  g.addColorStop(0.0, 'rgba(255,255,255,1)');
  g.addColorStop(0.18, 'rgba(255,255,255,0.55)');
  g.addColorStop(0.5, 'rgba(255,255,255,0.13)');
  g.addColorStop(1.0, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, s, s);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// No pill, no glow -- a dark stroke outline is what keeps text readable
// against a nebula instead of flat black, and it's out of the bloom scene so
// it never smears.
function makeLabelSprite(text, color, { small = false } = {}) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const fontSize = (small ? 34 : 46) * LABEL_DPR;
  const font = `${small ? 500 : 600} ${fontSize}px -apple-system, sans-serif`;
  ctx.font = font;
  const outline = (small ? 3 : 4) * LABEL_DPR;
  const pad = outline + 2 * LABEL_DPR;
  canvas.width = Math.ceil(ctx.measureText(text).width) + pad * 2;
  canvas.height = fontSize + pad * 1.4;
  // re-assigning width/height resets the 2d state, so restate the font
  ctx.font = font;
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';
  ctx.miterLimit = 2;
  ctx.strokeStyle = 'rgba(4,6,12,0.9)';
  ctx.lineWidth = outline;
  ctx.strokeText(text, pad, canvas.height / 2 + 1);
  ctx.fillStyle = color;
  ctx.fillText(text, pad, canvas.height / 2 + 1);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  sprite.material.userData.ownTexture = true;
  const h = small ? 0.085 : 0.12;
  sprite.scale.set(h * (canvas.width / canvas.height), h, 1);
  sprite.renderOrder = 10;
  return sprite;
}

// ---------------------------------------------------------------- shaders

const POINT_VERT = `
attribute vec3 aColor;
attribute float aScale;
attribute float aSeed;
uniform float uSize;
uniform float uPixelRatio;
uniform float uTime;
uniform float uTwinkle;
uniform float uFadeNear;
uniform float uFadeFar;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vColor = aColor;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float dist = -mv.z;
  gl_PointSize = uSize * uPixelRatio * aScale / max(dist, 0.001);
  // additive blending ignores THREE.Fog, so fade with depth explicitly
  float fade = 1.0 - smoothstep(uFadeNear, uFadeFar, dist);
  float tw = 1.0 - uTwinkle + uTwinkle * (0.5 + 0.5 * sin(uTime * 1.6 + aSeed * 6.2831853));
  vAlpha = fade * tw;
  gl_Position = projectionMatrix * mv;
}`;

const POINT_FRAG = `
uniform float uAlpha;
uniform float uSharp;
varying vec3 vColor;
varying float vAlpha;
void main() {
  float r = length(gl_PointCoord - vec2(0.5));
  if (r > 0.5) discard;
  float falloff = pow(1.0 - r * 2.0, uSharp);
  gl_FragColor = vec4(vColor, falloff * vAlpha * uAlpha);
}`;

function makePointsMaterial({ size, alpha, sharp, twinkle, fadeNear, fadeFar, pixelRatio }) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSize: { value: size },
      uAlpha: { value: alpha },
      uSharp: { value: sharp },
      uTwinkle: { value: twinkle },
      uTime: { value: 0 },
      uPixelRatio: { value: pixelRatio },
      uFadeNear: { value: fadeNear },
      uFadeFar: { value: fadeFar },
    },
    vertexShader: POINT_VERT,
    fragmentShader: POINT_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

// Free every GPU resource under a subtree. three.js does not do this on
// remove()/clear(), and update() rebuilds these groups on every interaction.
function disposeTree(root) {
  root.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    for (const m of mats) {
      // shared textures (the halo) are disposed once at teardown, not here
      if (m.map && m.userData.ownTexture) m.map.dispose();
      m.dispose();
    }
  });
}

export function createScene3D(container, cloudPoints) {
  const scene = new THREE.Scene();

  // fit the cloud to a target radius so it fills the view instead of huddling
  let maxAbs = 1e-6;
  for (const p of cloudPoints) {
    for (const v of p.xyz) maxAbs = Math.max(maxAbs, Math.abs(v));
  }
  const SCALE = 1.45 / maxAbs;
  const toWorld = (xyz) => new THREE.Vector3(xyz[0] * SCALE, xyz[1] * SCALE, xyz[2] * SCALE);

  const camera = new THREE.PerspectiveCamera(
    46, container.clientWidth / container.clientHeight, 0.01, 100
  );
  const HOME = new THREE.Vector3(2.7, 1.9, 2.7);
  camera.position.copy(HOME);

  // preserveDrawingBuffer so capturePNG()'s toDataURL is reliable rather than
  // dependent on reading the buffer before the browser composites it away
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  const basePixelRatio = Math.min(window.devicePixelRatio, 2);
  renderer.setPixelRatio(basePixelRatio);
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Deliberately NO tone mapping: the HUD swatches and the 2D plane panels are
  // plain CSS/canvas, so a filmic curve here would desaturate the 3D marks away
  // from the validated palette they share. Highlight rolloff is handled instead
  // by keeping per-point alpha low so additive stacking lands near 1.0.
  renderer.toneMapping = THREE.NoToneMapping;
  container.appendChild(renderer.domElement);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(
    new THREE.Vector2(container.clientWidth, container.clientHeight),
    0.85,   // strength
    0.55,   // radius
    0.18    // threshold -- below this the whole cloud smears into fog
  );
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.4;
  controls.maxDistance = 8;
  controls.minDistance = 0.5;
  controls.addEventListener('start', () => { controls.autoRotate = false; });
  renderer.domElement.addEventListener('dblclick', () => {
    camera.position.copy(HOME);
    controls.target.set(0, 0, 0);
  });

  // ------------------------------------------------------------- backdrop
  // A screen-space quad pinned to the far plane, so the gradient is inside the
  // framebuffer that capturePNG() reads (a CSS background would not be).
  const bgMat = new THREE.ShaderMaterial({
    uniforms: {
      uOuter: { value: new THREE.Color(BG_OUTER) },
      uCore: { value: new THREE.Color(BG_CORE) },
      uAspect: { value: 1 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }`,
    fragmentShader: `
      uniform vec3 uOuter; uniform vec3 uCore; uniform float uAspect;
      varying vec2 vUv;
      void main() {
        vec2 p = (vUv - 0.5) * vec2(uAspect, 1.0);
        float t = 1.0 - smoothstep(0.0, 1.0, length(p) / 0.78);
        gl_FragColor = vec4(mix(uOuter, uCore, t * t), 1.0);
      }`,
    depthTest: false,
    depthWrite: false,
  });
  const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), bgMat);
  backdrop.frustumCulled = false;
  backdrop.renderOrder = -1;
  scene.add(backdrop);

  // ----------------------------------------------------- spatial reference
  // Hand-built axes rather than AxesHelper: its default red/green/blue lines
  // read as a debug overlay. These fade out toward their tips.
  const R = 1.6;
  const axisGeom = new THREE.BufferGeometry();
  const axisPos = [];
  const axisCol = [];
  const axisTint = new THREE.Color('#5b7fa8');
  for (const dir of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
    for (const sign of [1, -1]) {
      axisPos.push(0, 0, 0, dir[0] * R * sign, dir[1] * R * sign, dir[2] * R * sign);
      axisCol.push(axisTint.r, axisTint.g, axisTint.b, 0.30);
      axisCol.push(axisTint.r, axisTint.g, axisTint.b, 0.0);
    }
  }
  axisGeom.setAttribute('position', new THREE.Float32BufferAttribute(axisPos, 3));
  axisGeom.setAttribute('color', new THREE.Float32BufferAttribute(axisCol, 4));
  const axes = new THREE.LineSegments(
    axisGeom,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false })
  );
  scene.add(axes);

  // the equator ring sits just above the bloom threshold, so it picks up a
  // faint halo and reads as the horizon of the composition
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(1.596, 1.608, 160),
    new THREE.MeshBasicMaterial({
      color: '#2f7fa6', side: THREE.DoubleSide, transparent: true, opacity: 0.75, depthWrite: false,
    })
  );
  ring.rotation.x = Math.PI / 2;
  scene.add(ring);

  // ---------------------------------------------------------- corpus cloud
  const n = cloudPoints.length;
  const geom = new THREE.BufferGeometry();
  const positions = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  const scales = new Float32Array(n);
  const seeds = new Float32Array(n);
  const tmp = new THREE.Color();
  cloudPoints.forEach((p, i) => {
    positions[i * 3 + 0] = p.xyz[0] * SCALE;
    positions[i * 3 + 1] = p.xyz[1] * SCALE;
    positions[i * 3 + 2] = p.xyz[2] * SCALE;
    tmp.set(CEFR_RAMP[p.cefr] ?? CEFR_FALLBACK);
    colors[i * 3 + 0] = tmp.r;
    colors[i * 3 + 1] = tmp.g;
    colors[i * 3 + 2] = tmp.b;
    // deterministic per-point jitter -- same cloud looks the same every reload
    const h = Math.sin(i * 12.9898) * 43758.5453;
    const rnd = h - Math.floor(h);
    scales[i] = 0.65 + rnd * 0.85;
    seeds[i] = rnd;
  });
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
  geom.setAttribute('aScale', new THREE.BufferAttribute(scales, 1));
  geom.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));

  // Two passes over one geometry: a wide dim halo under a crisp core. Stacking
  // halos is what gives the cloud density; a single pass looks like confetti.
  const cloudHaloMat = makePointsMaterial({
    size: 9.5, alpha: 0.10, sharp: 1.5, twinkle: 0.0,
    fadeNear: 2.6, fadeFar: 6.4, pixelRatio: basePixelRatio,
  });
  const cloudCoreMat = makePointsMaterial({
    size: 2.6, alpha: 0.55, sharp: 3.0, twinkle: 0.14,
    fadeNear: 2.8, fadeFar: 6.8, pixelRatio: basePixelRatio,
  });
  const cloudGroup = new THREE.Group();
  cloudGroup.add(new THREE.Points(geom, cloudHaloMat), new THREE.Points(geom, cloudCoreMat));
  cloudGroup.visible = false;
  scene.add(cloudGroup);

  // ------------------------------------------------------------ starfield
  let starMat = null;
  if (STARFIELD) {
    const sn = 700;
    const starGeom = new THREE.BufferGeometry();
    const sp = new Float32Array(sn * 3);
    const sc = new Float32Array(sn * 3);
    const ss = new Float32Array(sn);
    const sd = new Float32Array(sn);
    const starTint = new THREE.Color('#93b6d8');
    for (let i = 0; i < sn; i++) {
      const h1 = Math.sin(i * 78.233) * 43758.5453;
      const h2 = Math.sin(i * 39.425) * 24634.6345;
      const h3 = Math.sin(i * 11.137) * 12783.1234;
      const u = h1 - Math.floor(h1), v = h2 - Math.floor(h2), w = h3 - Math.floor(h3);
      const theta = u * Math.PI * 2;
      const phi = Math.acos(2 * v - 1);
      const rad = 9 + w * 15;
      sp[i * 3 + 0] = rad * Math.sin(phi) * Math.cos(theta);
      sp[i * 3 + 1] = rad * Math.sin(phi) * Math.sin(theta);
      sp[i * 3 + 2] = rad * Math.cos(phi);
      sc[i * 3 + 0] = starTint.r; sc[i * 3 + 1] = starTint.g; sc[i * 3 + 2] = starTint.b;
      ss[i] = 0.5 + u * 1.2;
      sd[i] = v;
    }
    starGeom.setAttribute('position', new THREE.BufferAttribute(sp, 3));
    starGeom.setAttribute('aColor', new THREE.BufferAttribute(sc, 3));
    starGeom.setAttribute('aScale', new THREE.BufferAttribute(ss, 1));
    starGeom.setAttribute('aSeed', new THREE.BufferAttribute(sd, 1));
    starMat = makePointsMaterial({
      size: 9.0, alpha: 0.55, sharp: 2.4, twinkle: 0.35,
      fadeNear: 60, fadeFar: 120, pixelRatio: basePixelRatio,
    });
    scene.add(new THREE.Points(starGeom, starMat));
  }

  // every material carrying uPixelRatio, so capturePNG can rescale them together
  const pointMats = [cloudHaloMat, cloudCoreMat, ...(starMat ? [starMat] : [])];

  const haloTex = makeHaloTexture();
  const userGroup = new THREE.Group();
  const projGroup = new THREE.Group();
  scene.add(userGroup, projGroup);

  // Labels live in their own scene, composited after the bloom chain. Text that
  // goes through bloom smears into a halo no matter how dim the canvas is -- the
  // only way to keep it crisp is to keep it out of the post-processing entirely.
  const labelScene = new THREE.Scene();
  const labelGroup = new THREE.Group();
  labelScene.add(labelGroup);

  let showProjections = false;
  let lastArgs = [[], null, []];

  // ------------------------------------------------------ projection walls
  const wallMat = new THREE.MeshBasicMaterial({
    color: 0x0a1020, side: THREE.DoubleSide, transparent: true, opacity: 0.62, depthWrite: false,
  });
  const walls = new THREE.Group();
  const wallXY = new THREE.Mesh(new THREE.PlaneGeometry(2 * R, 2 * R), wallMat);
  wallXY.position.z = -R;
  const wallXZ = new THREE.Mesh(new THREE.PlaneGeometry(2 * R, 2 * R), wallMat);
  wallXZ.rotation.x = Math.PI / 2;
  wallXZ.position.y = -R;
  const wallYZ = new THREE.Mesh(new THREE.PlaneGeometry(2 * R, 2 * R), wallMat);
  wallYZ.rotation.y = Math.PI / 2;
  wallYZ.position.x = -R;
  walls.add(wallXY, wallXZ, wallYZ);
  // iterate a snapshot: walls.add() below mutates walls.children
  for (const w of [wallXY, wallXZ, wallYZ]) {
    const grid = new THREE.GridHelper(2 * R, 12, 0x2f6a8c, 0x1d3550);
    grid.material.transparent = true;
    grid.material.opacity = 0.45;
    grid.material.depthWrite = false;
    grid.rotation.copy(w.rotation);
    if (w === wallXY) grid.rotation.x = Math.PI / 2;
    if (w === wallYZ) grid.rotation.z = Math.PI / 2;
    grid.position.copy(w.position);
    walls.add(grid);
  }
  walls.visible = false;
  scene.add(walls);

  // ------------------------------------------------------------ user words
  const UP = new THREE.Vector3(0, 1, 0);

  // A word IS a vector in latent space, so it is drawn from the origin. Basic
  // (unlit) material rather than standard: bloom on a lit surface goes muddy.
  function makeVectorArrow(dir, len, color, opacity, bold) {
    const group = new THREE.Group();
    const headLen = Math.min(bold ? 0.1 : 0.08, len * 0.3);
    const shaftLen = Math.max(len - headLen, 1e-4);
    const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity });
    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(bold ? 0.006 : 0.0038, bold ? 0.006 : 0.0038, shaftLen, 10), mat
    );
    shaft.position.y = shaftLen / 2;
    const head = new THREE.Mesh(new THREE.ConeGeometry(bold ? 0.024 : 0.017, headLen, 16), mat);
    head.position.y = shaftLen + headLen / 2;
    group.add(shaft, head);
    group.quaternion.setFromUnitVectors(UP, dir);
    return group;
  }

  function makeHalo(color, size, opacity) {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: haloTex, color, transparent: true, opacity,
      blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false,
    }));
    sprite.scale.set(size, size, 1);
    return sprite;
  }

  function addLabel(text, color, pos, lift, opts) {
    const label = makeLabelSprite(text, color, opts);
    label.position.set(pos.x, pos.y + lift, pos.z);
    labelGroup.add(label);
    // a thin leader so the label can sit clear of the marker without ambiguity
    const leader = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        pos.clone(), new THREE.Vector3(pos.x, pos.y + lift * 0.62, pos.z),
      ]),
      // depthTest off: the overlay pass has no depth buffer of its own to test against
      new THREE.LineBasicMaterial({
        color, transparent: true, opacity: 0.35, depthWrite: false, depthTest: false,
      })
    );
    labelGroup.add(leader);
  }

  // opposites: [{word, xyz}] -- the most *dissimilar* words to the selected
  // one, drawn only when the user turns the toggle on.
  function update(userWords, selectedId, opposites) {
    lastArgs = [userWords, selectedId, opposites];
    disposeTree(userGroup);
    disposeTree(projGroup);
    disposeTree(labelGroup);
    userGroup.clear();
    projGroup.clear();
    labelGroup.clear();

    for (const w of userWords) {
      const isSel = w.id === selectedId;
      const pos = toWorld(w.xyz);
      const len = pos.length();

      if (len > 1e-6) {
        userGroup.add(makeVectorArrow(
          pos.clone().normalize(), len, w.color, isSel ? 0.95 : 0.6, isSel
        ));
      }

      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(isSel ? 0.042 : 0.028, 20, 20),
        new THREE.MeshBasicMaterial({ color: w.color })
      );
      mesh.position.copy(pos);
      userGroup.add(mesh);

      // the halo is what makes a marker bloom into a star
      const halo = makeHalo(w.color, isSel ? 0.44 : 0.28, isSel ? 0.95 : 0.7);
      halo.position.copy(pos);
      userGroup.add(halo);

      addLabel(w.text, w.color, pos, 0.14);
    }

    if (showProjections) {
      for (const w of userWords) {
        const pos = toWorld(w.xyz);
        // one perpendicular drop to each coordinate plane -- these are the
        // exact 90-degree orthographic projections the side panels show
        const targets = [
          new THREE.Vector3(pos.x, pos.y, -R),   // onto x-y wall
          new THREE.Vector3(pos.x, -R, pos.z),   // onto x-z floor
          new THREE.Vector3(-R, pos.y, pos.z),   // onto y-z wall
        ];
        for (const t of targets) {
          const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([pos, t]),
            new THREE.LineDashedMaterial({
              color: w.color, transparent: true, opacity: 0.5,
              dashSize: 0.05, gapSize: 0.04, depthWrite: false,
            })
          );
          line.computeLineDistances();
          projGroup.add(line);

          const ghost = new THREE.Mesh(
            new THREE.SphereGeometry(0.018, 10, 10),
            new THREE.MeshBasicMaterial({ color: w.color, transparent: true, opacity: 0.85 })
          );
          ghost.position.copy(t);
          projGroup.add(ghost);

          const ghostHalo = makeHalo(w.color, 0.16, 0.45);
          ghostHalo.position.copy(t);
          projGroup.add(ghostHalo);
        }
      }
    }

    // Least-similar words stay deliberately recessive: no halo, no bloom.
    // They are context for the selected word, not a competing subject.
    for (const o of opposites || []) {
      const pos = toWorld(o.xyz);
      const len = pos.length();
      if (len > 1e-6) {
        userGroup.add(makeVectorArrow(pos.clone().normalize(), len, OPPOSITE_COLOR, 0.34, false));
      }
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.018, 12, 12),
        new THREE.MeshBasicMaterial({ color: OPPOSITE_COLOR, transparent: true, opacity: 0.8 })
      );
      dot.position.copy(pos);
      userGroup.add(dot);
      addLabel(o.word, OPPOSITE_CSS, pos, 0.075, { small: true });
    }
  }

  function setCloudVisible(visible) {
    cloudGroup.visible = visible;
  }

  function setProjections(visible) {
    showProjections = visible;
    walls.visible = visible;
    update(...lastArgs);
  }

  // Snap the camera to an exact axis-aligned view so a plane reads flat --
  // '3D' just re-enables orbiting from the default three-quarter angle.
  const VIEWS = {
    'x·y': new THREE.Vector3(0, 0, 1),
    'x·z': new THREE.Vector3(0, 1, 0.0001),
    'y·z': new THREE.Vector3(1, 0, 0),
    '3D': HOME.clone().normalize(),
  };

  function setView(name) {
    const dir = VIEWS[name] || VIEWS['3D'];
    const dist = camera.position.distanceTo(controls.target) || HOME.length();
    controls.autoRotate = false;
    controls.target.set(0, 0, 0);
    camera.position.copy(dir.clone().multiplyScalar(dist));
    camera.up.set(0, 1, 0);
    camera.lookAt(0, 0, 0);
    controls.update();
  }

  // ------------------------------------------------------------- rendering
  const clock = new THREE.Clock();
  let rafId = 0;
  let disposed = false;

  function syncSize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    bgMat.uniforms.uAspect.value = w / h;
    renderer.setSize(w, h);
    composer.setSize(w, h);
  }
  syncSize();

  function renderFrame() {
    composer.render();
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(labelScene, camera);
    renderer.autoClear = true;
  }

  function render() {
    if (disposed) return;
    rafId = requestAnimationFrame(render);
    const t = clock.getElapsedTime();
    for (const m of pointMats) m.uniforms.uTime.value = t;
    controls.update();
    renderFrame();
  }
  render();

  const resizeObserver = new ResizeObserver(syncSize);
  resizeObserver.observe(container);

  // --------------------------------------------------------------- capture
  // Render one frame at a higher *pixel ratio* rather than a bigger canvas, so
  // framing, bloom kernel and gl_PointSize all scale together -- the export is
  // the on-screen composition at Nx, not a wider crop full of tiny dots.
  function capturePNG({ scale = 3 } = {}) {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) throw new Error('stage has no size');
    // Safari fails silently on oversized backing stores
    const s = Math.max(1, Math.min(scale, 4096 / Math.max(w, h)));

    // EffectComposer caches the pixel ratio it was built with, so its render
    // targets have to be told separately -- setSize alone would upscale a
    // base-resolution frame instead of rendering a real Nx one.
    renderer.setPixelRatio(s);
    composer.setPixelRatio(s);
    for (const m of pointMats) m.uniforms.uPixelRatio.value = s;
    renderFrame();
    let url;
    try {
      url = renderer.domElement.toDataURL('image/png');
    } finally {
      renderer.setPixelRatio(basePixelRatio);
      composer.setPixelRatio(basePixelRatio);
      for (const m of pointMats) m.uniforms.uPixelRatio.value = basePixelRatio;
      renderFrame();
    }
    if (!url || url.length < 1024) throw new Error('canvas capture came back empty');
    return { dataUrl: url, width: Math.round(w * s), height: Math.round(h * s), scale: s };
  }

  // three.js frees nothing on its own, and buildViews() drops a whole scene on
  // every model switch -- without this the GPU leaks and rAF loops stack up.
  function dispose() {
    disposed = true;
    cancelAnimationFrame(rafId);
    resizeObserver.disconnect();
    controls.dispose();
    disposeTree(scene);
    disposeTree(labelScene);
    haloTex.dispose();
    // EffectComposer.dispose() only frees its own two targets, not its passes --
    // UnrealBloomPass alone holds eleven more render targets
    for (const pass of composer.passes) pass.dispose?.();
    composer.dispose();
    renderer.dispose();
    renderer.domElement.remove();
  }

  return {
    update, setCloudVisible, setProjections, setView, capturePNG, dispose,
    views: Object.keys(VIEWS),
  };
}
