import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';

// CEFR is ordered data -> sequential single-hue ramp (dim = easy, bright = hard)
const OPPOSITE_COLOR = 0x9aa1b4;   // muted grey -- these are context, not the subject
const OPPOSITE_CSS = '#c3c8d6';

export const CEFR_RAMP = {
  A1: '#2c4a7d', A2: '#3a62a3', B1: '#4a7bc4',
  B2: '#6295dd', C1: '#86b3ef', C2: '#b3d3fa',
};
function makeDotTexture() {
  // crisp filled circle with a short soft edge -- no additive glow mush
  const s = 64;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.72, 'rgba(255,255,255,1)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, s, s);
  return new THREE.CanvasTexture(c);
}

function makeLabelSprite(text, color, { small = false } = {}) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const fontSize = small ? 34 : 46;
  const font = `${small ? 500 : 600} ${fontSize}px -apple-system, sans-serif`;
  ctx.font = font;
  const padX = small ? 12 : 16;
  canvas.width = Math.ceil(ctx.measureText(text).width) + padX * 2;
  canvas.height = fontSize + (small ? 14 : 20);
  ctx.font = font;
  ctx.fillStyle = small ? 'rgba(11,14,22,0.72)' : 'rgba(11,14,22,0.85)';
  ctx.beginPath();
  ctx.roundRect(0, 0, canvas.width, canvas.height, 8);
  ctx.fill();
  if (!small) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, padX, canvas.height / 2 + 1);
  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  const h = small ? 0.085 : 0.12;
  sprite.scale.set(h * (canvas.width / canvas.height), h, 1);
  sprite.renderOrder = 10;
  return sprite;
}

export function createScene3D(container, cloudPoints) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0e16);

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

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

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

  scene.add(new THREE.AmbientLight(0xffffff, 1.4));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(3, 4, 2);
  scene.add(key);

  // minimal spatial reference: faint axes + equator ring
  const axes = new THREE.AxesHelper(1.6);
  axes.material.transparent = true;
  axes.material.opacity = 0.22;
  scene.add(axes);
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(1.598, 1.606, 128),
    new THREE.MeshBasicMaterial({ color: 0x2a3247, side: THREE.DoubleSide, transparent: true, opacity: 0.5 })
  );
  ring.rotation.x = Math.PI / 2;
  scene.add(ring);

  const dotTex = makeDotTexture();

  // corpus cloud: crisp small dots, sequential CEFR ramp
  const geom = new THREE.BufferGeometry();
  const positions = new Float32Array(cloudPoints.length * 3);
  const colors = new Float32Array(cloudPoints.length * 3);
  const tmp = new THREE.Color();
  cloudPoints.forEach((p, i) => {
    positions[i * 3 + 0] = p.xyz[0] * SCALE;
    positions[i * 3 + 1] = p.xyz[1] * SCALE;
    positions[i * 3 + 2] = p.xyz[2] * SCALE;
    tmp.set(CEFR_RAMP[p.cefr] ?? '#4a5568');
    colors[i * 3 + 0] = tmp.r;
    colors[i * 3 + 1] = tmp.g;
    colors[i * 3 + 2] = tmp.b;
  });
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const cloudMesh = new THREE.Points(geom, new THREE.PointsMaterial({
    size: 0.016, vertexColors: true, map: dotTex, alphaMap: dotTex,
    transparent: true, opacity: 0.8, alphaTest: 0.15,
    sizeAttenuation: true, depthWrite: false,
  }));
  scene.add(cloudMesh);

  const userGroup = new THREE.Group();
  const projGroup = new THREE.Group();
  scene.add(userGroup, projGroup);

  const R = 1.6;              // wall distance -- matches the axes/equator ring
  let showProjections = false;
  let lastArgs = [[], null, []];

  // faint walls so the 90-degree drop lines land on something visible
  const wallMat = new THREE.MeshBasicMaterial({
    color: 0x141926, side: THREE.DoubleSide, transparent: true, opacity: 0.55, depthWrite: false,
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
    const grid = new THREE.GridHelper(2 * R, 12, 0x232a3b, 0x1b2130);
    grid.material.transparent = true;
    grid.material.opacity = 0.5;
    grid.rotation.copy(w.rotation);
    if (w === wallXY) grid.rotation.x = Math.PI / 2;
    if (w === wallYZ) grid.rotation.z = Math.PI / 2;
    grid.position.copy(w.position);
    walls.add(grid);
  }
  walls.visible = false;
  scene.add(walls);

  function render() {
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(render);
  }
  render();

  const resizeObserver = new ResizeObserver(() => {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
  resizeObserver.observe(container);

  // opposites: [{word, xyz}] -- the most *dissimilar* words to the selected
  // one, drawn only when the user turns the toggle on.
  function update(userWords, selectedId, opposites) {
    lastArgs = [userWords, selectedId, opposites];
    userGroup.clear();
    projGroup.clear();

    for (const w of userWords) {
      const isSel = w.id === selectedId;
      const pos = toWorld(w.xyz);
      const len = pos.length();

      // the word IS a vector in latent space -- draw it from the origin
      if (len > 1e-6) {
        const dir = pos.clone().normalize();
        const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0), len, w.color, 0.07, 0.035);
        arrow.line.material.transparent = true;
        arrow.line.material.opacity = isSel ? 0.95 : 0.6;
        arrow.cone.material.transparent = true;
        arrow.cone.material.opacity = isSel ? 0.95 : 0.6;
        userGroup.add(arrow);
      }

      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(isSel ? 0.05 : 0.034, 20, 20),
        new THREE.MeshStandardMaterial({
          color: w.color, emissive: w.color, emissiveIntensity: 0.55, roughness: 0.4,
        })
      );
      mesh.position.copy(pos);
      userGroup.add(mesh);

      const label = makeLabelSprite(w.text, w.color);
      label.position.set(pos.x, pos.y + 0.12, pos.z);
      userGroup.add(label);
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
              color: w.color, transparent: true, opacity: 0.45, dashSize: 0.05, gapSize: 0.04,
            })
          );
          line.computeLineDistances();
          projGroup.add(line);

          const ghost = new THREE.Mesh(
            new THREE.SphereGeometry(0.022, 10, 10),
            new THREE.MeshBasicMaterial({ color: w.color, transparent: true, opacity: 0.75 })
          );
          ghost.position.copy(t);
          projGroup.add(ghost);
        }
      }
    }

    for (const o of opposites || []) {
      const pos = toWorld(o.xyz);
      const len = pos.length();
      if (len > 1e-6) {
        const arrow = new THREE.ArrowHelper(
          pos.clone().normalize(), new THREE.Vector3(0, 0, 0), len, OPPOSITE_COLOR, 0.05, 0.026
        );
        arrow.line.material.transparent = true;
        arrow.line.material.opacity = 0.4;
        arrow.cone.material.transparent = true;
        arrow.cone.material.opacity = 0.55;
        userGroup.add(arrow);
      }
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.022, 12, 12),
        new THREE.MeshBasicMaterial({ color: OPPOSITE_COLOR })
      );
      dot.position.copy(pos);
      userGroup.add(dot);
      const label = makeLabelSprite(o.word, OPPOSITE_CSS, { small: true });
      label.position.set(pos.x, pos.y + 0.06, pos.z);
      userGroup.add(label);
    }
  }

  function setCloudVisible(visible) {
    cloudMesh.visible = visible;
  }

  function setProjections(visible) {
    showProjections = visible;
    walls.visible = visible;
    update(...lastArgs);
  }

  // Snap the camera to an exact axis-aligned view so a plane reads flat --
  // 'free' just re-enables orbiting from the default three-quarter angle.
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

  return { update, setCloudVisible, setProjections, setView, views: Object.keys(VIEWS) };
}
