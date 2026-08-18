import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';

const SCALE = 10; // cloud coords are ~-0.09..0.09; scale up for a comfortable camera distance

const CEFR_COLORS = {
  A1: 0x2b6cb0, A2: 0x3182ce, B1: 0x38a169,
  B2: 0xd69e2e, C1: 0xdd6b20, C2: 0xc53030,
};

function makeGlowTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.35, 'rgba(255,255,255,0.7)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  return tex;
}

function makeLabelSprite(text, color) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const fontSize = 56;
  ctx.font = `600 ${fontSize}px -apple-system, sans-serif`;
  const width = Math.ceil(ctx.measureText(text).width) + 32;
  canvas.width = width;
  canvas.height = fontSize + 22;
  ctx.font = `600 ${fontSize}px -apple-system, sans-serif`;
  const r = 10;
  ctx.fillStyle = 'rgba(10,12,18,0.82)';
  ctx.beginPath();
  ctx.roundRect(0, 0, canvas.width, canvas.height, r);
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 16, canvas.height / 2 + 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true });
  const sprite = new THREE.Sprite(mat);
  const aspect = canvas.width / canvas.height;
  const labelHeight = 0.1;
  sprite.scale.set(labelHeight * aspect, labelHeight, 1);
  return sprite;
}

export function createScene3D(container, cloudPoints) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080a0f);
  scene.fog = new THREE.FogExp2(0x080a0f, 0.05);

  const camera = new THREE.PerspectiveCamera(
    50, container.clientWidth / container.clientHeight, 0.01, 100
  );
  camera.position.set(2.1, 1.6, 2.1);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.5;
  controls.addEventListener('start', () => { controls.autoRotate = false; });

  scene.add(new THREE.AmbientLight(0xffffff, 1.2));
  const key = new THREE.PointLight(0xffffff, 40, 20);
  key.position.set(3, 3, 3);
  scene.add(key);

  // soft ground grid for depth cues, sitting below the cloud
  const grid = new THREE.GridHelper(2.6, 26, 0x1c2130, 0x14171f);
  grid.position.y = -1.05;
  scene.add(grid);
  const axes = new THREE.AxesHelper(1.05);
  axes.material.transparent = true;
  axes.material.opacity = 0.35;
  scene.add(axes);

  const glowTex = makeGlowTexture();

  // background cloud, rendered as soft glowing points
  const geom = new THREE.BufferGeometry();
  const positions = new Float32Array(cloudPoints.length * 3);
  const colors = new Float32Array(cloudPoints.length * 3);
  const tmpColor = new THREE.Color();
  cloudPoints.forEach((p, i) => {
    positions[i * 3 + 0] = p.xyz[0] * SCALE;
    positions[i * 3 + 1] = p.xyz[1] * SCALE;
    positions[i * 3 + 2] = p.xyz[2] * SCALE;
    tmpColor.setHex(CEFR_COLORS[p.cefr] ?? 0x718096);
    colors[i * 3 + 0] = tmpColor.r;
    colors[i * 3 + 1] = tmpColor.g;
    colors[i * 3 + 2] = tmpColor.b;
  });
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const cloudMat = new THREE.PointsMaterial({
    size: 0.05, vertexColors: true, transparent: true, opacity: 0.75,
    sizeAttenuation: true, map: glowTex, alphaMap: glowTex,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const cloudPointsMesh = new THREE.Points(geom, cloudMat);
  scene.add(cloudPointsMesh);

  const userGroup = new THREE.Group();
  scene.add(userGroup);

  function render() {
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(render);
  }
  render();

  const resizeObserver = new ResizeObserver(() => {
    const w = container.clientWidth, h = container.clientHeight;
    if (w === 0 || h === 0) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
  resizeObserver.observe(container);

  function update(userWords, selectedId) {
    userGroup.clear();
    for (const w of userWords) {
      const isSel = w.id === selectedId;
      const pos = new THREE.Vector3(w.xyz[0] * SCALE, w.xyz[1] * SCALE, w.xyz[2] * SCALE);

      // soft glow halo behind the marker
      const glowMat = new THREE.SpriteMaterial({
        map: glowTex, color: w.color, transparent: true, opacity: isSel ? 0.9 : 0.6,
        blending: THREE.AdditiveBlending, depthWrite: false,
      });
      const glow = new THREE.Sprite(glowMat);
      glow.scale.setScalar(isSel ? 0.32 : 0.22);
      glow.position.copy(pos);
      userGroup.add(glow);

      const geo = new THREE.SphereGeometry(isSel ? 0.05 : 0.032, 20, 20);
      const mat = new THREE.MeshStandardMaterial({
        color: w.color, emissive: w.color, emissiveIntensity: 0.5, roughness: 0.35, metalness: 0.1,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(pos);
      userGroup.add(mesh);

      if (isSel) {
        const ringGeo = new THREE.RingGeometry(0.065, 0.08, 32);
        const ringMat = new THREE.MeshBasicMaterial({ color: w.color, side: THREE.DoubleSide, transparent: true, opacity: 0.7 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.copy(pos);
        ring.lookAt(camera.position);
        userGroup.add(ring);
      }

      const label = makeLabelSprite(w.text, w.color);
      label.position.set(pos.x, pos.y + 0.1, pos.z);
      userGroup.add(label);
    }
  }

  function setCloudVisible(visible) {
    cloudPointsMesh.visible = visible;
  }

  return { update, setCloudVisible };
}
