import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';

const SCALE = 10; // cloud coords are ~-0.09..0.09; scale up for a comfortable camera distance

const CEFR_COLORS = {
  A1: 0x2b6cb0, A2: 0x3182ce, B1: 0x38a169,
  B2: 0xd69e2e, C1: 0xdd6b20, C2: 0xc53030,
};

function makeLabelSprite(text, color) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const fontSize = 48;
  ctx.font = `${fontSize}px -apple-system, sans-serif`;
  const width = Math.ceil(ctx.measureText(text).width) + 24;
  canvas.width = width;
  canvas.height = fontSize + 16;
  ctx.font = `${fontSize}px -apple-system, sans-serif`;
  ctx.fillStyle = 'rgba(10,12,18,0.85)';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 12, canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true });
  const sprite = new THREE.Sprite(mat);
  const aspect = canvas.width / canvas.height;
  const labelHeight = 0.11;
  sprite.scale.set(labelHeight * aspect, labelHeight, 1);
  return sprite;
}

export function createScene3D(container, cloudPoints) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c0e13);

  const camera = new THREE.PerspectiveCamera(
    50, container.clientWidth / container.clientHeight, 0.01, 100
  );
  camera.position.set(1.8, 1.4, 1.8);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  scene.add(new THREE.AxesHelper(1.1));
  scene.add(new THREE.AmbientLight(0xffffff, 1.0));

  // background cloud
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
    size: 0.035, vertexColors: true, transparent: true, opacity: 0.55, sizeAttenuation: true,
  });
  scene.add(new THREE.Points(geom, cloudMat));

  const userGroup = new THREE.Group();
  scene.add(userGroup);

  function render() {
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(render);
  }
  render();

  window.addEventListener('resize', () => {
    const w = container.clientWidth, h = container.clientHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });

  function update(userWords, selectedId) {
    userGroup.clear();
    for (const w of userWords) {
      const isSel = w.id === selectedId;
      const geo = new THREE.SphereGeometry(isSel ? 0.045 : 0.03, 16, 16);
      const mat = new THREE.MeshBasicMaterial({ color: w.color });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(w.xyz[0] * SCALE, w.xyz[1] * SCALE, w.xyz[2] * SCALE);
      userGroup.add(mesh);

      if (isSel) {
        const ringGeo = new THREE.RingGeometry(0.06, 0.075, 24);
        const ringMat = new THREE.MeshBasicMaterial({ color: w.color, side: THREE.DoubleSide, transparent: true, opacity: 0.6 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.copy(mesh.position);
        ring.lookAt(camera.position);
        userGroup.add(ring);
      }

      const label = makeLabelSprite(w.text, w.color);
      label.position.set(mesh.position.x, mesh.position.y + 0.09, mesh.position.z);
      userGroup.add(label);
    }
  }

  return { update };
}
