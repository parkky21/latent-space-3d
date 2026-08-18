import { CEFR_RAMP, CEFR_FALLBACK } from '/scene3d.js';

const AXIS_LABEL = ['x', 'y', 'z'];

// axes: [i, j] indices into xyz, e.g. [0,1] for the x-y plane.
export function createPlane(canvas, axes, cloudPoints, onClick) {
  const ctx = canvas.getContext('2d');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssSize = canvas.clientWidth || 220;
  canvas.width = cssSize * dpr;
  canvas.height = cssSize * dpr;
  ctx.scale(dpr, dpr);
  const size = cssSize;
  const pad = 14;

  const [ai, aj] = axes;
  let maxAbs = 1e-6;
  for (const p of cloudPoints) {
    maxAbs = Math.max(maxAbs, Math.abs(p.xyz[ai]), Math.abs(p.xyz[aj]));
  }
  const span = maxAbs * 2.15;

  function toPx(a, b) {
    const x = size / 2 + (a / span) * (size - 2 * pad);
    const y = size / 2 - (b / span) * (size - 2 * pad);
    return [x, y];
  }

  let currentUserWords = [];
  let currentSelectedId = null;
  let showCloud = true;

  function draw() {
    ctx.clearRect(0, 0, size, size);

    // recessive axes through the origin
    ctx.strokeStyle = 'rgba(255,255,255,0.09)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad, size / 2); ctx.lineTo(size - pad, size / 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(size / 2, pad); ctx.lineTo(size / 2, size - pad); ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.28)';
    ctx.font = '9px -apple-system, sans-serif';
    ctx.fillText(AXIS_LABEL[ai], size - pad + 3, size / 2 + 3);
    ctx.fillText(AXIS_LABEL[aj], size / 2 - 3, pad - 4);

    if (showCloud) {
      // 'lighter' so overlapping dots accumulate the way the additive 3D cloud
      // does -- dense regions read bright instead of flat
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = 0.5;
      for (const p of cloudPoints) {
        const [x, y] = toPx(p.xyz[ai], p.xyz[aj]);
        ctx.fillStyle = CEFR_RAMP[p.cefr] ?? CEFR_FALLBACK;
        ctx.fillRect(x, y, 2, 2);
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    }

    for (const w of currentUserWords) {
      const [x, y] = toPx(w.xyz[ai], w.xyz[aj]);
      const isSel = w.id === currentSelectedId;
      ctx.strokeStyle = w.color;
      ctx.globalAlpha = isSel ? 0.7 : 0.35;
      ctx.lineWidth = isSel ? 1.6 : 1;
      ctx.beginPath();
      ctx.moveTo(size / 2, size / 2);
      ctx.lineTo(x, y);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(x, y, isSel ? 6 : 4.5, 0, Math.PI * 2);
      ctx.fillStyle = w.color;
      ctx.fill();
      // 2px surface ring separates the marker from the cloud behind it
      ctx.lineWidth = 2;
      ctx.strokeStyle = isSel ? '#ffffff' : 'rgba(7,10,18,0.9)';
      ctx.stroke();
      ctx.fillStyle = '#e8eaf1';
      ctx.font = `${isSel ? '600 ' : ''}10px -apple-system, sans-serif`;
      ctx.fillText(w.text, x + 8, y - 6);
    }
  }

  function hitTestUser(px, py) {
    for (const w of currentUserWords) {
      const [x, y] = toPx(w.xyz[ai], w.xyz[aj]);
      if (Math.hypot(px - x, py - y) < 10) return w;
    }
    return null;
  }

  function eventPos(e) {
    const rect = canvas.getBoundingClientRect();
    return [(e.clientX - rect.left) * (size / rect.width), (e.clientY - rect.top) * (size / rect.height)];
  }

  canvas.addEventListener('mousemove', (e) => {
    const [px, py] = eventPos(e);
    canvas.style.cursor = hitTestUser(px, py) ? 'pointer' : 'crosshair';
  });
  canvas.addEventListener('click', (e) => {
    const [px, py] = eventPos(e);
    const hit = hitTestUser(px, py);
    if (hit && onClick) onClick(hit.id);
  });

  draw();

  return {
    update(userWords, selectedId) {
      currentUserWords = userWords;
      currentSelectedId = selectedId;
      draw();
    },
    setCloudVisible(visible) {
      showCloud = visible;
      draw();
    },
  };
}
