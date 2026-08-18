const CEFR_COLORS = {
  A1: '#2b6cb0', A2: '#3182ce', B1: '#38a169',
  B2: '#d69e2e', C1: '#dd6b20', C2: '#c53030',
};

const AXIS_LABEL = ['x', 'y', 'z'];

// axes: [i, j] indices into xyz, e.g. [0,1] for the X-Y plane.
export function createPlane(canvas, axes, cloudPoints, onHover, onClick) {
  const ctx = canvas.getContext('2d');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssSize = canvas.clientWidth || 360;
  canvas.width = cssSize * dpr;
  canvas.height = cssSize * dpr;
  ctx.scale(dpr, dpr);
  const size = cssSize;
  const pad = 28;

  const [ai, aj] = axes;
  let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
  for (const p of cloudPoints) {
    const a = p.xyz[ai], b = p.xyz[aj];
    if (a < minA) minA = a; if (a > maxA) maxA = a;
    if (b < minB) minB = b; if (b > maxB) maxB = b;
  }
  // square, symmetric bounds so all three panels share the same visual scale
  const span = Math.max(maxA - minA, maxB - minB) * 1.15;
  const cx = (minA + maxA) / 2, cy = (minB + maxB) / 2;
  minA = cx - span / 2; maxA = cx + span / 2;
  minB = cy - span / 2; maxB = cy + span / 2;

  function toPx(a, b) {
    const x = pad + ((a - minA) / (maxA - minA)) * (size - 2 * pad);
    const y = size - pad - ((b - minB) / (maxB - minB)) * (size - 2 * pad);
    return [x, y];
  }

  let currentUserWords = [];
  let currentSelectedId = null;
  let showCloud = true;

  function draw() {
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#0c0e13';
    ctx.fillRect(0, 0, size, size);

    // axes
    ctx.strokeStyle = '#2a2f3d';
    ctx.lineWidth = 1;
    const [ox, oy] = toPx(0, 0);
    ctx.beginPath(); ctx.moveTo(pad, oy); ctx.lineTo(size - pad, oy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ox, pad); ctx.lineTo(ox, size - pad); ctx.stroke();
    ctx.fillStyle = '#6b7280';
    ctx.font = '11px -apple-system, sans-serif';
    ctx.fillText(AXIS_LABEL[ai], size - pad + 6, oy + 4);
    ctx.fillText(AXIS_LABEL[aj], ox - 4, pad - 8);

    // background cloud
    if (showCloud) {
      for (const p of cloudPoints) {
        const [x, y] = toPx(p.xyz[ai], p.xyz[aj]);
        ctx.fillStyle = CEFR_COLORS[p.cefr] ?? '#718096';
        ctx.globalAlpha = 0.35;
        ctx.beginPath();
        ctx.arc(x, y, 1.4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    // user markers
    for (const w of currentUserWords) {
      const [x, y] = toPx(w.xyz[ai], w.xyz[aj]);
      const isSel = w.id === currentSelectedId;
      ctx.beginPath();
      ctx.arc(x, y, isSel ? 7 : 5, 0, Math.PI * 2);
      ctx.fillStyle = w.color;
      ctx.fill();
      if (isSel) {
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      }
      ctx.fillStyle = '#e6e8ef';
      ctx.font = isSel ? 'bold 12px -apple-system, sans-serif' : '11px -apple-system, sans-serif';
      ctx.fillText(w.text, x + 9, y - 8);
    }
  }

  function hitTestUser(px, py) {
    for (const w of currentUserWords) {
      const [x, y] = toPx(w.xyz[ai], w.xyz[aj]);
      if (Math.hypot(px - x, py - y) < 9) return w;
    }
    return null;
  }

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (size / rect.width);
    const py = (e.clientY - rect.top) * (size / rect.height);
    const hit = hitTestUser(px, py);
    canvas.style.cursor = hit ? 'pointer' : 'crosshair';
    if (onHover) onHover(hit ? hit.id : null);
  });
  canvas.addEventListener('mouseleave', () => { if (onHover) onHover(null); });
  canvas.addEventListener('click', (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (size / rect.width);
    const py = (e.clientY - rect.top) * (size / rect.height);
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
