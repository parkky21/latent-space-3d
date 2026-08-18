import { createScene3D } from '/scene3d.js';
import { createPlane } from '/planes2d.js';

const USER_COLORS = ['#ff5c8a', '#5ce1ff', '#ffd23f', '#7cff5c', '#c77cff', '#ff9f5c', '#5cffe1', '#f97fb0'];

const state = {
  cloud: [],
  userWords: [],
  selectedId: null,
  nextColorIdx: 0,
  nextId: 1,
  showCloud: false,
};

let scene3D = null;
const planes = {};

async function fetchJSON(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  return res.json();
}

function nextColor() {
  const c = USER_COLORS[state.nextColorIdx % USER_COLORS.length];
  state.nextColorIdx += 1;
  return c;
}

function refreshViews() {
  if (scene3D) scene3D.update(state.userWords, state.selectedId);
  for (const key of Object.keys(planes)) planes[key].update(state.userWords, state.selectedId);
  renderWordList();
  renderNeighborPanel();
}

function renderWordList() {
  const ul = document.getElementById('word-list');
  ul.innerHTML = '';
  for (const w of state.userWords) {
    const li = document.createElement('li');
    li.className = w.id === state.selectedId ? 'selected' : '';
    li.innerHTML = `
      <span class="swatch" style="background:${w.color}"></span>
      <span class="word-text">${escapeHtml(w.text)}</span>
      <span class="cos-badge" title="cosine(original, reconstructed)">cos ${w.cosine.toFixed(2)}</span>
      <button class="remove-btn" title="remove">&times;</button>
    `;
    li.addEventListener('click', (e) => {
      if (e.target.classList.contains('remove-btn')) return;
      state.selectedId = w.id;
      refreshViews();
    });
    li.querySelector('.remove-btn').addEventListener('click', () => {
      state.userWords = state.userWords.filter((x) => x.id !== w.id);
      if (state.selectedId === w.id) state.selectedId = null;
      refreshViews();
    });
    ul.appendChild(li);
  }
}

function renderNeighborPanel() {
  const body = document.getElementById('neighbor-body');
  const w = state.userWords.find((x) => x.id === state.selectedId);
  if (!w) {
    body.innerHTML = '<p class="placeholder">Add a word and click it in the list to see this.</p>';
    return;
  }
  const set384 = new Set(w.neighbors_384.map((n) => n.word));
  const set3d = new Set(w.neighbors_3d.map((n) => n.word));
  const overlapCount = [...set384].filter((word) => set3d.has(word)).length;

  const renderList = (items, otherSet, valueKey, valueLabel) => items
    .filter((n) => n.word !== w.text)
    .map((n) => {
      const shared = otherSet.has(n.word);
      const cls = shared ? 'neighbor-overlap-word' : '';
      return `<li><span class="${cls}">${escapeHtml(n.word)}</span> <span class="metric">${valueLabel} ${n[valueKey].toFixed(3)}</span></li>`;
    }).join('');

  body.innerHTML = `
    <div class="neighbor-col">
      <h3>True neighbors — 384-dim MiniLM space</h3>
      <ol>${renderList(w.neighbors_384, set3d, 'sim', 'sim')}</ol>
    </div>
    <div class="neighbor-col">
      <h3>Neighbors after the squeeze — 3-dim space</h3>
      <ol>${renderList(w.neighbors_3d, set384, 'dist', 'dist')}</ol>
    </div>
    <p style="grid-column:1/-1;color:var(--text-dim);font-size:0.78rem;margin:4px 0 0;">
      "${escapeHtml(w.text)}": ${overlapCount}/8 of its true neighbors survive as 3-dim neighbors.
      Reconstruction cosine ${w.cosine.toFixed(3)}, MSE ${w.mse.toFixed(5)}.
      ${w.in_corpus ? '' : '<em>(not in training corpus — embedded on the fly)</em>'}
    </p>
  `;
}

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

async function addWords() {
  const input = document.getElementById('word-input');
  const raw = input.value;
  const texts = raw.split(/[,\n]/).map((t) => t.trim()).filter(Boolean);
  if (!texts.length) return;

  const btn = document.getElementById('add-btn');
  btn.disabled = true;
  try {
    const { results } = await fetchJSON('/api/project', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texts }),
    });
    let lastId = state.selectedId;
    for (const r of results) {
      const id = state.nextId++;
      state.userWords.push({
        id,
        text: r.text,
        xyz: r.xyz,
        cosine: r.cosine,
        mse: r.mse,
        in_corpus: r.in_corpus,
        neighbors_384: r.neighbors_384,
        neighbors_3d: r.neighbors_3d,
        color: nextColor(),
      });
      lastId = id;
    }
    state.selectedId = lastId;
    input.value = '';
    refreshViews();
  } catch (err) {
    console.error(err);
    alert('Failed to project words: ' + err.message);
  } finally {
    btn.disabled = false;
  }
}

function renderMetrics(m) {
  const body = document.getElementById('metrics-body');
  const pct = (x) => (x * 100).toFixed(1) + '%';
  body.innerHTML = `
    <div>explained variance (k=3)</div><div class="val">${pct(m.explained_variance_ratio)}</div>
    <div>mean cosine (val)</div><div class="val">${m.val_cosine_mean.toFixed(3)}</div>
    <div>mean MSE (val)</div><div class="val">${m.val_mse.toExponential(2)}</div>
    <div>PCA baseline MSE</div><div class="val">${m.pca_baseline_mse.toExponential(2)}</div>
    <div>trained vs PCA gap</div><div class="val">${m.pca_vs_trained_gap_pct.toFixed(3)}%</div>
    <div>best epoch / stopped</div><div class="val">${m.best_epoch} / ${m.stopped_epoch}</div>
    <div>train / val words</div><div class="val">${m.n_train} / ${m.n_val}</div>
    <div class="note">
      This is a strictly <em>linear</em> autoencoder — mathematically equivalent to
      PCA truncated at 3 components. The trained matrices land within
      ${m.pca_vs_trained_gap_pct.toFixed(3)}% of the exact PCA optimum, so training
      converged; the low explained variance is a hard information bottleneck of
      going from 384 to 3 dimensions, not a training shortfall. See
      <code>analysis/report.md</code> for the full breakdown.
    </div>
  `;
}

async function init() {
  const [cloudResp, metrics] = await Promise.all([
    fetchJSON('/api/cloud'),
    fetchJSON('/api/metrics'),
  ]);
  state.cloud = cloudResp.points;
  renderMetrics(metrics);

  scene3D = createScene3D(document.getElementById('three-container'), state.cloud);
  scene3D.setCloudVisible(state.showCloud);

  const selectHandler = (id) => {
    if (id == null) return;
    state.selectedId = id;
    refreshViews();
  };

  planes.xy = createPlane(document.getElementById('plane-xy'), [0, 1], state.cloud, null, selectHandler);
  planes.xz = createPlane(document.getElementById('plane-xz'), [0, 2], state.cloud, null, selectHandler);
  planes.yz = createPlane(document.getElementById('plane-yz'), [1, 2], state.cloud, null, selectHandler);
  for (const key of Object.keys(planes)) planes[key].setCloudVisible(state.showCloud);

  const cloudToggle = document.getElementById('cloud-toggle');
  cloudToggle.checked = state.showCloud;
  cloudToggle.addEventListener('change', () => {
    state.showCloud = cloudToggle.checked;
    scene3D.setCloudVisible(state.showCloud);
    for (const key of Object.keys(planes)) planes[key].setCloudVisible(state.showCloud);
  });

  document.getElementById('add-btn').addEventListener('click', addWords);
  document.getElementById('word-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) addWords();
  });

  refreshViews();
}

init().catch((err) => {
  console.error(err);
  document.getElementById('metrics-body').textContent = 'Failed to load: ' + err.message;
});
