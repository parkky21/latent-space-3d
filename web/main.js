import { createScene3D, CEFR_RAMP } from '/scene3d.js';
import { createPlane } from '/planes2d.js';

// validated categorical accents (dark surface) -- each word also carries its label
const USER_COLORS = ['#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767'];

const state = {
  cloud: [],
  cloudByWord: new Map(),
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
  return USER_COLORS[state.nextColorIdx++ % USER_COLORS.length];
}

function selectedWord() {
  return state.userWords.find((w) => w.id === state.selectedId) ?? null;
}

// resolve a neighbor list to cloud coordinates for the 3D overlay
function resolveNeighbors(list, selfText, limit = 5) {
  const out = [];
  for (const n of list) {
    if (n.word === selfText) continue;
    const p = state.cloudByWord.get(n.word);
    if (p) out.push({ word: n.word, xyz: p.xyz });
    if (out.length >= limit) break;
  }
  return out;
}

function refreshViews() {
  const sel = selectedWord();
  const overlay = sel
    ? {
        origin: sel.xyz,
        n384: resolveNeighbors(sel.neighbors_384, sel.text),
        n3d: resolveNeighbors(sel.neighbors_3d, sel.text),
      }
    : null;
  if (scene3D) scene3D.update(state.userWords, state.selectedId, overlay);
  for (const key of Object.keys(planes)) planes[key].update(state.userWords, state.selectedId);
  renderWordList();
  renderNeighborPanel(sel);
  document.getElementById('empty-hint').classList.toggle('hidden', state.userWords.length > 0);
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
      state.selectedId = state.selectedId === w.id ? null : w.id;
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

function renderNeighborPanel(sel) {
  const panel = document.getElementById('hud-neighbors');
  if (!sel) {
    panel.classList.add('hidden');
    return;
  }
  panel.classList.remove('hidden');

  const set384 = new Set(sel.neighbors_384.map((n) => n.word));
  const set3d = new Set(sel.neighbors_3d.map((n) => n.word));
  const overlapCount = [...set384].filter((w) => set3d.has(w) && w !== sel.text).length;

  document.getElementById('nb-title').textContent = sel.text;
  document.getElementById('nb-verdict').textContent =
    `${overlapCount}/${set384.size - (set384.has(sel.text) ? 1 : 0)} true neighbors survive the squeeze · recon cos ${sel.cosine.toFixed(3)}`
    + (sel.in_corpus ? '' : ' · not in training corpus');

  const fill = (elId, items, otherSet, key, label) => {
    document.getElementById(elId).innerHTML = items
      .filter((n) => n.word !== sel.text)
      .map((n) => {
        const cls = otherSet.has(n.word) ? 'shared-word' : '';
        return `<li><span class="${cls}">${escapeHtml(n.word)}</span> <span class="metric">${label} ${n[key].toFixed(3)}</span></li>`;
      })
      .join('');
  };
  fill('nb-384', sel.neighbors_384, set3d, 'sim', 'sim');
  fill('nb-3d', sel.neighbors_3d, set384, 'dist', 'dist');
}

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

async function addWords() {
  const input = document.getElementById('word-input');
  const texts = input.value.split(/[,\n]/).map((t) => t.trim()).filter(Boolean);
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
      state.userWords.push({ id, color: nextColor(), ...r });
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
    input.focus();
  }
}

function renderMetrics(m) {
  const body = document.getElementById('metrics-body');
  const pct = (x) => (x * 100).toFixed(1) + '%';
  body.innerHTML = `
    <div>explained variance (k=3)</div><div class="val">${pct(m.explained_variance_ratio)}</div>
    <div>mean cosine (val)</div><div class="val">${m.val_cosine_mean.toFixed(3)}</div>
    <div>mean MSE (val)</div><div class="val">${m.val_mse.toExponential(2)}</div>
    <div>trained vs PCA gap</div><div class="val">${m.pca_vs_trained_gap_pct.toFixed(3)}%</div>
    <div>best epoch / stopped</div><div class="val">${m.best_epoch} / ${m.stopped_epoch}</div>
    <div>train / val words</div><div class="val">${m.n_train} / ${m.n_val}</div>
    <div class="note">
      Strictly linear autoencoder — mathematically equivalent to PCA truncated
      at 3 components, and trained to within ${m.pca_vs_trained_gap_pct.toFixed(3)}%
      of that optimum. The low explained variance is the hard cost of 3 dims,
      not a training shortfall.
    </div>
  `;
}

function renderLegend() {
  const el = document.getElementById('legend-swatches');
  el.innerHTML = Object.entries(CEFR_RAMP)
    .map(([lvl, c]) => `<span style="background:${c}">${lvl}</span>`)
    .join('');
}

async function init() {
  const [cloudResp, metrics] = await Promise.all([
    fetchJSON('/api/cloud'),
    fetchJSON('/api/metrics'),
  ]);
  state.cloud = cloudResp.points;
  for (const p of state.cloud) state.cloudByWord.set(p.word, p);
  renderMetrics(metrics);
  renderLegend();

  scene3D = createScene3D(document.getElementById('three-container'), state.cloud);
  scene3D.setCloudVisible(state.showCloud);

  const selectHandler = (id) => {
    state.selectedId = id;
    refreshViews();
  };
  planes.xy = createPlane(document.getElementById('plane-xy'), [0, 1], state.cloud, selectHandler);
  planes.xz = createPlane(document.getElementById('plane-xz'), [0, 2], state.cloud, selectHandler);
  planes.yz = createPlane(document.getElementById('plane-yz'), [1, 2], state.cloud, selectHandler);
  for (const key of Object.keys(planes)) planes[key].setCloudVisible(state.showCloud);

  const cloudToggle = document.getElementById('cloud-toggle');
  cloudToggle.checked = state.showCloud;
  const legend = document.getElementById('cefr-legend');
  legend.classList.toggle('hidden', !state.showCloud);
  cloudToggle.addEventListener('change', () => {
    state.showCloud = cloudToggle.checked;
    scene3D.setCloudVisible(state.showCloud);
    for (const key of Object.keys(planes)) planes[key].setCloudVisible(state.showCloud);
    legend.classList.toggle('hidden', !state.showCloud);
  });

  document.getElementById('add-btn').addEventListener('click', addWords);
  document.getElementById('word-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') addWords();
  });
  document.getElementById('nb-close').addEventListener('click', () => {
    state.selectedId = null;
    refreshViews();
  });

  refreshViews();
}

init().catch((err) => {
  console.error(err);
  document.getElementById('metrics-body').textContent = 'Failed to load: ' + err.message;
});
