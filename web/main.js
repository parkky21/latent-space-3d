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
  showOpposites: false,
  showProjections: false,
  view: '3D',
  model: 'linear',
  modelList: [],
};

let scene3D = null;
let planes = {};

const PLANE_DEFS = [
  ['xy', 'plane-xy', [0, 1]],
  ['xz', 'plane-xz', [0, 2]],
  ['yz', 'plane-yz', [1, 2]],
];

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

function refreshViews() {
  const sel = selectedWord();
  const opposites = state.showOpposites && sel ? resolveOpposites(sel) : [];
  if (scene3D) scene3D.update(state.userWords, state.selectedId, opposites);
  for (const key of Object.keys(planes)) planes[key].update(state.userWords, state.selectedId);
  renderWordList();
  renderNeighborPanel(sel);
  // the hint is only for a genuinely empty stage -- the corpus cloud counts
  // as content, so don't overlay text on top of it
  const stageEmpty = state.userWords.length === 0 && !state.showCloud;
  document.getElementById('empty-hint').classList.toggle('hidden', !stageEmpty);
}

// Map a word's least-similar 384-dim words onto their 3-dim coordinates.
function resolveOpposites(sel, limit = 6) {
  const out = [];
  for (const n of sel.opposites_384 || []) {
    const p = state.cloudByWord.get(n.word);
    if (p) out.push({ word: n.word, xyz: p.xyz, sim: n.sim });
    if (out.length >= limit) break;
  }
  return out;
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

  const oppCol = document.getElementById('nb-opp-col');
  oppCol.classList.toggle('hidden', !state.showOpposites);
  if (state.showOpposites) {
    const opp = (sel.opposites_384 || []).slice(0, 7);
    document.getElementById('nb-opp').innerHTML = opp
      .map((n) => `<li>${escapeHtml(n.word)} <span class="metric">sim ${n.sim.toFixed(3)}</span></li>`)
      .join('');
    const lowest = opp.length ? opp[0].sim : 0;
    oppCol.querySelector('.opp-note').textContent =
      `Not antonyms. MiniLM embeddings all sit in a narrow positive cone — the `
      + `lowest similarity to "${sel.text}" anywhere in the corpus is ${lowest.toFixed(3)}, `
      + `never negative. "Opposite" here means most unrelated, not opposite in meaning.`;
  }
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
      body: JSON.stringify({ texts, model: state.model }),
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
  // pca_vs_trained_gap_pct only exists for the linear model -- the nonlinear
  // one has no closed-form optimum to compare against.
  const hasPca = typeof m.pca_vs_trained_gap_pct === 'number';
  const pcaRow = hasPca
    ? `<div>trained vs PCA gap</div><div class="val">${m.pca_vs_trained_gap_pct.toFixed(3)}%</div>`
    : '';
  const note = hasPca
    ? `Strictly linear — mathematically equivalent to PCA truncated at 3
       components, and trained to within ${m.pca_vs_trained_gap_pct.toFixed(3)}% of that
       optimum. The low explained variance is the hard cost of 3 dims, not a
       training shortfall.`
    : `Nonlinear (GELU) encoder/decoder. There is no closed-form optimum to
       verify against here — unlike the linear model, this one can land in a
       local minimum. It recovers more variance, but the 3-dim bottleneck
       still dominates.`;
  body.innerHTML = `
    <div>explained variance (k=3)</div><div class="val">${pct(m.explained_variance_ratio)}</div>
    <div>mean cosine (val)</div><div class="val">${m.val_cosine_mean.toFixed(3)}</div>
    <div>mean MSE (val)</div><div class="val">${m.val_mse.toExponential(2)}</div>
    ${pcaRow}
    <div>best epoch / stopped</div><div class="val">${m.best_epoch} / ${m.stopped_epoch}</div>
    <div>train / val words</div><div class="val">${m.n_train} / ${m.n_val}</div>
    <div class="note">${note}</div>
  `;
}

function renderViewButtons() {
  const el = document.getElementById('view-buttons');
  if (!el || !scene3D) return;
  el.innerHTML = '';
  for (const name of scene3D.views) {
    const b = document.createElement('button');
    b.textContent = name;
    b.className = name === state.view ? 'active' : '';
    b.addEventListener('click', () => {
      state.view = name;
      scene3D.setView(name);
      renderViewButtons();
    });
    el.appendChild(b);
  }
}

// Relative luminance, so the level letters flip to dark ink on the bright end
// of the ramp instead of disappearing into it.
function isLight(hex) {
  const n = parseInt(hex.slice(1), 16);
  const lin = (v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  const L = 0.2126 * lin((n >> 16) & 255) + 0.7152 * lin((n >> 8) & 255) + 0.0722 * lin(n & 255);
  return L > 0.45;
}

function renderLegend() {
  const el = document.getElementById('legend-swatches');
  el.innerHTML = Object.entries(CEFR_RAMP)
    .map(([lvl, c]) => `<span class="${isLight(c) ? 'on-light' : ''}" style="background:${c}">${lvl}</span>`)
    .join('');
}

// Save the stage as a high-res PNG. The HUD is DOM, so it is never in the
// canvas -- what downloads is the bare 3D frame at 3x.
function savePNG() {
  if (!scene3D) return;
  const btn = document.getElementById('shot-btn');
  btn.disabled = true;
  try {
    const { dataUrl, width, height } = scene3D.capturePNG({ scale: 3 });
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `latent-space-${state.model}-${stamp}.png`;
    a.click();
    btn.title = `Saved ${width}x${height} PNG (S)`;
  } catch (err) {
    console.error(err);
    alert('Could not save the image: ' + err.message);
  } finally {
    btn.disabled = false;
  }
}

const selectHandler = (id) => {
  state.selectedId = id;
  refreshViews();
};

// (Re)build every view against the currently loaded cloud.
function buildViews() {
  const container = document.getElementById('three-container');
  if (scene3D) scene3D.dispose();
  container.innerHTML = '';
  scene3D = createScene3D(container, state.cloud);
  scene3D.setCloudVisible(state.showCloud);
  scene3D.setProjections(state.showProjections);
  if (state.view !== '3D') scene3D.setView(state.view);
  renderViewButtons();

  planes = {};
  for (const [key, elId, axes] of PLANE_DEFS) {
    planes[key] = createPlane(document.getElementById(elId), axes, state.cloud, selectHandler);
    planes[key].setCloudVisible(state.showCloud);
  }
}

// Load a model's cloud + metrics, then re-project any words already added
// so the same words are shown through the newly selected encoder.
async function loadModel(key) {
  const toggle = document.getElementById('model-toggle');
  toggle.querySelectorAll('button').forEach((b) => { b.disabled = true; });
  try {
    const [cloudResp, metrics] = await Promise.all([
      fetchJSON(`/api/cloud?model=${encodeURIComponent(key)}`),
      fetchJSON(`/api/metrics?model=${encodeURIComponent(key)}`),
    ]);
    state.model = key;
    state.cloud = cloudResp.points;
    state.cloudByWord = new Map(state.cloud.map((p) => [p.word, p]));
    renderMetrics(metrics);
    buildViews();

    if (state.userWords.length) {
      const texts = state.userWords.map((w) => w.text);
      const { results } = await fetchJSON('/api/project', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ texts, model: key }),
      });
      // results come back in request order, so re-attach to the same chips
      state.userWords = state.userWords.map((w, i) => ({ ...w, ...results[i] }));
    }
    renderModelToggle();
    refreshViews();
  } finally {
    toggle.querySelectorAll('button').forEach((b) => { b.disabled = false; });
  }
}

function renderModelToggle() {
  const toggle = document.getElementById('model-toggle');
  toggle.innerHTML = '';
  for (const m of state.modelList) {
    const btn = document.createElement('button');
    btn.className = m.key === state.model ? 'active' : '';
    btn.innerHTML = `${escapeHtml(m.label)}<span class="ev">${(m.explained_variance_ratio * 100).toFixed(1)}% variance</span>`;
    btn.addEventListener('click', () => {
      if (m.key !== state.model) loadModel(m.key).catch((e) => alert('Failed to switch model: ' + e.message));
    });
    toggle.appendChild(btn);
  }
  const active = state.modelList.find((m) => m.key === state.model);
  document.getElementById('model-detail').textContent = active ? active.detail : '';
  document.getElementById('brand-sub').textContent =
    active ? `384d \u2192 3d \u00b7 ${active.label.toLowerCase()} autoencoder` : '';
}

async function init() {
  const info = await fetchJSON('/api/models');
  state.modelList = info.models;
  state.model = info.default;
  renderLegend();
  await loadModel(state.model);

  const cloudToggle = document.getElementById('cloud-toggle');
  cloudToggle.checked = state.showCloud;
  const legend = document.getElementById('cefr-legend');
  legend.classList.toggle('hidden', !state.showCloud);
  cloudToggle.addEventListener('change', () => {
    state.showCloud = cloudToggle.checked;
    scene3D.setCloudVisible(state.showCloud);
    for (const key of Object.keys(planes)) planes[key].setCloudVisible(state.showCloud);
    legend.classList.toggle('hidden', !state.showCloud);
    refreshViews();
  });

  const projToggle = document.getElementById('proj-toggle');
  projToggle.checked = state.showProjections;
  projToggle.addEventListener('change', () => {
    state.showProjections = projToggle.checked;
    scene3D.setProjections(state.showProjections);
  });

  const oppToggle = document.getElementById('opposite-toggle');
  oppToggle.checked = state.showOpposites;
  oppToggle.addEventListener('change', () => {
    state.showOpposites = oppToggle.checked;
    refreshViews();
  });

  document.getElementById('shot-btn').addEventListener('click', savePNG);
  // 'S' anywhere except while typing a word
  window.addEventListener('keydown', (e) => {
    if (e.key !== 's' && e.key !== 'S') return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const el = document.activeElement;
    if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')) return;
    e.preventDefault();
    savePNG();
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
