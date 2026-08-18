# Frontend

Zero-build: plain ES modules loaded directly by the browser, no bundler, no
npm install step. `server/app.py` mounts `web/` as static files at `/`.

```
web/
├── index.html      page structure + import map (maps bare "three" specifier to the vendored file)
├── style.css       dark theme, CSS variables, grid layout
├── main.js         state + orchestration: fetch, add/remove/select words, wire the two view modules together
├── scene3d.js       Three.js: background point cloud + user markers + OrbitControls
├── planes2d.js       Canvas2D: one instance per plane (X-Y, X-Z, Y-Z), pure functions, no shared state between them
└── vendor/            three.module.js + OrbitControls.js (fetched once by scripts/fetch_vendor.py)
```

## Why Canvas2D for the plane views instead of more WebGL

Three WebGL contexts plus the main 3D view is four contexts on one page —
a real source of context-loss bugs, especially on macOS/Safari. 8,652 dots
is trivial for Canvas2D, so the three plane panels (`planes2d.js`) are
drawn with plain `CanvasRenderingContext2D`, one `<canvas>` each, no shared
GL state to manage.

## State model

All state lives in one object in `main.js`:

```js
const state = {
  cloud: [],       // from GET /api/cloud, fetched once at startup
  userWords: [],   // [{id, text, xyz, cosine, mse, neighbors_384, neighbors_3d, color}, ...]
  selectedId: null,
};
```

There is no framework and no virtual DOM — `refreshViews()` is called after
every state change and does three things:
1. Calls `scene3D.update(userWords, selectedId)` — clears and rebuilds the
   Three.js user-marker group (spheres + labels + a highlight ring on the
   selected one).
2. Calls `.update(userWords, selectedId)` on each of the three plane
   instances — each redraws its canvas from scratch (cheap at this point
   count).
3. Re-renders the sidebar word list and the neighbor-comparison panel from
   plain template strings.

This is the entire "linking" mechanism: every view is a pure function of
the same `userWords` + `selectedId` state, redrawn on every change. There's
no per-view sync logic to keep consistent.

## How selection works across views

- Clicking a word in the sidebar list sets `state.selectedId` directly.
- Clicking a user marker inside any plane canvas (`planes2d.js` hit-tests
  mouse coordinates against each marker's projected pixel position) calls
  the same `onClick(id)` callback passed in from `main.js`.
- The 3D view does not currently support click-to-select (Three.js
  raycasting against the marker meshes would be the natural extension —
  see "extending" below); it does render the shared selection ring.

Whichever path sets `selectedId`, the same `refreshViews()` call fans the
change out everywhere, including the neighbor panel.

## Coordinate scaling

Trained coordinates are small (roughly ±0.09) because they're a linear
projection of unit-norm 384-dim vectors. `scene3d.js` fits the cloud to the
view at startup (`SCALE = 1.45 / maxAbs` over the cloud bounds) so the data
always fills the stage; `planes2d.js` computes symmetric per-panel bounds
the same way. These scalings are independent and don't need to match — each
view just needs to be internally consistent.

## Layout & the neighbor overlay

The 3D canvas is the full viewport; controls, plane small-multiples, and
the neighbor drawer float above it as backdrop-blurred panels. When a word
is selected, `main.js` resolves its neighbor lists to cloud coordinates
(via a word→point map built from `/api/cloud`) and passes an overlay object
to `scene3D.update()`, which draws **dashed** links to the word's true
384-dim neighbors and **solid** links to its 3-dim neighbors, with labeled
markers — the divergence between the two link sets is the information loss,
drawn directly in the space where it happens.

Colors follow the dataviz rules: CEFR level is ordered data, so the corpus
cloud uses a sequential single-hue blue ramp (dim = A1 → bright = C2);
user words get categorical accents validated for the dark surface, and every
word always carries a direct label so identity is never color-alone.

## Model toggle & the opposites layer

The sidebar's segmented control switches between the trained models. On
switch, `loadModel(key)` refetches `/api/cloud?model=…` and
`/api/metrics?model=…`, rebuilds every view against the new cloud, and
**re-projects any words already on screen** through the newly selected
encoder (one `/api/project` call with the same texts) — so the same words
stay on screen and you watch the layout rearrange. `renderMetrics` degrades
gracefully for the nonlinear model, which has no `pca_vs_trained_gap_pct`.

The **Least similar** toggle draws each selected word's least-similar corpus
words (`opposites_384` from the API) as muted grey vectors, plus a third
column in the neighbor drawer. It carries an explicit caveat in the UI:
MiniLM embeddings occupy a narrow positive cone, so pairwise cosine bottoms
out around 0.04 and never goes negative — these are the most *unrelated*
words, never antonyms. The control is deliberately not called "opposites":
nothing in this space is opposite.

## Plane projections & axis-aligned views

The **Plane projections** toggle (`scene3D.setProjections`) reveals three
faint grid walls at the bounding box and drops a dashed perpendicular from
each word onto all three, with a ghost marker where it lands. Those are the
exact 90° orthographic projections — the same quantity the three Canvas2D
panels plot, drawn in place so you can see where a word's x, y and z
components actually come from.

The **View** buttons (`scene3D.setView`) snap the camera to an exact
axis-aligned position: `x·y` looks straight down z, `x·z` down y, `y·z` down
x, and `3D` returns to the default three-quarter angle. Snapping disables
auto-rotate and preserves the current zoom distance. Viewed head-on, the 3D
stage reproduces the matching side panel exactly — the quickest way to
convince yourself the panels and the 3D view agree.

Both settings survive a model switch: `buildViews()` re-applies them after
rebuilding the scene.

The empty-state hint hides as soon as the stage has content — either user
words *or* the corpus cloud — so text never overlays the point cloud.

## Extending

- **New coloring mode** (e.g. shade the background cloud by `cos` /
  reconstruction quality instead of CEFR level): both `scene3d.js` and
  `planes2d.js` read color per-point from a `CEFR_COLORS` lookup at draw
  time — swap that lookup for a function of `p.cos` in both files.
- **A fifth view**: give it an `update(userWords, selectedId)` method with
  the same signature, add it to the `planes` (or a new) registry object in
  `main.js`, and it's automatically included in `refreshViews()`.
- **Click-to-select in the 3D view**: add a `THREE.Raycaster` on canvas
  click in `scene3d.js`, test against the sphere meshes in `userGroup`, and
  call the same selection callback pattern used in `planes2d.js`.
