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
projection of unit-norm 384-dim vectors. `scene3d.js` multiplies by a fixed
`SCALE = 10` for a comfortable camera distance; `planes2d.js` computes its
own per-panel bounds from the actual data (symmetric, padded 15%) so each
plane fills its canvas regardless of the raw coordinate range. These two
scalings are independent and don't need to match — each view just needs to
be internally consistent.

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
