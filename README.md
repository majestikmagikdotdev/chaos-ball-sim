# ⚡ Chaos Ball Draw Simulator

<img width="946" height="801" alt="image" src="https://github.com/user-attachments/assets/0a28b272-a817-4766-bc39-ea69c51600e6" />


A 3D physics simulation of 69 balls in a rotating drum, driven by deterministic
turbulence and elastic collisions. Uses a 69-white-ball / 26-red-ball draw format
as a math and physics experiment. Runs entirely in the browser via
[PyScript](https://pyscript.net) — no server required.

## How it works

- **Physics core** (`chaos_sim.py`) — pure Python + NumPy:
  - Multi-frequency sinusoidal turbulence field
  - Rotating gravity vector
  - Elastic ball-ball and ball-wall collisions
  - Two-phase draw sequence (5 white balls 1–69, then 1 red ball 1–26)
- **Renderer** (`index.html`) — Three.js 3D scene with PyScript physics bridge;
  balls rendered as textured 3D spheres inside a glass drum with a chute animation
- **No RNG during simulation** — all chaos is deterministic; entropy is seeded
  once at startup from `time.time_ns()`

## Usage

### Local (Python HTTP server)

```bash
cd chaos-ball-sim
python3 -m http.server 8080
# open http://localhost:8080
```

> `file://` won't work — PyScript requires HTTP due to CORS restrictions on
> module fetches.

### GitHub Pages

1. Push this repo to GitHub
2. Go to **Settings → Pages**
3. Set source to `main` branch, `/ (root)` folder
4. Your sim will be live at `https://<username>.github.io/<repo>/`

## Reproducing a draw

Every run prints its seed in the HUD. To replay an exact draw, paste that seed
into the seed field before clicking Start.

## Project structure

```
chaos-ball-sim/
├── index.html          # PyScript page + canvas renderer
├── chaos_sim.py        # Physics engine (TurbulenceField, PhysicsEngine, DrawManager)
├── .gitignore
└── README.md
```

## Requirements

Browser only — no local Python install needed to run the site.
NumPy is loaded automatically by PyScript/Pyodide on first page load (~3–5s).

## Author

Jamil Matheny

---

[![Support the Project](https://img.shields.io/badge/Support%20the%20Project-PayPal-003087?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/ncp/payment/HKH74KV48N6P4)

Enjoying the sim? A tip keeps it running. Totally optional. 🙏
