# GPU SPH Fluid Simulation (Taichi + Vulkan)

A fast and fun 2D **Smoothed Particle Hydrodynamics (SPH)** fluid simulator that runs on your **GPU** using **Taichi** with the Vulkan backend. Perfect for AMD GPUs on Linux (e.g., RX 6800). Includes real‑time interaction, particle rendering, and adjustable simulation parameters.

---

## 🚀 Features
- Real‑time GPU SPH fluid simulation (25k–100k+ particles)
- Runs great on Ubuntu with AMD (Vulkan backend)
- Left‑mouse fluid stirring
- Adjustable particle count on the fly
- Pause, reset, and simple controls
- Clean, modifiable Python code

---

## 🖥️ Requirements
- **Ubuntu 22.04+** or **24.04+**
- **AMD GPU** (RX 6800 or similar)
- **Python 3.9+**
- Vulkan installed (already included on most Linux desktops)

---

## 📦 Installation
```bash
python3 -m venv ~/venvs/taichi
source ~/venvs/taichi/bin/activate
pip install --upgrade pip taichi
```

---

## ▶️ Running the Simulation
Simply run:
```bash
python main.py
```

A window will open showing the fluid block. You can interact with it using the mouse.

---

## 🎮 Controls
| Key | Action |
|-----|--------|
| **Left Mouse Drag** | Stir / push fluid |
| **Space** | Toggle pause |
| **R** | Reset fluid block |
| **+** | Add ~5000 particles |
| **-** | Remove ~5000 particles |

---

## ⚙️ Simulation Parameters
Key tunable values inside the code (`main.py`):

- `N_PARTICLES` — number of particles (25k–100k recommended)
- `H` — smoothing radius (controls neighbor influence)
- `DT` — timestep (too high → explosions)
- `SUBSTEPS` — stability multiplier
- `VISC` — viscosity
- `GAS_K` — pressure strength

You can customize these to change the fluid’s feel (thicker, splashier, denser, more stable, etc.).

---

## 📦 File Structure
```
main.py        # Full SPH simulator (GPU via Taichi Vulkan)
README.md      # You are here
```

---

## 🔧 How It Works
The simulator uses:

### 🧩 Neighbor Grid
Particles are binned into a uniform grid to find neighbors in **O(N)** instead of **O(N²)**.

### 💧 SPH Kernels (2D)
- **Poly6** for density
- **Spiky** for pressure gradient
- **Viscosity Laplacian** for smoothing

### 🧲 Forces
Each particle computes:
- Pressure force
- Viscosity force
- Gravity

### 🧱 Boundary Collisions
Simple clamped reflections with energy loss factor `BOUNCE_DAMP`.

---

## 🎨 Rendering
Particles are drawn as circles using Taichi’s built‑in UI canvas. You can later upgrade to:
- Smooth surface rendering
- Normal maps
- Colored dye advection
- Light reflections/refractions

---

## 💡 Ideas for Extensions
Here are some fun upgrades:

### 1. **Static & Dynamic Obstacles**
Add SDF collisions so water flows around shapes.

### 2. **Colored Dye Simulation**
Add a color buffer per particle and advect it.

### 3. **Screen‑Space Fluid Surface**
Turn particles into a continuous water surface (thickness map).

### 4. **Position‑Based Fluids (PBF)**
Swap to PBF for ultra‑stable near‑incompressible water.

### 5. **3D Version**
Just change vectors to 3D and update the neighbor grid.

### 6. **Video Export**
Save frames via `ti.tools.imwrite()` and export with `ffmpeg`.

---

## 🛠️ Troubleshooting
### Low FPS?
- Reduce particle count
- Use Vulkan backend explicitly: `ti.init(arch=ti.vulkan)`
- Reduce `SUBSTEPS`

### Exploding fluid?
- Lower `DT`
- Increase `SUBSTEPS`
- Raise `GAS_K`

### Particles clumping weirdly?
- Increase viscosity
- Increase smoothing radius `H`

---

## ❤️ Credits
Built entirely with **Taichi**, a high‑performance computation framework for Python. Ideal for simulation, graphics, and physics.

---
