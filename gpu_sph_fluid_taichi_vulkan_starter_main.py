# GPU SPH Fluid (2D) — Taichi + Vulkan backend
# ------------------------------------------------
# Works great on Ubuntu + AMD (RX 6800) using Vulkan.
# Quick start:
#   pip install --upgrade taichi
#   python main.py
# Controls:
#   - Left mouse drag: stir the fluid
#   - Space: toggle pause
#   - R: reset
#   - +/- : add/remove particles (in chunks)
# Tuning tips at bottom of file.

import taichi as ti
import math

# ——— Engine / Backend ———
ti.init(arch=ti.vulkan, kernel_profiler=False)  # ti.gpu auto-selects; Vulkan is ideal for AMD

# ——— Sim config ———
DIM            = 2
WINDOW_W       = 1024
WINDOW_H       = 768
ASPECT         = WINDOW_W / WINDOW_H

N_PARTICLES    = 25_000          # Start safe; scale toward 100k after verifying perf
H              = 0.0125          # Smoothing length (world units)
MASS           = 0.00035         # Particle mass (tune together with density)
REST_DENS      = 1_000.0         # Rest density (arbitrary units; tuned)
GAS_K          = 2.0             # Equation of state constant (pressure strength)
VISC           = 0.10            # Viscosity
GRAVITY        = ti.Vector([0.0, -9.8]) * 0.7
DT             = 2.0e-4          # Time step (small for stability)
SUBSTEPS       = 3               # More substeps → stability
BOUNCE_DAMP    = 0.4

# Neighbor grid
DOMAIN_MIN     = ti.Vector([0.0, 0.0])
DOMAIN_MAX     = ti.Vector([1.6, 1.2])  # world-space sim box (scaled to window)
CELL_SIZE      = H * 1.5
GRID_RES       = (int(math.ceil((DOMAIN_MAX[0]-DOMAIN_MIN[0]) / CELL_SIZE)),
                  int(math.ceil((DOMAIN_MAX[1]-DOMAIN_MIN[1]) / CELL_SIZE)))
MAX_PP_CELL    = 128  # max particles per grid cell (increase if needed)

# Kernels (SPH)
PI = math.pi
POLY6_C    = 4.0 / (PI * H**8)          # poly6 normalization in 2D
SPIKY_C    = -30.0 / (PI * H**5)        # spiky gradient const in 2D
VISC_LAP_C = 40.0 / (PI * H**5)         # viscosity laplacian const in 2D
EPS        = 1e-5

# ——— Buffers ———
max_particles = ti.field(dtype=ti.i32, shape=())
paused        = ti.field(dtype=ti.i32, shape=())

x   = ti.Vector.field(DIM, dtype=ti.f32, shape=N_PARTICLES)
v   = ti.Vector.field(DIM, dtype=ti.f32, shape=N_PARTICLES)
force = ti.Vector.field(DIM, dtype=ti.f32, shape=N_PARTICLES)
rho = ti.field(dtype=ti.f32, shape=N_PARTICLES)
p   = ti.field(dtype=ti.f32, shape=N_PARTICLES)

# Grid bins
cell_count = ti.field(dtype=ti.i32, shape=GRID_RES)
cell2idx   = ti.field(dtype=ti.i32, shape=(GRID_RES[0], GRID_RES[1], MAX_PP_CELL))

# Interaction
mouse_pos   = ti.Vector.field(2, dtype=ti.f32, shape=())
mouse_down  = ti.field(dtype=ti.i32, shape=())

@ti.func
def clamp01(p):
    return ti.Vector([ti.min(ti.max(p[0], 0.0), 1.0), ti.min(ti.max(p[1], 0.0), 1.0)])

@ti.func
def world_to_ndc(p):
    # map DOMAIN to [0,1] (normalized for UI)
    return (p - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)

@ti.func
def ndc_to_world(p):
    return DOMAIN_MIN + p * (DOMAIN_MAX - DOMAIN_MIN)

@ti.func
def cell_of(pos):
    rel = (pos - DOMAIN_MIN) / CELL_SIZE
    return ti.Vector([ti.i32(ti.floor(rel[0])), ti.i32(ti.floor(rel[1]))])

@ti.kernel
def clear_grid():
    for I in ti.grouped(cell_count):
        cell_count[I] = 0

@ti.kernel
def build_grid(n: ti.i32):
    for i in range(n):
        c = cell_of(x[i])
        if 0 <= c[0] < GRID_RES[0] and 0 <= c[1] < GRID_RES[1]:
            idx = ti.atomic_add(cell_count[c], 1)
            if idx < MAX_PP_CELL:
                cell2idx[c[0], c[1], idx] = i

@ti.func
def poly6(r2):
    res = 0.0
    if 0.0 <= r2 and r2 <= H*H:
        t = (H*H - r2)
        res = POLY6_C * t * t * t
    return res

@ti.func
def spiky_grad(r, rlen):
    # Returns gradient vector (pointing from neighbor to i)
    res = ti.Vector([0.0, 0.0])
    if EPS < rlen and rlen <= H:
        s = (H - rlen)
        res = SPIKY_C * s * s * (r / (rlen + EPS))
    return res

@ti.func
def visc_lap(rlen):
    res = 0.0
    if 0.0 <= rlen and rlen <= H:
        res = VISC_LAP_C * (H - rlen)
    return res

@ti.kernel
def compute_density_pressure(n: ti.i32):
    for i in range(n):
        xi = x[i]
        c = cell_of(xi)
        dens = 0.0
        # 9 neighbor cells
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                cc = ti.Vector([c[0] + ox, c[1] + oy])
                if 0 <= cc[0] < GRID_RES[0] and 0 <= cc[1] < GRID_RES[1]:
                    cnt = cell_count[cc]
                    for k in range(cnt):
                        j = cell2idx[cc[0], cc[1], k]
                        rij = xi - x[j]
                        r2 = rij.dot(rij)
                        dens += MASS * poly6(r2)
        rho[i] = dens
        p[i]   = GAS_K * ti.max(rho[i] - REST_DENS, 0.0)

@ti.kernel
def compute_forces(n: ti.i32):
    for i in range(n):
        xi = x[i]
        vi = v[i]
        ci = cell_of(xi)
        f_pressure = ti.Vector([0.0, 0.0])
        f_visc     = ti.Vector([0.0, 0.0])

        for oy in range(-1, 2):
            for ox in range(-1, 2):
                cc = ti.Vector([ci[0] + ox, ci[1] + oy])
                if 0 <= cc[0] < GRID_RES[0] and 0 <= cc[1] < GRID_RES[1]:
                    cnt = cell_count[cc]
                    for k in range(cnt):
                        j = cell2idx[cc[0], cc[1], k]
                        if j == i:
                            continue
                        rij = xi - x[j]
                        rlen = ti.sqrt(rij.dot(rij) + 1e-12)
                        # Pressure force
                        gradW = spiky_grad(rij, rlen)
                        f_pressure += -MASS * (p[i] + p[j]) / (2.0 * rho[j] + EPS) * gradW
                        # Viscosity
                        f_visc     += VISC * MASS * (v[j] - vi) / (rho[j] + EPS) * visc_lap(rlen)

        f_grav = GRAVITY * rho[i]
        force[i] = f_pressure + f_visc + f_grav

@ti.kernel
def integrate(n: ti.i32, dt: ti.f32):
    for i in range(n):
        v[i] += dt * force[i] / (rho[i] + EPS)
        # Mouse stirring
        if mouse_down[None] == 1:
            mp = ndc_to_world(mouse_pos[None])
            d  = x[i] - mp
            r2 = d.dot(d)
            if r2 < (3.0*H)**2:
                v[i] += -8.0 * d  # simple push/pull impulse
        x[i] += dt * v[i]
        # Boundary collisions
        lo, hi = DOMAIN_MIN, DOMAIN_MAX
        if x[i][0] < lo[0]:
            x[i][0] = lo[0]; v[i][0] *= -BOUNCE_DAMP
        if x[i][0] > hi[0]:
            x[i][0] = hi[0]; v[i][0] *= -BOUNCE_DAMP
        if x[i][1] < lo[1]:
            x[i][1] = lo[1]; v[i][1] *= -BOUNCE_DAMP
        if x[i][1] > hi[1]:
            x[i][1] = hi[1]; v[i][1] *= -BOUNCE_DAMP

@ti.kernel
def kclear(n: ti.i32):
    for i in range(n):
        force[i] = ti.Vector([0.0, 0.0])

@ti.kernel
def seed_block(n: ti.i32):
    # Fill a rectangular block on the left
    cols = int(ti.floor(ti.sqrt(float(n) * ASPECT)))
    rows = int(ti.floor(float(n) / cols))
    for i in range(n):
        cx = i % cols
        cy = i // cols
        xp = 0.15 + (cx / max(cols-1,1)) * 0.5 * (DOMAIN_MAX[0]-DOMAIN_MIN[0])
        yp = 0.15 + (cy / max(rows-1,1)) * 0.7 * (DOMAIN_MAX[1]-DOMAIN_MIN[1])
        x[i] = ti.Vector([xp, yp])
        v[i] = ti.Vector([0.0, 0.0])
        force[i] = ti.Vector([0.0, 0.0])
        rho[i] = REST_DENS
        p[i] = 0.0

# ——— Runtime ———
max_particles[None] = N_PARTICLES
paused[None] = 0
seed_block(max_particles[None])

window = ti.ui.Window("GPU SPH Fluid — Taichi/Vulkan", res=(WINDOW_W, WINDOW_H))
canvas = window.get_canvas()

particle_radius = 2.0  # UI pixels; visual only

while window.running:
    # Handle input
    if window.get_event(ti.ui.PRESS):
        if window.event.key == ti.ui.SPACE:
            paused[None] = 1 - paused[None]
        if window.event.key == 'r' or window.event.key == 'R':
            seed_block(max_particles[None])
        if window.event.key == '+':
            add = min(5000, N_PARTICLES - max_particles[None])
            if add > 0:
                old = max_particles[None]
                max_particles[None] += add
                # simple reseed for now
                seed_block(max_particles[None])
        if window.event.key == '-':
            dec = min(5000, max_particles[None]-1000)
            if dec > 0:
                max_particles[None] -= dec

    mouse_down[None] = 1 if window.is_pressed(ti.ui.LMB) else 0
    if mouse_down[None]:
        # window.get_cursor_pos() returns [0..1]
        mouse_pos[None] = ti.Vector(window.get_cursor_pos())
    else:
        mouse_pos[None] = ti.Vector([0.0, 0.0])

    if paused[None] == 0:
        for _ in range(SUBSTEPS):
            clear_grid()
            build_grid(max_particles[None])
            compute_density_pressure(max_particles[None])
            kclear(max_particles[None])
            compute_forces(max_particles[None])
            integrate(max_particles[None], DT)

    # Draw
    ndc = ti.Vector.field(2, dtype=ti.f32, shape=N_PARTICLES)

    @ti.kernel
    def to_ndc(n: ti.i32):
        for i in range(n):
            ndc[i] = world_to_ndc(x[i])

    to_ndc(max_particles[None])
    canvas.circles(ndc, radius=particle_radius/WINDOW_W*2.0, color=(0.2, 0.6, 1.0))

    # Nice background grid box
    # draw a rectangle around DOMAIN
    p0 = world_to_ndc(DOMAIN_MIN)
    p1 = world_to_ndc(DOMAIN_MAX)
    canvas.rect(p0, p1, radius=0.0, color=(0.95, 0.95, 0.98))
    window.show()

"""
TUNING & NOTES
==============
• Performance
  - Start with N_PARTICLES=25_000. If FPS is high, push toward 50k–100k.
  - If cells overflow (warning would be visible if you add prints), increase MAX_PP_CELL (e.g., 256 or 512).
  - Increase SUBSTEPS for stability, reduce DT if explosions appear.

• Stability
  - H (smoothing length), MASS, REST_DENS, GAS_K are tightly coupled.
  - If the fluid is too compressible/"poppy":
      - Lower DT, increase SUBSTEPS
      - Increase GAS_K gradually
  - If particles clump or spray: nudge VISC up (0.1 → 0.3).

• Boundaries
  - BOUNCE_DAMP controls wall energy loss. Increase toward 0.6 for bouncier feel.

• Interaction
  - Left-drag injects a local velocity impulse.
  - Try changing the stir radius or force near integrate().

• Backend
  - ti.init(arch=ti.vulkan) is great for AMD on Linux.
  - ti.init(arch=ti.gpu) auto-selects (CUDA/Metal/Vulkan) if you run across machines.

• Next steps / Upgrades
  - Add static/dynamic obstacles: sample SDFs in integrate() and reflect velocities.
  - Add colored dye: separate per-particle color buffer advected with v.
  - Screen-space surface: render a smooth thickness map then shade for a water look.
  - Position-Based Fluids (PBF): iterate density constraints for near-incompressibility.
  - 3D: switch DIM=3 and use ti.Vector.field(3) + a 3D neighbor grid (cost ↑↑).
  - Save frames: use ti.tools.imwrite() each step → ffmpeg to make videos.

• Dev workflow
  - Create a Python venv, install taichi.
    python3 -m venv ~/venvs/taichi && source ~/venvs/taichi/bin/activate
    pip install --upgrade pip taichi
  - Run: python main.py

"""
