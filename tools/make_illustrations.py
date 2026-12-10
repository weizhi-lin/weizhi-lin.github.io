#!/usr/bin/env python3
"""Generate the site's conceptual SVG illustrations in the site palette.

These are *schematic* drawings (no research data, no results). They are meant
to communicate the research identity and can be replaced at any time with
real figures.

Usage:  python3 tools/make_illustrations.py
Writes: assets/img/illustrations/*.svg
Requires: numpy
"""
import math
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "img", "illustrations")

# Site palette (burgundy & mist). The old role names are kept so the drawing code
# is unchanged; each now points at the palette colour for that role.
BURGUNDY = "#351018"    # primary text / emphasis
WINE = "#6D1E21"        # main contribution
DUSTY_ROSE = "#A65D63"  # human interaction
SOFT_ROSE = "#D4A0A2"   # secondary emphasis
DEEP_SLATE = "#526B7C"  # modeling / inference
MIST = "#90A1B2"        # geometry / sensing
PALE_BLUE = "#C2CFD8"   # supporting structure
CREAM = "#E1D5C5"       # context / background

SLATE = DEEP_SLATE      # models, reference objects, axes marks
BLUE = MIST             # geometry, related cases
TEAL = "#A7B8C5"        # supporting fills (pale blue, one step darker for visibility)
CORAL = WINE            # target / main contribution
ORANGE = DUSTY_ROSE     # secondary emphasis (change point, tangent plane)
PURPLE = SOFT_ROSE
GRAY = "#9A9192"
INK = BURGUNDY


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def rgb2hex(c):
    c = np.clip(np.round(c), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def mix(a, b, t):
    return rgb2hex(hex2rgb(a) * (1 - t) + hex2rgb(b) * t)


def shade(base, k):
    """k in [0,1]: 0 = darkest, 1 = lightest."""
    c = hex2rgb(base)
    dark = c * 0.70 + hex2rgb(INK) * 0.06
    light = c * 0.55 + 255 * 0.45
    return rgb2hex(dark * (1 - k) + light * k)


def f(x):
    return f"{x:.1f}"


# --------------------------------------------------------------------------
# Freeform surface model: shared mean shape + object-specific deformation
# --------------------------------------------------------------------------
NU, NV = 22, 13          # mesh resolution (azimuth, polar)
PU, PV = 6, 3            # patch layout (azimuth sectors, polar bands)


def surface(coef, u, v):
    a1, a2, a3, ph, sx, sy, sz = coef[:7]
    bend = coef[7] if len(coef) > 7 else 0.35
    r = (1.0
         + a1 * np.cos(2 * u) * np.sin(v) ** 2
         + a2 * np.cos(v)
         + a3 * np.sin(3 * u + ph) * np.sin(v) ** 3
         + 0.05 * np.cos(4 * v))
    x = sx * r * np.sin(v) * np.cos(u)
    y = sy * r * np.sin(v) * np.sin(u)
    z = sz * r * np.cos(v)
    # bend the body along x so objects look like freeform shells, not ellipsoids
    z = z - bend * (x ** 2) + 0.12 * bend * np.sin(2.5 * y)
    y = y + 0.10 * np.sin(2.2 * x + ph)
    return np.stack([x, y, z], -1)


def rot(ax, ay, az):
    cx, sx_ = math.cos(ax), math.sin(ax)
    cy, sy_ = math.cos(ay), math.sin(ay)
    cz, sz_ = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]])
    Ry = np.array([[cy, 0, sy_], [0, 1, 0], [-sy_, 0, cy]])
    Rz = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def patch_id(i, j):
    # slightly staggered sectors so patches do not look like a plain grid
    band = min(PV - 1, j * PV // NV)
    shift = band  # stagger per band
    sector = ((i + shift) * PU // NU) % PU
    return band * PU + sector


def render_object(coef, cx, cy, scale, R, fill_fn, boundary_color,
                  boundary_w=1.0, mesh_stroke="rgba(31,42,55,0.16)",
                  explode=0.0):
    """Return SVG elements for a shaded quad mesh with patch boundaries."""
    us = np.linspace(0, 2 * np.pi, NU + 1)
    vs = np.linspace(0.0, np.pi, NV + 1)
    U, V = np.meshgrid(us, vs, indexing="ij")
    P = surface(coef, U, V)
    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)

    # patch centroid directions for the exploded view
    pid = np.array([[patch_id(i, j) for j in range(NV)] for i in range(NU)])
    offsets = {}
    if explode:
        for p in np.unique(pid):
            idx = np.argwhere(pid == p)
            cen = np.mean([P[i:i + 2, j:j + 2].reshape(-1, 3).mean(0) for i, j in idx], 0)
            offsets[p] = explode * cen / (np.linalg.norm(cen) + 1e-9)

    faces = []
    for i in range(NU):
        for j in range(NV):
            p = pid[i, j]
            q = np.array([P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]])
            if explode:
                q = q + offsets[p]
            qr = q @ R.T
            n = np.cross(qr[1] - qr[0], qr[3] - qr[0])
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if n[2] <= 0:      # back-face culling (viewer looks down -z)
                continue
            lam = max(0.0, float(n @ light))
            spec = max(0.0, float(n @ (light + np.array([0, 0, 1])) / np.linalg.norm(light + np.array([0, 0, 1])))) ** 24
            depth = qr[:, 2].mean()
            # boundary edges: (edge index, neighbour patch)
            nb = [pid[i, j - 1] if j > 0 else p,          # edge 0: v-low   (q0-q1)
                  pid[(i + 1) % NU, j],                    # edge 1: u-high  (q1-q2)
                  pid[i, j + 1] if j < NV - 1 else p,      # edge 2: v-high  (q2-q3)
                  pid[(i - 1) % NU, j]]                    # edge 3: u-low   (q3-q0)
            faces.append((depth, qr, lam, spec, p, nb))
    faces.sort(key=lambda t: t[0])

    out = []
    for depth, qr, lam, spec, p, nb in faces:
        pts = [(cx + scale * a[0], cy - scale * a[1]) for a in qr]
        k = min(1.0, 0.30 + 0.70 * lam + 0.30 * spec)
        color = fill_fn(p, k)
        d = "M" + " L".join(f"{f(x)},{f(y)}" for x, y in pts) + "Z"
        out.append(f'<path d="{d}" fill="{color}" stroke="{mesh_stroke}" stroke-width="0.35"/>')
        for e in range(4):
            if nb[e] != p:
                a, b = pts[e], pts[(e + 1) % 4]
                out.append(f'<line x1="{f(a[0])}" y1="{f(a[1])}" x2="{f(b[0])}" y2="{f(b[1])}" '
                           f'stroke="{boundary_color}" stroke-width="{boundary_w}" stroke-linecap="round"/>')
    return out


MEAN = np.array([0.18, 0.10, 0.08, 0.0, 1.10, 0.72, 0.58, 0.38])
OBJECTS = [
    MEAN + np.array([0.08, -0.05, 0.03, 0.6, 0.06, -0.04, 0.05, 0.10]),
    MEAN + np.array([-0.07, 0.06, -0.02, 1.4, -0.05, 0.08, -0.04, -0.12]),
    MEAN + np.array([0.02, 0.08, 0.05, 2.3, 0.08, 0.04, 0.06, 0.06]),   # target
    MEAN + np.array([0.11, -0.02, -0.05, 3.1, -0.02, 0.07, -0.06, 0.18]),
    MEAN + np.array([-0.04, -0.07, 0.07, 4.0, 0.04, -0.06, 0.02, -0.06]),
]
TARGET = 2
TARGET_COLORS = [TEAL, BLUE, DUSTY_ROSE, TEAL, TEAL, BLUE, SOFT_ROSE, TEAL, BLUE]


def gray_fill(p, k):
    return shade(mix(BLUE, SLATE, 0.35), k)


def target_fill(p, k):
    return shade(TARGET_COLORS[(p * 4 + p // PU) % len(TARGET_COLORS)], k)


def svg_doc(w, h, body, title, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="t d">\n<title id="t">{title}</title>\n'
            f'<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")


# --------------------------------------------------------------------------
# Hero: heterogeneous objects -> patch representation -> shape manifold
# --------------------------------------------------------------------------
def manifold_xy(s, t):
    """Shape-space sheet. s,t in [-1,1] -> screen coordinates."""
    W, H0, Y0 = 840, 200, 455
    x = 480 + s * W / 2 * (1 + 0.08 * t)
    z = -0.55 * s ** 2 + 0.30 * t ** 2 + 0.12 * s * t    # saddle-like curvature
    y = Y0 + t * H0 / 2 - z * 80
    return x, y


def hero():
    w, h = 960, 600
    body = ['<defs>'
            '<linearGradient id="mf" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{BLUE}" stop-opacity="0.16"/>'
            f'<stop offset="1" stop-color="{TEAL}" stop-opacity="0.05"/></linearGradient>'
            f'<radialGradient id="halo"><stop offset="0" stop-color="{SOFT_ROSE}" stop-opacity="0.45"/>'
            f'<stop offset="1" stop-color="{SOFT_ROSE}" stop-opacity="0"/></radialGradient>'
            '</defs>']

    # ---- manifold sheet
    N = 24
    ss = np.linspace(-1, 1, N + 1)
    outline = [manifold_xy(s, -1) for s in ss] + [manifold_xy(1, t) for t in ss] + \
              [manifold_xy(s, 1) for s in ss[::-1]] + [manifold_xy(-1, t) for t in ss[::-1]]
    body.append('<path d="M' + " L".join(f"{f(x)},{f(y)}" for x, y in outline) +
                f'Z" fill="url(#mf)" stroke="{SLATE}" stroke-opacity="0.45" stroke-width="1"/>')
    for k in np.linspace(-1, 1, 11)[1:-1]:
        a = [manifold_xy(s, k) for s in np.linspace(-1, 1, 60)]
        b = [manifold_xy(k, t) for t in np.linspace(-1, 1, 40)]
        for line in (a, b):
            body.append('<polyline points="' + " ".join(f"{f(x)},{f(y)}" for x, y in line) +
                        f'" fill="none" stroke="{SLATE}" stroke-opacity="0.22" stroke-width="0.8"/>')

    # ---- objects on an arc above the sheet
    pos_obj = [(118, 190), (285, 110), (480, 150), (675, 110), (845, 190)]
    pos_mf = [(-0.70, 0.10), (-0.36, -0.42), (0.14, 0.22), (0.42, -0.40), (0.72, 0.18)]
    mean_st = (-0.10, -0.08)
    sizes = [64, 60, 90, 60, 64]

    # connectors (drawn first, under objects)
    for (ox, oy), (s, t), sz, i in zip(pos_obj, pos_mf, sizes, range(5)):
        mx, my = manifold_xy(s, t)
        col = CORAL if i == TARGET else SLATE
        op = 0.75 if i == TARGET else 0.45
        body.append(f'<line x1="{f(ox)}" y1="{f(oy + sz * 0.8)}" x2="{f(mx)}" y2="{f(my)}" '
                    f'stroke="{col}" stroke-opacity="{op}" stroke-width="1.1" stroke-dasharray="3 5"/>')

    # shared structure: links from the target to related objects
    tx, ty = manifold_xy(*pos_mf[TARGET])
    for i, (s, t) in enumerate(pos_mf):
        if i == TARGET:
            continue
        x, y = manifold_xy(s, t)
        body.append(f'<line x1="{f(tx)}" y1="{f(ty)}" x2="{f(x)}" y2="{f(y)}" stroke="{TEAL}" '
                    f'stroke-width="1.4" stroke-opacity="0.8"/>')

    # geodesic from population mean to target (individual deviation)
    mx0, my0 = manifold_xy(*mean_st)
    geo = [manifold_xy(mean_st[0] + (pos_mf[TARGET][0] - mean_st[0]) * a,
                       mean_st[1] + (pos_mf[TARGET][1] - mean_st[1]) * a) for a in np.linspace(0, 1, 30)]
    body.append('<polyline points="' + " ".join(f"{f(x)},{f(y)}" for x, y in geo) +
                f'" fill="none" stroke="{CORAL}" stroke-width="2.2" stroke-linecap="round"/>')

    # tangent plane at target
    tp = [(tx - 52, ty - 4), (tx + 34, ty - 20), (tx + 56, ty + 8), (tx - 30, ty + 24)]
    body.append('<path d="M' + " L".join(f"{f(x)},{f(y)}" for x, y in tp) +
                f'Z" fill="{ORANGE}" fill-opacity="0.16" stroke="{ORANGE}" stroke-width="1" stroke-opacity="0.9"/>')

    # points
    for i, (s, t) in enumerate(pos_mf):
        x, y = manifold_xy(s, t)
        if i == TARGET:
            body.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="22" fill="url(#halo)"/>')
            body.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="7" fill="{CORAL}" stroke="#fff" stroke-width="2"/>')
        else:
            body.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="5.5" fill="{mix(BLUE, SLATE, 0.4)}" stroke="#fff" stroke-width="1.6"/>')
    body.append(f'<circle cx="{f(mx0)}" cy="{f(my0)}" r="5.5" fill="#fff" stroke="{INK}" stroke-width="1.8"/>')
    body.append(f'<circle cx="{f(mx0)}" cy="{f(my0)}" r="1.8" fill="{INK}"/>')

    # objects
    rots = [rot(-0.75, 0.30, 0.5), rot(-0.65, -0.25, -0.4), rot(-0.80, 0.15, 0.25),
            rot(-0.70, 0.35, 0.9), rot(-0.75, -0.30, -0.6)]
    for i, (coef, (ox, oy), sz, R) in enumerate(zip(OBJECTS, pos_obj, sizes, rots)):
        if i == TARGET:
            body += render_object(coef, ox, oy, sz, R, target_fill, "#ffffff", 1.5,
                                  mesh_stroke="rgba(31,42,55,0.14)", explode=0.10)
        else:
            body += render_object(coef, ox, oy, sz, R, gray_fill, "#3F5363", 0.9)

    return svg_doc(w, h, body,
                   "Conceptual schematic: from heterogeneous 3D objects to individualized modeling",
                   "Five related but heterogeneous freeform surface meshes, each decomposed into "
                   "patches. One target object is highlighted in teal, coral and orange with its "
                   "patches slightly separated. Below, a curved shape-space manifold shows each "
                   "object as a point; the target is linked to related objects (shared structure) "
                   "and to the population mean by a geodesic (individual deviation).")


# --------------------------------------------------------------------------
# Theme 1: geometric representation & spatial modeling
# --------------------------------------------------------------------------
# Generic parametric surfaces for Theme 1 (engineered / freeform shapes, not anatomy)
def grid_surface(kind, nu, nv):
    if kind == "box":       # superellipsoid: a rounded block with a domed top
        u = np.linspace(-np.pi, np.pi, nu + 1)
        v = np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
        U, V = np.meshgrid(u, v, indexing="ij")
        e = 0.28
        sp = lambda t: np.sign(t) * np.abs(t) ** e
        x = 1.15 * sp(np.cos(V)) * sp(np.cos(U))
        y = 0.95 * sp(np.cos(V)) * sp(np.sin(U))
        z = 0.62 * sp(np.sin(V))
        z = z + 0.38 * np.clip(np.sin(V), 0, None) * np.exp(-(x ** 2 + y ** 2) / 0.45)
        return np.stack([x, y, z], -1), True
    if kind == "torus":     # wavy ring (bracket / gasket-like part)
        u = np.linspace(0, 2 * np.pi, nu + 1)
        v = np.linspace(0, 2 * np.pi, nv + 1)
        U, V = np.meshgrid(u, v, indexing="ij")
        Rm = 1.0 + 0.10 * np.cos(3 * U)
        r = 0.38 + 0.06 * np.sin(2 * U)
        x = (Rm + r * np.cos(V)) * np.cos(U)
        y = (Rm + r * np.cos(V)) * np.sin(U)
        z = r * np.sin(V) + 0.12 * np.sin(2 * U)
        return np.stack([x, y, z], -1), True
    if kind == "sheet":     # freeform open surface (blade / panel)
        u = np.linspace(-1, 1, nu + 1)
        v = np.linspace(-1, 1, nv + 1)
        U, V = np.meshgrid(u, v, indexing="ij")
        x = 1.35 * U
        y = 0.75 * V + 0.12 * np.sin(2.2 * U)
        z = 0.30 * np.sin(2.4 * U + 0.6) * np.cos(1.3 * V) + 0.22 * V ** 2 - 0.15 * U * V
        return np.stack([x, y, z], -1), False
    raise ValueError(kind)


def render_grid(P, closed, cx, cy, scale, R, fill_fn, mesh_stroke="rgba(53,16,24,0.12)"):
    """Shaded quad mesh from a (nu+1, nv+1, 3) grid. fill_fn(i, j, k) -> colour."""
    light = np.array([-0.45, -0.55, 0.70]); light /= np.linalg.norm(light)
    h = (light + np.array([0, 0, 1])); h /= np.linalg.norm(h)
    nu, nv = P.shape[0] - 1, P.shape[1] - 1
    faces = []
    for i in range(nu):
        for j in range(nv):
            q = np.array([P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]]) @ R.T
            n = np.cross(q[1] - q[0], q[3] - q[0]); nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if n[2] <= 0:
                if closed:
                    continue
                n = -n          # open sheet: show both sides
            lam = max(0.0, float(n @ light)); spec = max(0.0, float(n @ h)) ** 24
            faces.append((q[:, 2].mean(), q, min(1.0, 0.32 + 0.68 * lam + 0.3 * spec), i, j))
    faces.sort(key=lambda t: t[0])
    out = []
    for _, q, k, i, j in faces:
        d = "M" + " L".join(f"{f(cx + scale * a[0])},{f(cy - scale * a[1])}" for a in q) + "Z"
        out.append(f'<path d="{d}" fill="{fill_fn(i, j, k)}" stroke="{mesh_stroke}" stroke-width="0.3"/>')
    return out


def theme_geometry():
    """Heterogeneous shapes -> patch primitives in a shared space -> deviation functions."""
    w, h = 480, 300
    rng = np.random.default_rng(7)
    body = [f'<rect width="{w}" height="{h}" fill="#fff"/>']
    base = mix(PALE_BLUE, "#ffffff", 0.15)

    def patchy(patches, col):
        def fn(i, j, k):
            return shade(col if (i // 4, j // 3) in patches else base, k)
        return fn

    # 1. heterogeneous objects, each decomposed into surface patches
    P, c = grid_surface("box", 32, 18)
    body += render_grid(P, c, 70, 62, 34, rot(-1.0, 0.0, 0.6), patchy({(1, 3), (3, 2), (6, 2), (5, 4)}, mix(MIST, DEEP_SLATE, 0.45)))
    P, c = grid_surface("torus", 40, 14)
    body += render_grid(P, c, 62, 150, 33, rot(-1.05, 0.15, 0.3), patchy({(1, 1), (4, 2), (7, 0), (9, 3)}, mix(MIST, DEEP_SLATE, 0.45)))
    P, c = grid_surface("sheet", 24, 14)
    body += render_grid(P, c, 70, 238, 38, rot(-0.95, 0.25, -0.35), patchy({(1, 1), (3, 2), (5, 3)}, mix(MIST, DEEP_SLATE, 0.45)))
    body.append(f'<text x="70" y="292" font-family="sans-serif" font-size="15" fill="{DEEP_SLATE}" '
                f'text-anchor="middle">&#8943; &#8734;</text>')

    # arrow: objects -> primitive space
    body.append(f'<path d="M136,150 h22 v-9 l16,15 l-16,15 v-9 h-22z" fill="{DUSTY_ROSE}" opacity="0.85"/>')

    # 2. shared primitive space: clusters of patch primitives
    clusters = [((222, 92), DEEP_SLATE, 26, 19), ((286, 100), WINE, 24, 20),
                ((222, 196), MIST, 25, 21), ((288, 206), SOFT_ROSE, 23, 19)]
    pts_of = []
    for (mx, my), col, rx, ry in clusters:
        body.append(f'<ellipse cx="{mx}" cy="{my}" rx="{rx + 6}" ry="{ry + 6}" fill="none" '
                    f'stroke="{col}" stroke-width="1.3"/>')
        pts = rng.normal(0, 1, (34, 2)) * [rx * 0.42, ry * 0.42] + [mx, my]
        pts_of.append(pts)
        for x, y in pts:
            body.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="1.9" fill="{col}" fill-opacity="0.85"/>')
    # highlighted primitives (main contribution)
    hi = [(clusters[2][0][0] + 4, clusters[2][0][1] - 2), (clusters[3][0][0] - 2, clusters[3][0][1] + 4)]
    for x, y in hi:
        body.append(f'<circle cx="{x}" cy="{y}" r="4.6" fill="{WINE}" stroke="#fff" stroke-width="1.4"/>')

    # small extracted patches mapped to their primitive
    def tiny_patch(cx, cy, seed):
        r2 = np.random.default_rng(seed)
        a, b2 = r2.uniform(-0.5, 0.5, 2)
        u = np.linspace(-1, 1, 9); U, V = np.meshgrid(u, u, indexing="ij")
        Z = 0.35 * np.sin(1.8 * U + a) * np.cos(1.5 * V + b2) + 0.2 * U * V
        Pp = np.stack([U, V, Z], -1)
        return render_grid(Pp, False, cx, cy, 11, rot(-1.0, 0.3, 0.5),
                           lambda i, j, k: shade(mix(PALE_BLUE, DEEP_SLATE, 0.35), k), "rgba(53,16,24,0.18)")
    body += tiny_patch(196, 262, 3)
    body.append(f'<path d="M205,252 L{hi[0][0] - 3},{hi[0][1] + 6}" stroke="{BURGUNDY}" stroke-width="1" '
                f'stroke-dasharray="3 3" fill="none"/>')
    body += tiny_patch(318, 155, 5)
    body.append(f'<path d="M314,167 L{hi[1][0] + 4},{hi[1][1] - 6}" stroke="{BURGUNDY}" stroke-width="1" '
                f'stroke-dasharray="3 3" fill="none"/>')

    # encode / decode arrows
    body.append(f'<path d="M336,142 h24 v-6 l12,9 l-12,9 v-6 h-24z" fill="{DUSTY_ROSE}" opacity="0.85"/>'
                f'<path d="M372,170 h-24 v-6 l-12,9 l12,9 v-6 h24z" fill="{DUSTY_ROSE}" opacity="0.85"/>')

    # 3. deviation functions on patches (diverging slate - white - rose)
    def deviation_plot(ox, oy, seed, sc=30):
        r2 = np.random.default_rng(seed)
        u = np.linspace(-1, 1, 21); U, V = np.meshgrid(u, u, indexing="ij")
        Z = np.zeros_like(U)
        for _ in range(4):
            cxx, cyy = r2.uniform(-0.7, 0.7, 2); amp = r2.choice([-1, 1]) * r2.uniform(0.5, 1.0)
            Z += amp * np.exp(-((U - cxx) ** 2 + (V - cyy) ** 2) / 0.18)
        Z /= np.abs(Z).max()
        Pd = np.stack([U, V, 0.75 * Z], -1)
        def col(i, j, k):
            z = Z[i:i + 2, j:j + 2].mean()
            c0 = mix("#ffffff", DUSTY_ROSE, min(1, z * 1.1)) if z > 0 else mix("#ffffff", DEEP_SLATE, min(1, -z * 1.1))
            return mix(c0, BURGUNDY, (1 - k) * 0.10)
        out = render_grid(Pd, False, ox, oy, sc, rot(-0.95, 0.0, 0.62), col, "rgba(53,16,24,0.10)")
        out.append(f'<rect x="{ox + sc * 1.55}" y="{oy - 26}" width="5" height="52" rx="2.5" fill="url(#cbv)"/>')
        return out
    body += deviation_plot(412, 84, 2)
    body += deviation_plot(412, 220, 9)
    body.append(f'<path d="M{hi[1][0] + 5},{hi[1][1]} C 350,215 365,228 382,224" stroke="{BURGUNDY}" '
                f'stroke-width="1" stroke-dasharray="3 3" fill="none"/>')
    body.append(f'<path d="M{clusters[1][0][0] + 12},{clusters[1][0][1] - 14} C 330,70 360,80 382,82" stroke="{BURGUNDY}" '
                f'stroke-width="1" stroke-dasharray="3 3" fill="none"/>')
    body.append(f'<circle cx="{clusters[1][0][0] + 12}" cy="{clusters[1][0][1] - 14}" r="4.6" fill="{WINE}" stroke="#fff" stroke-width="1.4"/>')
    body.insert(0, f'<defs><linearGradient id="cbv" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="{DEEP_SLATE}"/>'
                   f'<stop offset=".5" stop-color="#fff"/><stop offset="1" stop-color="{DUSTY_ROSE}"/>'
                   '</linearGradient></defs>')
    return svg_doc(w, h, body, "From heterogeneous shapes to patch primitives and deviation functions",
                   "Three different parametric objects (a rounded block, a wavy ring and a freeform sheet), "
                   "each decomposed into surface patches; the patches form clusters of primitives in a "
                   "shared space, and selected primitives are linked to deviation functions defined on the patch.")


# --------------------------------------------------------------------------
# Theme 2: small-sample learning & individualized inference
# --------------------------------------------------------------------------
def theme_individual():
    w, h = 480, 300
    x0, x1, y0, y1 = 48, 448, 40, 250
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 120)

    def X(v):
        return x0 + v * (x1 - x0)

    def Y(v):
        return y1 - v * (y1 - y0)

    mean = 0.22 + 0.40 * t + 0.07 * np.sin(2 * np.pi * t)
    body = [f'<rect width="{w}" height="{h}" fill="#fff"/>',
            f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>',
            f'<line x1="{x0}" y1="{y0 - 10}" x2="{x0}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>']
    # related individuals
    for k in range(7):
        c = rng.normal(0, 0.045, 3)
        curve = mean + c[0] + c[1] * t + c[2] * np.sin(3 * np.pi * t + k)
        body.append('<polyline points="' + " ".join(f"{f(X(a))},{f(Y(b))}" for a, b in zip(t, curve)) +
                    f'" fill="none" stroke="{BLUE}" stroke-opacity="0.45" stroke-width="1.2"/>')
    body.append('<polyline points="' + " ".join(f"{f(X(a))},{f(Y(b))}" for a, b in zip(t, mean)) +
                f'" fill="none" stroke="{SLATE}" stroke-width="2.4"/>')
    # target: partial observations + individualized prediction with band
    target = mean + 0.10 + 0.08 * np.sin(2.4 * np.pi * t + 0.6) * t
    cut = 0.42
    m = t >= cut
    band = 0.025 + 0.12 * (t[m] - cut)
    upper = [f"{f(X(a))},{f(Y(b))}" for a, b in zip(t[m], target[m] + band)]
    lower = [f"{f(X(a))},{f(Y(b))}" for a, b in zip(t[m][::-1], (target[m] - band)[::-1])]
    body.append('<path d="M' + " L".join(upper + lower) + f'Z" fill="{TEAL}" fill-opacity="0.45"/>')
    body.append('<polyline points="' + " ".join(f"{f(X(a))},{f(Y(b))}" for a, b in zip(t[m], target[m])) +
                f'" fill="none" stroke="{CORAL}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    obs_t = np.sort(rng.uniform(0.02, cut, 14))
    obs = np.interp(obs_t, t, target) + rng.normal(0, 0.014, obs_t.size)
    for a, b in zip(obs_t, obs):
        body.append(f'<circle cx="{f(X(a))}" cy="{f(Y(b))}" r="3.6" fill="{CORAL}"/>')
    body.append(f'<line x1="{f(X(cut))}" y1="{y0 - 10}" x2="{f(X(cut))}" y2="{y1}" stroke="{ORANGE}" '
                f'stroke-width="1.4" stroke-dasharray="3 4"/>')
    return svg_doc(w, h, body, "Individualized prediction from shared structure",
                   "Thin curves from related individuals and their shared mean; a target individual "
                   "with a few early observations and an individualized forecast with an uncertainty band.")


# --------------------------------------------------------------------------
# Theme 3: statistical process monitoring & quality control
# --------------------------------------------------------------------------
def theme_monitoring():
    w, h = 480, 300
    x0, x1, y0, y1 = 48, 448, 40, 250
    rng = np.random.default_rng(3)
    n = 34
    shift = 23
    vals = np.clip(rng.normal(0.36, 0.11, n), 0.08, 0.68)
    vals[shift:] += np.linspace(0.25, 0.55, n - shift) + np.abs(rng.normal(0, 0.08, n - shift))
    ucl = 0.78

    def X(i):
        return x0 + 10 + i * (x1 - x0 - 20) / (n - 1)

    def Y(v):
        return y1 - v / 1.3 * (y1 - y0)

    body = [f'<rect width="{w}" height="{h}" fill="#fff"/>',
            f'<rect x="{x0}" y="{f(Y(ucl))}" width="{x1 - x0}" height="{f(y1 - Y(ucl))}" fill="{TEAL}" fill-opacity="0.25"/>',
            f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>',
            f'<line x1="{x0}" y1="{y0 - 10}" x2="{x0}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>',
            f'<line x1="{x0}" y1="{f(Y(ucl))}" x2="{x1}" y2="{f(Y(ucl))}" stroke="{CORAL}" stroke-width="1.4" stroke-dasharray="7 5"/>',
            f'<line x1="{f(X(shift - 0.5))}" y1="{y0 - 10}" x2="{f(X(shift - 0.5))}" y2="{y1}" stroke="{ORANGE}" stroke-width="1.4" stroke-dasharray="3 4"/>']
    body.append('<polyline points="' + " ".join(f"{f(X(i))},{f(Y(v))}" for i, v in enumerate(vals)) +
                f'" fill="none" stroke="{SLATE}" stroke-opacity="0.55" stroke-width="1.2"/>')
    for i, v in enumerate(vals):
        if v > ucl:
            body.append(f'<circle cx="{f(X(i))}" cy="{f(Y(v))}" r="4.4" fill="{CORAL}" stroke="#fff" stroke-width="1.2"/>')
        else:
            body.append(f'<circle cx="{f(X(i))}" cy="{f(Y(v))}" r="3.6" fill="{SLATE}" stroke="#fff" stroke-width="1"/>')
    # small profile glyphs: in-control vs shifted functional profile
    for gx, col, amp in ((92, BLUE, 0.0), (330, CORAL, 1.0)):
        tt = np.linspace(0, 1, 40)
        prof = np.sin(2 * np.pi * tt) * 0.5 + amp * 0.6 * np.exp(-((tt - 0.65) / 0.08) ** 2)
        body.append(f'<rect x="{gx - 6}" y="16" width="92" height="44" rx="6" fill="#fff" stroke="{GRAY}" stroke-opacity="0.5"/>')
        body.append('<polyline points="' + " ".join(f"{f(gx + a * 80)},{f(38 - b * 14)}" for a, b in zip(tt, prof)) +
                    f'" fill="none" stroke="{col}" stroke-width="1.6"/>')
    return svg_doc(w, h, body, "Monitoring statistic with a detected process change",
                   "A control chart: in-control points in slate inside a pale-blue band, a dashed control "
                   "limit, a change point marked in rose, and out-of-control points in wine red. Two "
                   "small inset profiles contrast an in-control and a shifted functional profile.")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("hero-shape-manifold", hero), ("theme-geometry", theme_geometry),
                     ("theme-individualized", theme_individual), ("theme-monitoring", theme_monitoring)]:
        path = os.path.join(OUT, name + ".svg")
        with open(path, "w") as fh:
            fh.write(fn())
        print(f"{path}: {os.path.getsize(path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
