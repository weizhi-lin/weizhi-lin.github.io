"""Homepage hero and Theme 1 illustrations.

Hero: a large translucent parametric surface (the latent space) surrounded by small renders of
heterogeneous data, grouped by modality: geometric data on the left (hippocampus mesh, dental
point cloud, surgical guide), functional data on the right (biosensing signals, functional curves,
spatial field) and fields on geometry along the bottom (fMRI-like map on a brain, deviation map,
coloured terrain).
Theme 1: heterogeneous 3D objects -> surface patches -> latent shape manifold.

Writes assets/img/illustrations/hero-shape-manifold.svg and theme-geometry.svg (vector layout
with embedded WebP renders).
Needs numpy, Pillow, scipy and scikit-image:  pip install numpy pillow scipy scikit-image
Run from the repository root:  python3 tools/make_theme_geometry.py [hero|theme]

All shapes are simple procedural stand-ins (signed-distance models and parametric surfaces), not
scanned or measured data.
"""
import base64
import io
import math
import os

import numpy as np
from PIL import Image
from skimage.measure import marching_cubes

DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "img", "illustrations")

BURGUNDY, WINE, DUSTY_ROSE, SOFT_ROSE = "#351018", "#6D1E21", "#A65D63", "#D4A0A2"
DEEP_SLATE, MIST, PALE_BLUE, CREAM = "#526B7C", "#90A1B2", "#C2CFD8", "#E1D5C5"
CLUSTER = [DEEP_SLATE, WINE, MIST, SOFT_ROSE]     # one colour per primitive cluster
SS = 3                                             # supersampling for the renders


def rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


# ---------------------------------------------------------------------------
# Signed-distance models
# ---------------------------------------------------------------------------
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def ellipsoid(X, Y, Z, c, r):
    q = np.sqrt(((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2)
    return (q - 1) * min(r)


def capsule(X, Y, Z, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    ba = b - a
    P = np.stack([X - a[0], Y - a[1], Z - a[2]], -1)
    t = np.clip((P @ ba) / (ba @ ba), 0, 1)
    d = np.linalg.norm(P - t[..., None] * ba, axis=-1)
    return d - (ra + (rb - ra) * t)


def bunny(X, Y, Z):
    d = ellipsoid(X, Y, Z, (-0.15, 0, -0.05), (0.95, 0.68, 0.70))                     # body
    d = smin(d, ellipsoid(X, Y, Z, (0.78, 0, 0.42), (0.42, 0.38, 0.38)), 0.22)       # head
    d = smin(d, ellipsoid(X, Y, Z, (1.12, 0, 0.30), (0.16, 0.16, 0.14)), 0.12)       # muzzle
    for s in (-1, 1):
        d = smin(d, capsule(X, Y, Z, (0.70, 0.14 * s, 0.70), (0.22, 0.34 * s, 1.50), 0.17, 0.13), 0.12)  # ears
        d = smin(d, ellipsoid(X, Y, Z, (0.50, 0.30 * s, -0.58), (0.30, 0.15, 0.13)), 0.18)               # front paws
        d = smin(d, ellipsoid(X, Y, Z, (-0.45, 0.48 * s, -0.55), (0.48, 0.20, 0.22)), 0.15)              # haunches
    d = smin(d, ellipsoid(X, Y, Z, (-1.08, 0, 0.12), (0.20, 0.20, 0.20)), 0.10)      # tail
    return d


def tooth(X, Y, Z):
    e = 4.0   # rounded-box crown (superellipsoid)
    q = (np.abs(X / 0.95) ** e + np.abs(Y / 0.85) ** e + np.abs((Z - 0.25) / 0.55) ** e) ** (1 / e)
    d = (q - 1) * 0.55
    for cx in (-0.42, 0.42):
        for cy in (-0.36, 0.36):
            d = smin(d, ellipsoid(X, Y, Z, (cx, cy, 0.72), (0.36, 0.34, 0.26)), 0.16)   # cusps
    d = np.maximum(d, -ellipsoid(X, Y, Z, (0, 0, 0.98), (0.75, 0.12, 0.22)))           # central fissure
    for cx, tip in ((-0.48, -0.62), (0.48, 0.62)):
        d = smin(d, capsule(X, Y, Z, (cx, 0, -0.10), (tip, 0, -1.55), 0.36, 0.10), 0.22)  # roots
    return d


def gear(X, Y, Z):
    r = np.sqrt(X ** 2 + Y ** 2)
    th = np.arctan2(Y, X)
    teeth = 14
    prof = 0.88 + 0.15 * np.tanh(2.6 * np.cos(teeth * th))
    d = np.maximum(r - prof, np.abs(Z) - 0.20)                     # toothed disc
    hub = np.maximum(r - 0.42, np.abs(Z - 0.12) - 0.34)
    d = smin(d, hub, 0.05)
    d = np.maximum(d, -(r - 0.20))                                  # bore
    for k in range(5):                                              # lightening holes
        a = 2 * math.pi * k / 5
        h = np.sqrt((X - 0.62 * math.cos(a)) ** 2 + (Y - 0.62 * math.sin(a)) ** 2) - 0.11
        d = np.maximum(d, -h)
    return d


def mesh(sdf, lo, hi, n=72):
    xs = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    D = sdf(X, Y, Z)
    sp = [(hi[i] - lo[i]) / (n - 1) for i in range(3)]
    v, fc, nrm, _ = marching_cubes(D, 0.0, spacing=sp)
    v = v + np.array(lo)
    return v, fc, -nrm


# ---------------------------------------------------------------------------
# Patches: k-means on vertex positions + normals
# ---------------------------------------------------------------------------
def patches(v, nrm, k, seed):
    rng = np.random.default_rng(seed)
    F = np.hstack([v, 0.35 * nrm])
    C = F[rng.choice(len(F), k, replace=False)]
    for _ in range(25):
        lab = np.argmin(((F[:, None, :] - C[None]) ** 2).sum(-1), 1)
        C = np.array([F[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    return lab


# ---------------------------------------------------------------------------
# Z-buffer rasteriser with Gouraud shading and patch boundaries
# ---------------------------------------------------------------------------
def rot(ax, ay, az):
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def render(v, fc, nrm, vcol, R, W, H, pad=0.06, patch=None, edge=None, gloss=0.35, with_proj=False, wire=None, light=None):
    """Return an RGBA PIL image (W x H) of the mesh. vcol: per-vertex RGB (0-255).
    with_proj=True also returns proj(P) -> (x, y) image coordinates of 3D points P."""
    W2, H2 = W * SS, H * SS
    p = v @ R.T
    n = nrm @ R.T
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n[n[:, 2] < 0] *= -1          # two-sided lighting (open sheets)
    mn, mx = p[:, :2].min(0), p[:, :2].max(0)
    s = min(W2 * (1 - 2 * pad) / (mx[0] - mn[0]), H2 * (1 - 2 * pad) / (mx[1] - mn[1]))
    off = np.array([W2, H2]) / 2 - s * (mn + mx) / 2
    sx = p[:, 0] * s + off[0]
    sy = H2 - (p[:, 1] * s + off[1])
    z = p[:, 2]
    L = np.array(light if light is not None else [-0.45, 0.55, 0.70], float); L /= np.linalg.norm(L)
    Hh = L + np.array([0, 0, 1]); Hh /= np.linalg.norm(Hh)
    lam = np.clip(n @ L, 0, 1)
    spec = np.clip(n @ Hh, 0, 1) ** 28
    rim = (1 - np.clip(n[:, 2], 0, 1)) ** 2
    shade = 0.42 + 0.58 * lam
    col = vcol * shade[:, None] + 255 * (gloss * spec)[:, None] - 30 * rim[:, None]
    col = np.clip(col, 0, 255)

    img = np.zeros((H2, W2, 3)); zb = np.full((H2, W2), -np.inf); pid = np.full((H2, W2), -1)
    lab = patch if patch is not None else np.zeros(len(v), int)
    for tri in fc:
        a, b, c = tri
        xs, ys = sx[tri], sy[tri]
        x0, x1 = int(max(0, math.floor(xs.min()))), int(min(W2 - 1, math.ceil(xs.max())))
        y0, y1 = int(max(0, math.floor(ys.min()))), int(min(H2 - 1, math.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        zz = w0 * z[a] + w1 * z[b] + w2 * z[c]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        m &= zz > sub
        if not m.any():
            continue
        sub[m] = zz[m]
        cc = w0[..., None] * col[a] + w1[..., None] * col[b] + w2[..., None] * col[c]
        if wire is not None:      # darken pixels near triangle edges -> visible mesh
            near = np.minimum(np.minimum(w0, w1), w2) < wire
            cc = np.where(near[..., None], cc * 0.62, cc)
        img[y0:y1 + 1, x0:x1 + 1][m] = cc[m]
        W_ = np.stack([w0, w1, w2], -1)
        pid[y0:y1 + 1, x0:x1 + 1][m] = lab[tri][np.argmax(W_, -1)][m]

    cover = np.isfinite(zb)
    if edge is not None and patch is not None:      # patch boundaries
        e = np.zeros_like(cover)
        e[:, 1:] |= (pid[:, 1:] != pid[:, :-1]) & cover[:, 1:] & cover[:, :-1]
        e[1:, :] |= (pid[1:, :] != pid[:-1, :]) & cover[1:, :] & cover[:-1, :]
        img[e] = img[e] * 0.55 + rgb(edge) * 0.45
    rgba = np.dstack([np.clip(img, 0, 255), cover * 255]).astype(np.uint8)
    out = Image.fromarray(rgba, "RGBA").resize((W, H), Image.LANCZOS)
    if with_proj:
        def proj(P):
            q = np.atleast_2d(P) @ R.T
            return (q[:, 0] * s + off[0]) / SS, (H2 - (q[:, 1] * s + off[1])) / SS, q[:, 2]
        return out, proj
    return out


def gear_patches(v, nrm):
    """Gear: patches follow the part's features instead of k-means, so no patch spans a hole.
    100 = cylindrical outer face of the hub, 101 = one tooth (top and flanks), 102 = top face of
    the disc between teeth and hub, 103 = everything else."""
    r = np.hypot(v[:, 0], v[:, 1])
    th = np.arctan2(v[:, 1], v[:, 0])
    lab = np.full(len(v), 103)
    lab[(r > 0.52) & (r < 0.76) & (nrm[:, 2] > 0.7) & (v[:, 2] > 0.15)] = 102
    tooth_c = 2 * math.pi * 10 / 14      # a tooth facing the viewer
    dth = np.angle(np.exp(1j * (th - tooth_c)))
    lab[(r > 0.80) & (np.abs(dth) < math.pi / 14 * 0.9)] = 101
    lab[(r > 0.36) & (r < 0.48) & (np.abs(nrm[:, 2]) < 0.5) & (v[:, 2] > 0.18)] = 100
    return lab


def object_render(sdf, lo, hi, R, W, H, k, coloured, seed, n=96):
    v, fc, nrm = mesh(sdf, lo, hi, n)
    lab = gear_patches(v, nrm) if sdf is gear else patches(v, nrm, k, seed)
    base = rgb("#DDE3E8")
    vcol = np.tile(base, (len(v), 1))
    for pidx, ci in coloured.items():
        vcol[lab == pidx] = rgb(CLUSTER[ci]) * 0.80 + base * 0.20
    return render(v, fc, nrm, vcol, R, W, H, patch=lab, edge="#3F5363")


def patch_render(kind, colour, W, H):
    """A single extracted surface patch: an irregular piece of a curved surface."""
    u = np.linspace(-1, 1, 41)
    U, V = np.meshgrid(u, u, indexing="ij")
    Zf = {"dome": 0.55 * (1 - 0.55 * (U ** 2 + V ** 2)),
          "saddle": 0.40 * (U ** 2 - V ** 2),
          "cylinder": 0.55 * np.sqrt(np.clip(1.3 - U ** 2, 0, None)),
          "ridge": 0.35 * np.exp(-(U - 0.35 * V) ** 2 / 0.25) + 0.12 * V}[kind]
    th = np.arctan2(V, U)
    rad = 0.95 + 0.07 * np.sin(3 * th + len(kind)) + 0.04 * np.cos(5 * th)
    mask = np.sqrt(U ** 2 + V ** 2) <= rad          # irregular patch boundary
    v = np.stack([U, V, Zf], -1).reshape(-1, 3)
    idx = np.arange(U.size).reshape(U.shape)
    fc = []
    for i in range(40):
        for j in range(40):
            if mask[i:i + 2, j:j + 2].all():
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                fc += [(a, b, c), (a, c, d)]
    fc = np.array(fc)
    gz_u, gz_v = np.gradient(Zf, u, u)
    nrm = np.stack([-gz_u, -gz_v, np.ones_like(Zf)], -1).reshape(-1, 3)
    vcol = np.tile(rgb(colour) * 0.75 + rgb("#DDE3E8") * 0.25, (len(v), 1))
    return render(v, fc, nrm, vcol, rot(-0.80, 0.0, 0.6), W, H, pad=0.04, gloss=0.30, patch=np.zeros(len(v), int), edge="#3F5363")


def embed(img, x, y, w, h):
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=88, method=6)
    data = base64.b64encode(buf.getvalue()).decode()
    return (f'<image x="{x}" y="{y}" width="{w}" height="{h}" '
            f'href="data:image/webp;base64,{data}"/>')


def arrow(x, y, length, col, direction=1, h=10):
    """Block arrow pointing right (direction=1) or left (-1), centred on y."""
    t = h * 0.45
    if direction == 1:
        pts = [(x, y - t), (x + length - h, y - t), (x + length - h, y - h), (x + length, y),
               (x + length - h, y + h), (x + length - h, y + t), (x, y + t)]
    else:
        pts = [(x + length, y - t), (x + h, y - t), (x + h, y - h), (x, y),
               (x + h, y + h), (x + h, y + t), (x + length, y + t)]
    return '<path d="M' + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'Z" fill="{col}"/>'


def theme_figure():
    W, H = 480, 300
    RS = 2   # raster scale relative to the viewBox (crisp on high-density screens)
    body = [f'<rect width="{W}" height="{H}" fill="#fff"/>']

    # 1. objects (healthcare / mechanical / freeform), patches coloured by cluster
    objs = [OBJECTS[n] for n in ("tooth", "gear", "bunny")]
    slots = [(18, 16, 124, 86), (12, 108, 134, 86), (14, 198, 130, 94)]
    for (sdf, lo, hi, R, k, col, seed), (x, y, w, h) in zip(objs, slots):
        im = object_render(sdf, lo, hi, R, w * RS, h * RS, k, col, seed, n=140 if sdf is gear else 96)
        body.append(embed(im, x, y, w, h))

    # arrow: objects -> primitive space
    body.append(arrow(148, 158, 28, DUSTY_ROSE, 1, 11))

    # 2. extracted surface patches, one per primitive cluster (same colours), stacked so that
    #    their links to the manifold do not cross
    order = [1, 0, 3, 2]                        # cluster index for each row, top to bottom
    pslots = [(192, 22 + 64 * r) for r in range(4)]
    for (x, y), ci in zip(pslots, order):
        body.append(embed(patch_render(PATCH_KIND[ci], CLUSTER[ci], 76 * RS, 58 * RS), x, y, 76, 58))

    # 3. latent manifold: a curved sheet; patch primitives form clusters on it
    def mz(u, t):
        return 0.42 * np.sin(1.9 * u + 0.3) - 0.30 * t * t + 0.12 * u * t

    def mp(u, t):        # (u, t) in [-1, 1]^2 -> screen
        return 405 + 56 * u + 14 * t, 162 + 64 * t - 58 * mz(u, t)

    def poly(pts):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    ss = np.linspace(-1, 1, 41)
    outline = ([mp(u, -1) for u in ss] + [mp(1, t) for t in ss] +
               [mp(u, 1) for u in ss[::-1]] + [mp(-1, t) for t in ss[::-1]])
    body.append(f'<polygon points="{poly(outline)}" fill="url(#mfill)" stroke="{DEEP_SLATE}" '
                f'stroke-opacity="0.55" stroke-width="1"/>')
    for g in np.linspace(-1, 1, 9)[1:-1]:
        body.append(f'<polyline points="{poly([mp(g, t) for t in ss])}" fill="none" stroke="{DEEP_SLATE}" '
                    f'stroke-opacity="0.18" stroke-width="0.7"/>')
        body.append(f'<polyline points="{poly([mp(u, g) for u in ss])}" fill="none" stroke="{DEEP_SLATE}" '
                    f'stroke-opacity="0.18" stroke-width="0.7"/>')
    rng = np.random.default_rng(7)
    cen = [(-0.52, -0.55), (0.48, -0.50), (-0.50, 0.50), (0.50, 0.52)]
    ang = np.linspace(0, 2 * np.pi, 60)
    for (cu, ct), c in zip(cen, CLUSTER):
        ring = [mp(cu + 0.36 * math.cos(q), ct + 0.30 * math.sin(q)) for q in ang]
        body.append(f'<polygon points="{poly(ring)}" fill="{c}" fill-opacity="0.08" stroke="{c}" stroke-width="1.3"/>')
        for du, dt in rng.normal(0, 1, (30, 2)) * [0.13, 0.11]:
            if (du / 0.33) ** 2 + (dt / 0.27) ** 2 < 1:
                x, y = mp(cu + du, ct + dt)
                body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="{c}" fill-opacity="0.9"/>')

    # each extracted patch maps to a point in its cluster
    for (x, y), ci in zip(pslots, order):
        cu, ct = cen[ci]
        tx, ty = mp(cu - 0.05, ct + 0.02)
        sx, sy = x + 78, y + 29
        body.append(f'<path d="M{sx},{sy} C {sx + 34},{sy} {tx - 30},{ty:.1f} {tx - 5:.1f},{ty:.1f}" fill="none" '
                    f'stroke="{BURGUNDY}" stroke-opacity="0.75" stroke-width="1" stroke-dasharray="3 3"/>')
        body.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{BURGUNDY}" stroke="#fff" stroke-width="1.4"/>')

    body.insert(0, '<defs><linearGradient id="mfill" x1="0" y1="0" x2="0" y2="1">'
                   f'<stop offset="0" stop-color="{PALE_BLUE}" stop-opacity="0.45"/>'
                   f'<stop offset="1" stop-color="{CREAM}" stop-opacity="0.35"/></linearGradient></defs>')

    title = "From heterogeneous 3D objects to surface patches on a latent shape manifold"
    desc = ("A molar tooth, a spur gear and a bunny, each divided into surface patches. Four extracted "
            "patches, coloured like the patches on the objects, are mapped to clusters of primitives on a "
            "curved latent manifold.")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">\n'
           f'<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")
    return svg


OBJECTS = {   # sdf, bounding box, view rotation, number of patches, {patch: cluster}, k-means seed
    "tooth": (tooth, (-1.25, -1.1, -1.75), (1.25, 1.1, 1.25), rot(-1.25, 0.0, 0.45), 9, {1: 0, 4: 1, 6: 2}, 3),
    "gear": (gear, (-1.2, -1.2, -0.35), (1.2, 1.2, 0.6), rot(-0.95, 0.0, 0.35), 10, {100: 2, 101: 3}, 5),
    "bunny": (bunny, (-1.45, -0.85, -0.95), (1.45, 0.85, 1.80), rot(-1.35, 0.0, -0.55), 12,
              {1: 1, 4: 0, 7: 3, 10: 2}, 2),
}
PATCH_KIND = {0: "dome", 1: "saddle", 2: "cylinder", 3: "ridge"}


def field_render(seed, W, H):
    """A spatial field: a function (colour) defined over a freeform surface."""
    rng = np.random.default_rng(seed)
    u = np.linspace(-1, 1, 46)
    U, V = np.meshgrid(u, u, indexing="ij")
    Zf = np.zeros_like(U)
    for _ in range(4):
        cx, cy = rng.uniform(-0.6, 0.6, 2)
        Zf += rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * np.exp(-((U - cx) ** 2 + (V - cy) ** 2) / 0.14)
    Zf /= np.abs(Zf).max()
    G = 0.55 * np.sin(1.5 * U + 0.4) * np.cos(0.9 * V) + 0.25 * V ** 2    # freeform base surface
    Hs = G + 0.10 * Zf                                                     # small relief from the field
    v = np.stack([U, V, Hs], -1).reshape(-1, 3)
    idx = np.arange(U.size).reshape(U.shape)
    fc = np.array([t for i in range(45) for j in range(45) for t in
                   ((idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]), (idx[i, j], idx[i + 1, j + 1], idx[i, j + 1]))])
    gu, gv = np.gradient(Hs, u, u)
    nrm = np.stack([-gu, -gv, np.ones_like(Zf)], -1).reshape(-1, 3)
    t = np.clip(Zf.reshape(-1), -1, 1)[:, None]
    mid = np.array([238, 234, 231.0])
    vcol = np.where(t > 0, mid * (1 - t) + rgb(WINE) * t, mid * (1 + t) + rgb(DEEP_SLATE) * (-t))
    return render(v, fc, nrm, vcol, rot(-1.0, 0.0, 0.55), W, H, pad=0.03, gloss=0.25)


def ramp(t, stops):
    """Piecewise-linear colour map: t in [0, 1] -> RGB (0-255) through the hex stops."""
    t = np.clip(np.asarray(t, float), 0, 1)
    cs = np.array([rgb(c) for c in stops])
    x = t * (len(cs) - 1)
    i = np.minimum(x.astype(int), len(cs) - 2)
    f = (x - i)[..., None]
    return cs[i] * (1 - f) + cs[i + 1] * f


HEIGHT = [DEEP_SLATE, MIST, PALE_BLUE, "#EFE6DA", SOFT_ROSE, DUSTY_ROSE, WINE]
DIVERGE = [DEEP_SLATE, MIST, "#F1ECE6", SOFT_ROSE, WINE]


def grid_surface(U, V, Z, colours, stripes=0, stripe_dark=0.78, mask=None):
    """Triangulate a height grid. stripes > 0 darkens every n-th grid line (a drawn mesh)."""
    n0, n1 = U.shape
    v = np.stack([U, V, Z], -1).reshape(-1, 3)
    idx = np.arange(U.size).reshape(U.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    if mask is not None:          # keep only cells whose four corners are inside the domain
        mk = (mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]).ravel()
        a, b, c, d = a[mk], b[mk], c[mk], d[mk]
    fc = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)])
    gz_u, gz_v = np.gradient(Z, U[:, 0], V[0, :])
    nrm = np.stack([-gz_u, -gz_v, np.ones_like(Z)], -1).reshape(-1, 3)
    col = colours.reshape(-1, 3).copy()
    if stripes:
        I, J = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
        on = ((I % stripes == 0) | (J % stripes == 0)).ravel()
        col[on] *= stripe_dark
    return v, fc, nrm, col


def latent_points(U, V):
    """The latent space: a parametric surface x(u, v) on [-1, 1]^2 with a tall crest, a trough and
    gently curled edges."""
    Zf = (1.05 * np.exp(-((U + 0.25) ** 2 / 0.16 + (V - 0.30) ** 2 / 0.12))
          - 0.55 * np.exp(-((U - 0.45) ** 2 / 0.12 + (V + 0.30) ** 2 / 0.16))
          + 0.18 * np.sin(2.2 * U + 0.6) * np.cos(1.6 * V))
    return np.stack([1.15 * U + 0.10 * V ** 2,
                     V + 0.10 * np.sin(2.0 * U),
                     Zf + 0.22 * np.clip(V - 0.55, 0, None) ** 2 / 0.2 - 0.20 * np.clip(-U - 0.55, 0, None) ** 2 / 0.2], -1)


def hippocampus(X, Y, Z):
    """A curved, tapering tube with a lobed head: a rough hippocampus stand-in."""
    d = np.full(X.shape, 9.0)
    ts = np.linspace(0, 1, 9)
    pts = [(0.95 * math.cos(math.pi * (1.15 - 1.05 * t)), 0.55 * math.sin(math.pi * (1.15 - 1.05 * t)) - 0.1 * t,
            0.18 * t) for t in ts]
    rads = [0.10 + 0.20 * t ** 1.6 for t in ts]
    for k in range(len(ts) - 1):
        d = smin(d, capsule(X, Y, Z, pts[k], pts[k + 1], rads[k], rads[k + 1]), 0.08)
    hx, hy, hz = pts[-1]
    for j, (dx, dy) in enumerate(((0.10, 0.20), (0.22, 0.05), (0.18, -0.15))):
        d = smin(d, ellipsoid(X, Y, Z, (hx + dx, hy + dy, hz + 0.02), (0.16, 0.12, 0.17)), 0.06)
    return d


def dental_arch(X, Y, Z):
    """Teeth (ellipsoids, larger towards the back) along a U-shaped arch on a gum ridge."""
    d = np.full(X.shape, 9.0)
    for k in range(14):
        th = -0.46 * math.pi + 0.92 * math.pi * k / 13
        cx, cy = 0.85 * math.sin(th), 0.95 * math.cos(th) - 0.35
        size = 0.075 + 0.075 * abs(th) / (0.46 * math.pi)
        d = np.minimum(d, ellipsoid(X, Y, Z, (cx, cy, 0.16), (size, size * 0.95, 0.17)))
    gum = np.full(X.shape, 9.0)
    ths = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 12)
    for a_, b_ in zip(ths[:-1], ths[1:]):
        gum = np.minimum(gum, capsule(X, Y, Z, (0.85 * math.sin(a_), 0.95 * math.cos(a_) - 0.35, -0.04),
                                      (0.85 * math.sin(b_), 0.95 * math.cos(b_) - 0.35, -0.04), 0.11, 0.11))
    return smin(d, gum, 0.05)


def bean(X, Y, Z):
    body = ellipsoid(X, Y, Z, (0, 0, 0), (1.0, 0.62, 0.46))
    notch = ellipsoid(X, Y, Z, (0.0, 0.78, 0.0), (0.42, 0.40, 0.8))
    return np.maximum(body, -notch + 0.02)


def brain(X, Y, Z):
    """Folded-cortex brain stand-in, lateral view (front = +x): cerebrum and temporal lobe, a
    Sylvian fissure, meandering sulci (grooves along the zero set of a random sum of plane waves)
    and a ridged cerebellum."""
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(9, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ph = rng.uniform(0, 2 * np.pi, 9)
    d = smin(ellipsoid(X, Y, Z, (0, 0.06, 0), (1.0, 0.64, 0.68)),
             ellipsoid(X, Y, Z, (0.25, -0.30, 0.0), (0.58, 0.25, 0.58)), 0.08)
    side = np.clip((np.abs(Z) - 0.15) / 0.2, 0, 1)
    win = 0.25 * (1 + np.tanh((X + 0.40) / 0.08)) * (1 - np.tanh((X - 0.75) / 0.06))
    d = d + 0.07 * np.exp(-((Y + 0.12 + 0.22 * X) / 0.045) ** 2) * win * side
    f = sum(np.sin(17 * (dirs[k, 0] * X + dirs[k, 1] * Y + dirs[k, 2] * Z) + ph[k]) for k in range(9)) / 3
    d = d + 0.035 * np.exp(-(f / 0.20) ** 2)
    cb = ellipsoid(X, Y, Z, (-0.62, -0.42, 0.0), (0.32, 0.20, 0.44))
    cb = cb + 0.012 * np.exp(-(np.sin(40 * Y + 6 * X) / 0.3) ** 2)
    return smin(d, cb, 0.03)


def _arch(t):
    return 0.85 * math.sin(t), 0.95 * math.cos(t) - 0.35


def surgical_guide(X, Y, Z):
    """Dental surgical guide: a horseshoe-shaped shell with three cylindrical drill sleeves."""
    shell = np.full(X.shape, 9.0)
    ths = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 14)
    for a_, b_ in zip(ths[:-1], ths[1:]):
        (x0, y0), (x1, y1) = _arch(a_), _arch(b_)
        shell = np.minimum(shell, capsule(X, Y, Z, (x0, y0, 0.0), (x1, y1, 0.0), 0.17, 0.17))
    shell = np.maximum(shell, -(Z + 0.02))            # flat underside
    for t in (-0.30 * math.pi, 0.05 * math.pi, 0.34 * math.pi):
        cx, cy = _arch(t)
        r = np.hypot(X - cx, Y - cy)
        sleeve = np.maximum(r - 0.10, np.abs(Z - 0.20) - 0.13)
        shell = np.minimum(shell, sleeve)
        shell = np.maximum(shell, -(r - 0.055))        # drill bore
    return shell


def hero_figure():
    """Hero: a peaked, membrane-like parametric surface (the shared latent representation) in the
    centre, surrounded by small renders of heterogeneous data: a hippocampus surface mesh, a dental
    point cloud, a deviation field on a part, a coloured terrain surface, a spatial field, a bundle
    of functional curves and biosensing signals. No links, no text."""
    W, H = 1000, 720
    body = []
    rng = np.random.default_rng(7)

    def poly(xs, ys):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))

    # --- centre: membrane-like surface --------------------------------------------------------
    # translucent parametric surface: filled (u, v) cells plus iso-parametric lines, drawn large
    # behind everything else (the icons may overlap it)
    Rl = rot(-1.12, 0.0, 0.50)
    probe = latent_points(*np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41), indexing="ij")) @ Rl.T
    mn, mx = probe[..., :2].reshape(-1, 2).min(0), probe[..., :2].reshape(-1, 2).max(0)
    SC = min(900 / (mx[0] - mn[0]), 600 / (mx[1] - mn[1]))
    def lp(U_, V_):
        q_ = latent_points(U_, V_) @ Rl.T
        return 500 + SC * (q_[..., 0] - (mn[0] + mx[0]) / 2), 350 - SC * (q_[..., 1] - (mn[1] + mx[1]) / 2), q_[..., 2]
    g_ = np.linspace(-1, 1, 41)
    GX, GY, GZ = lp(*np.meshgrid(g_, g_, indexing="ij"))
    cells = []
    for i in range(40):
        for j in range(40):
            xs_ = [GX[i, j], GX[i + 1, j], GX[i + 1, j + 1], GX[i, j + 1]]
            ys_ = [GY[i, j], GY[i + 1, j], GY[i + 1, j + 1], GY[i, j + 1]]
            cells.append((GZ[i:i + 2, j:j + 2].mean(), poly(xs_, ys_)))
    body.append(f'<g fill="{SOFT_ROSE}" fill-opacity="0.13">')
    body += [f'<polygon points="{pts}"/>' for _, pts in sorted(cells)]
    body.append('</g>')
    fine = np.linspace(-1, 1, 161)
    for k, c_ in enumerate(np.linspace(-1, 1, 21)):
        edge = k in (0, 20)
        for U_, V_ in ((np.full_like(fine, c_), fine), (fine, np.full_like(fine, c_))):
            xs_, ys_, _ = lp(U_, V_)
            body.append(f'<polyline points="{poly(xs_, ys_)}" fill="none" stroke="{WINE if edge else DUSTY_ROSE}" '
                        f'stroke-opacity="{0.85 if edge else 0.55}" stroke-width="{1.8 if edge else 1.0}" stroke-linejoin="round"/>')

    # --- geometric data -----------------------------------------------------------------------
    # hippocampus: shaded triangle mesh
    vv, ff, nn = mesh(hippocampus, (-1.25, -0.75, -0.45), (1.0, 0.85, 0.65), 44)
    img = render(vv, ff, nn, np.tile(rgb(SOFT_ROSE) * 0.85 + 255 * 0.15, (len(vv), 1)),
                 rot(-0.55, 0.15, 0.1), 220, 150, pad=0.04, gloss=0.25, wire=0.07)
    body.append(embed(img, 20, 34, 220, 150))

    # dental model: point cloud
    vv, _, _ = mesh(dental_arch, (-1.1, -0.7, -0.2), (1.1, 0.8, 0.4), 100)
    P = vv[rng.choice(len(vv), 2600, replace=False)]
    q = P @ rot(-0.60, 0.0, 0.0).T
    bx, by, bw, bh = 24, 248, 200, 140
    mn, mx = q[:, :2].min(0), q[:, :2].max(0)
    sc = min(bw / (mx[0] - mn[0]), bh / (mx[1] - mn[1]))
    zn = (q[:, 2] - q[:, 2].min()) / np.ptp(q[:, 2])
    tooth = P[:, 2] > 0.07
    for i in np.argsort(q[:, 2]):
        x = bx + bw / 2 + sc * (q[i, 0] - (mn[0] + mx[0]) / 2)
        y = by + bh / 2 - sc * (q[i, 1] - (mn[1] + mx[1]) / 2)
        c = DEEP_SLATE if tooth[i] else DUSTY_ROSE
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.0" fill="{c}" fill-opacity="{0.25 + 0.65 * zn[i]:.2f}"/>')

    # deviation field on a part: diverging colours over a smooth bean-shaped surface
    vv, ff, nn = mesh(bean, (-1.1, -0.75, -0.55), (1.1, 0.75, 0.55), 70)
    dev = (np.sin(3.0 * vv[:, 0] + 0.5) * np.cos(2.5 * vv[:, 1]) + 0.6 * vv[:, 2]) / 1.6
    img = render(vv, ff, nn, ramp(0.5 + 0.5 * dev, DIVERGE), rot(-0.30, 0.0, 0.25), 165, 120, pad=0.05, gloss=0.25)
    body.append(embed(img, 430, 578, 165, 120))

    # terrain: coloured height surface with a drawn grid
    t = np.linspace(-1, 1, 91)
    TU, TV = np.meshgrid(t, t, indexing="ij")
    TZ = (0.42 * np.exp(-((TU - 0.3) ** 2 + (TV + 0.2) ** 2) / 0.12) + 0.28 * np.exp(-((TU + 0.45) ** 2 + (TV - 0.35) ** 2) / 0.08)
          + 0.06 * np.sin(5 * TU + 1) * np.cos(4 * TV) + 0.03 * np.sin(11 * TU - 7 * TV))
    tz = (TZ - TZ.min()) / np.ptp(TZ)
    v, fc, nrm, col = grid_surface(TU, TV, TZ, ramp(tz, [DEEP_SLATE, MIST, "#EFE6DA", DUSTY_ROSE, WINE]), stripes=6, stripe_dark=0.85)
    img = render(v, fc, nrm, col, rot(-1.0, 0.0, 0.7), 200, 145, pad=0.03, gloss=0.2)
    body.append(embed(img, 590, 556, 200, 145))

    # brain surface with an fMRI-like activation field
    vv, ff, nn = mesh(brain, (-1.15, -0.8, -0.8), (1.1, 0.8, 0.8), 130)
    x_, y_ = vv[:, 0], vv[:, 1]
    act = (0.95 * np.exp(-((x_ - 0.05) ** 2 / 0.10 + (y_ + 0.05) ** 2 / 0.05))
           + 0.55 * np.exp(-((x_ + 0.20 + 0.4 * y_) / 0.12) ** 2) * (y_ > 0)
           + 0.35 * np.exp(-((x_ - 0.70) ** 2 + (y_ - 0.25) ** 2) / 0.05)
           - 0.25 * np.exp(-((x_ + 0.65) ** 2 + (y_ - 0.10) ** 2) / 0.08))
    vcol = ramp(np.clip(0.25 + 0.75 * act, 0, 1), [DEEP_SLATE, MIST, SOFT_ROSE, DUSTY_ROSE, WINE])
    img = render(vv, ff, nn, vcol, rot(0.0, 0.0, 0.0), 190, 140, pad=0.04, gloss=0.3, light=[-0.3, 0.6, 0.75])
    body.append(embed(img, 238, 566, 190, 140))

    # dental surgical guide: shell with drill sleeves
    vv, ff, nn = mesh(surgical_guide, (-1.1, -0.65, -0.25), (1.1, 0.85, 0.45), 110)
    vcol = np.where((vv[:, 2] > 0.17)[:, None], rgb(DUSTY_ROSE), rgb(PALE_BLUE) * 0.9 + 255 * 0.1)
    img = render(vv, ff, nn, vcol, rot(-0.85, 0.0, 0.0), 200, 150, pad=0.05, gloss=0.35)
    body.append(embed(img, 22, 450, 200, 150))

    # --- functional data ----------------------------------------------------------------------
    # spatial field: gridded field on a tilted plane
    Rf = rot(-1.0, 0.0, -0.45)
    gx = np.linspace(-1, 1, 23)
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.0]])
    qc = corners @ Rf.T
    fx, fy, fw, fh = 786, 458, 190, 118
    mn, mx = qc[:, :2].min(0), qc[:, :2].max(0)
    sc = min(fw / (mx[0] - mn[0]), fh / (mx[1] - mn[1]))
    def tf(P_):
        q_ = P_ @ Rf.T
        return fx + fw / 2 + sc * (q_[:, 0] - (mn[0] + mx[0]) / 2), fy + fh / 2 - sc * (q_[:, 1] - (mn[1] + mx[1]) / 2)
    for i in range(len(gx) - 1):
        for j in range(len(gx) - 1):
            xm, ym = (gx[i] + gx[i + 1]) / 2, (gx[j] + gx[j + 1]) / 2
            val = (math.exp(-((xm + 0.3) ** 2 + (ym - 0.25) ** 2) / 0.18)
                   - 0.8 * math.exp(-((xm - 0.45) ** 2 + (ym + 0.35) ** 2) / 0.12))
            c = ramp(0.5 + 0.5 * max(-1, min(1, val)), DIVERGE)
            cell = np.array([[gx[i], gx[j], 0], [gx[i + 1], gx[j], 0], [gx[i + 1], gx[j + 1], 0], [gx[i], gx[j + 1], 0]])
            xs, ys = tf(cell)
            hx_ = "#%02x%02x%02x" % tuple(int(round(k)) for k in c)
            body.append(f'<polygon points="{poly(xs, ys)}" fill="{hx_}" stroke="{hx_}" stroke-width="0.4"/>')
    xs, ys = tf(np.vstack([corners, corners[:1]]))
    body.append(f'<polyline points="{poly(xs, ys)}" fill="none" stroke="{DEEP_SLATE}" stroke-opacity="0.5" stroke-width="1"/>')

    # functional curves: a bundle of smooth curves and their mean
    cx0, cy0, cw, ch = 784, 262, 196, 100
    ts = np.linspace(0, 1, 120)
    mean = 0.5 * np.sin(2 * np.pi * (ts * 0.9 + 0.1)) * np.exp(-0.6 * ts) + 0.15 * ts
    for k in range(9):
        a1, a2, sh = rng.normal(0, 0.12), rng.normal(0, 0.10), rng.normal(0, 0.04)
        yk = mean * (1 + a1) + a2 * np.sin(np.pi * ts) + 0.08 * np.sin(2 * np.pi * (ts + sh) * 3) * rng.uniform(0.2, 0.6)
        body.append(f'<polyline points="{poly(cx0 + cw * ts, cy0 + ch / 2 - ch * 0.75 * yk)}" fill="none" '
                    f'stroke="{SOFT_ROSE}" stroke-width="1.1" stroke-opacity="0.85"/>')
    body.append(f'<polyline points="{poly(cx0 + cw * ts, cy0 + ch / 2 - ch * 0.75 * mean)}" fill="none" '
                f'stroke="{WINE}" stroke-width="2.4" stroke-linecap="round"/>')

    # biosensing signals: ECG, PPG and EMG-like traces
    sx0, sy0, sw = 786, 24, 190
    tt = np.linspace(0, 1, 400)
    def beat(x):        # one PQRST complex on [0, 1)
        return (0.12 * np.exp(-((x - 0.18) / 0.035) ** 2) - 0.12 * np.exp(-((x - 0.36) / 0.012) ** 2)
                + 1.0 * np.exp(-((x - 0.40) / 0.012) ** 2) - 0.22 * np.exp(-((x - 0.44) / 0.014) ** 2)
                + 0.22 * np.exp(-((x - 0.66) / 0.05) ** 2))
    ecg = beat((tt * 2.6) % 1)
    ppg = 0.5 * (np.sin(2 * np.pi * 2.6 * tt - 1.2) + 0.35 * np.sin(4 * np.pi * 2.6 * tt - 0.4)) * 0.8
    emg = rng.normal(0, 1, tt.size) * (0.08 + 0.55 * np.exp(-((tt - 0.35) / 0.08) ** 2) + 0.45 * np.exp(-((tt - 0.78) / 0.07) ** 2))
    for k, (sg, c, amp, w_) in enumerate(((ecg, WINE, 36, 1.5), (ppg, DUSTY_ROSE, 18, 1.5), (emg, DEEP_SLATE, 14, 0.8))):
        y0 = sy0 + 34 + 44 * k
        body.append(f'<polyline points="{poly(sx0 + sw * tt, y0 - amp * sg)}" fill="none" stroke="{c}" '
                    f'stroke-width="{w_}" stroke-linejoin="round" stroke-opacity="0.9"/>')

    title = "Heterogeneous geometric and functional data around a shared latent surface"
    desc = ("A peaked, membrane-like coloured surface stands for a shared latent representation. Around it are "
            "geometric data - a hippocampus surface mesh, a dental-arch point cloud, a dental surgical guide, a "
            "deviation field on a part and a coloured terrain surface - and functional data - a brain surface with "
            "an fMRI-like activation field, a spatial field, a bundle of functional curves and "
            "biosensing signals (ECG, PPG and EMG-like traces).")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")


def main():
    import sys
    which = sys.argv[1:] or ["hero", "theme"]
    for name, fn, fname in (("hero", hero_figure, "hero-shape-manifold.svg"),
                            ("theme", theme_figure, "theme-geometry.svg")):
        if name in which:
            path = os.path.join(DIR, fname)
            with open(path, "w") as fh:
                fh.write(fn())
            print(f"{path}: {os.path.getsize(path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
