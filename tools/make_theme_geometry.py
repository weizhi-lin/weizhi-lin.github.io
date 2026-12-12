"""Homepage hero and Theme 1 illustrations: heterogeneous 3D objects -> surface patches ->
latent shape manifold.

Writes assets/img/illustrations/hero-shape-manifold.svg and theme-geometry.svg (vector layout
with embedded WebP renders).
Needs numpy, Pillow and scikit-image (marching cubes):  pip install numpy pillow scikit-image
Run from the repository root:  python3 tools/make_theme_geometry.py

The three objects are simple procedural stand-ins (signed-distance models), not scanned data:
a molar tooth (healthcare), a spur gear (mechanical product) and a bunny (freeform shape).
Their coloured surface patches use the same colours as the primitive clusters they belong to.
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


def render(v, fc, nrm, vcol, R, W, H, pad=0.06, patch=None, edge=None, gloss=0.35, with_proj=False):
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
    L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L)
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


def hero_figure():
    """Hero (line-art): a gently curved parametric latent manifold (a wavy disk) drawn as a fine
    wireframe. Functional data run across it as curves; a spatial field tints one region; geometric
    data in three formats - a CAD line drawing (gear), a triangle-mesh wireframe (tooth) and a point
    cloud (bunny) - float around it, each linked to its own point on the surface."""
    W, H = 960, 600
    body = []
    R = rot(-1.08, 0.0, 0.42)
    C0, SC = np.array([488.0, 305.0]), 210.0

    def surf(r, th):
        u, v = r * np.cos(th), r * np.sin(th)
        return np.stack([1.25 * u, 1.25 * v,
                         0.30 * np.sin(1.7 * u + 0.4) * np.cos(1.2 * v) + 0.12 * (v * v - u * u)], -1)

    def scr(P):
        q = np.atleast_2d(P) @ R.T
        return C0[0] + SC * q[:, 0], C0[1] - SC * q[:, 1], q[:, 2]

    def poly(xs, ys):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))

    def depth_op(z, lo, hi):
        zn = (z - lo) / (hi - lo + 1e-9)
        return 0.18 + 0.55 * np.clip(zn, 0, 1)

    RMAX = 1.05
    K = RMAX / 1.32          # radii below were laid out for a 1.32 extent
    allz = scr(surf(np.linspace(0, RMAX, 30)[:, None], np.linspace(0, 2 * np.pi, 60)[None]).reshape(-1, 3))[2]
    zlo, zhi = allz.min(), allz.max()

    def wire(rs, ths, colour, width):
        x, y, z = scr(surf(rs, ths))
        op = depth_op(z.mean(), zlo, zhi)
        body.append(f'<polyline points="{poly(x, y)}" fill="none" stroke="{colour}" stroke-opacity="{op:.2f}" '
                    f'stroke-width="{width}" stroke-linecap="round"/>')

    rng = np.random.default_rng(4)

    th = np.linspace(0, 2 * np.pi, 200)
    # the manifold as a wireframe: a (u, v) grid clipped to the disk, plus its rim
    def uv_line(us, vs, width=1.0):
        r = np.hypot(us, vs); t = np.arctan2(vs, us)
        for k in range(0, len(us) - 1, 20):
            wire(r[k:k + 21], t[k:k + 21], DEEP_SLATE, width)
    for g in np.linspace(-RMAX, RMAX, 17)[1:-1]:
        half = math.sqrt(RMAX ** 2 - g ** 2)
        sp = np.linspace(-half, half, 101)
        uv_line(np.full_like(sp, g), sp)
        uv_line(sp, np.full_like(sp, g))
    for k in range(8):
        seg = th[k * 25:(k + 1) * 25 + 1]
        wire(np.full_like(seg, RMAX), seg, DEEP_SLATE, 1.6)

    # sparse sample points on the manifold
    for r, t in rng.uniform([0.1, 0], [1.25, 2 * np.pi], (22, 2)):
        x, y, z = scr(surf(np.array([K * r]), np.array([t])))
        body.append(f'<circle cx="{x[0]:.1f}" cy="{y[0]:.1f}" r="2.4" fill="{DEEP_SLATE}" '
                    f'fill-opacity="{depth_op(z[0], zlo, zhi):.2f}"/>')

    # --- four data formats around the manifold, each linked to its own point on it -------------
    def link(x0, y0, r, t, col):
        x, y, _ = scr(surf(np.array([K * r]), np.array([t])))
        body.append(f'<path d="M{x0:.1f},{y0:.1f} L{x[0]:.1f},{y[0]:.1f}" stroke="{col}" stroke-opacity="0.6" '
                    f'stroke-width="1.2" stroke-dasharray="4 4" fill="none"/>')
        body.append(f'<circle cx="{x[0]:.1f}" cy="{y[0]:.1f}" r="6" fill="{col}" stroke="#fff" stroke-width="2"/>')

    def fit(q, box):
        x, y, w, h = box
        mn, mx = q[:, :2].min(0), q[:, :2].max(0)
        sc = min(w / (mx[0] - mn[0]), h / (mx[1] - mn[1]))
        return lambda p: (x + w / 2 + sc * (p[..., 0] - (mn[0] + mx[0]) / 2),
                          y + h / 2 - sc * (p[..., 1] - (mn[1] + mx[1]) / 2))

    def line3(P, tf, Rg, col, op, wdt=1.0):
        xs, ys = tf(P @ Rg.T)
        body.append(f'<polyline points="{poly(xs, ys)}" fill="none" stroke="{col}" stroke-opacity="{op:.2f}" '
                    f'stroke-width="{wdt}" stroke-linecap="round"/>')

    # (a) geometric data, surface mesh: a smooth closed shape drawn as a parametric wireframe
    def blob(a_, b_):      # a_ in [0, pi], b_ in [0, 2pi)
        rr = 1 + 0.07 * np.sin(2 * a_) * np.cos(2 * b_ + 0.5) + 0.06 * np.cos(a_)
        return np.stack([1.15 * rr * np.sin(a_) * np.cos(b_), 0.85 * rr * np.sin(a_) * np.sin(b_),
                         0.95 * rr * np.cos(a_)], -1)
    Rb = rot(-1.25, 0.0, 0.5)
    A, B = np.meshgrid(np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 80))
    tf = fit(blob(A, B).reshape(-1, 3) @ Rb.T, (46, 40, 150, 128))
    def mesh_line(P):
        xs, ys = tf(P @ Rb.T)
        z = (P @ Rb.T)[:, 2]
        for k in range(0, len(P) - 1, 6):
            seg = slice(k, k + 7)
            op = 0.18 + 0.5 * (z[seg].mean() + 1.2) / 2.4
            body.append(f'<polyline points="{poly(xs[seg], ys[seg])}" fill="none" stroke="{DEEP_SLATE}" '
                        f'stroke-opacity="{op:.2f}" stroke-width="0.9"/>')
    for a_ in np.linspace(0, np.pi, 13)[1:-1]:
        mesh_line(blob(np.full(97, a_), np.linspace(0, 2 * np.pi, 97)))
    for b_ in np.linspace(0, 2 * np.pi, 25)[:-1]:
        mesh_line(blob(np.linspace(0, np.pi, 49), np.full(49, b_)))
    link(150, 168, 1.0, 2.55, DEEP_SLATE)

    # (b) geometric data, point cloud: samples on a smooth surface of revolution (vase-like part)
    n = 1600
    h_ = rng.uniform(0, 1, n); t_ = rng.uniform(0, 2 * np.pi, n)
    rr = 0.42 + 0.30 * np.sin(np.pi * (0.15 + 0.95 * h_)) ** 2 - 0.12 * h_ + 0.10 * np.exp(-((h_ - 0.92) / 0.06) ** 2)
    P = np.stack([rr * np.cos(t_), rr * np.sin(t_), 1.5 * h_], -1)
    Rp = rot(-1.35, 0.0, 0.4)
    q = P @ Rp.T
    tf = fit(q, (786, 34, 140, 136))
    zn = (q[:, 2] - q[:, 2].min()) / (np.ptp(q[:, 2]) + 1e-9)
    for i in np.argsort(q[:, 2]):
        x, y = tf(q[i])
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.1" fill="{DEEP_SLATE}" fill-opacity="{0.2 + 0.7 * zn[i]:.2f}"/>')
    link(800, 150, 1.05, 0.25, DEEP_SLATE)

    # (c) functional data, signals: three stacked time series sharing a time axis
    bx, by, bw = 40, 440, 190
    ts = np.linspace(0, 1, 160)
    sigs = (0.55 * np.sin(2 * np.pi * 2.2 * ts) * np.exp(-1.2 * ts) + 0.18 * np.sin(2 * np.pi * 9 * ts),
            0.5 * np.tanh(6 * (ts - 0.45)) + 0.12 * np.sin(2 * np.pi * 6 * ts),
            0.45 * np.exp(-((ts - 0.35) / 0.08) ** 2) - 0.35 * np.exp(-((ts - 0.7) / 0.06) ** 2) + 0.08 * np.sin(2 * np.pi * 13 * ts))
    for k, (sg, col) in enumerate(zip(sigs, (WINE, DUSTY_ROSE, WINE))):
        y0 = by + 22 + 42 * k
        body.append(f'<path d="M{bx},{y0} H{bx + bw}" stroke="{MIST}" stroke-width="0.8"/>')
        body.append(f'<polyline points="{poly(bx + bw * ts, y0 - 30 * sg)}" fill="none" stroke="{col}" '
                    f'stroke-width="1.6" stroke-linejoin="round" stroke-opacity="0.9"/>')
    body.append(f'<path d="M{bx},{by - 4} V{by + 120}" stroke="{MIST}" stroke-width="0.8"/>')
    link(bx + bw, by + 22, 1.15, 3.75, WINE)

    # (d) functional data, spatial field: a gridded field on a tilted plane, with contour lines
    Rf = rot(-1.0, 0.0, -0.45)
    gx = np.linspace(-1, 1, 23)
    def fld(x, y):
        return (np.exp(-((x + 0.3) ** 2 + (y - 0.25) ** 2) / 0.18) - 0.8 * np.exp(-((x - 0.45) ** 2 + (y + 0.35) ** 2) / 0.12))
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.0]])
    tf = fit(corners @ Rf.T, (742, 448, 190, 120))
    for i in range(len(gx) - 1):
        for j in range(len(gx) - 1):
            xm, ym = (gx[i] + gx[i + 1]) / 2, (gx[j] + gx[j + 1]) / 2
            val = fld(xm, ym)
            col = WINE if val > 0 else DEEP_SLATE
            cell = np.array([[gx[i], gx[j], 0], [gx[i + 1], gx[j], 0], [gx[i + 1], gx[j + 1], 0], [gx[i], gx[j + 1], 0]])
            xs, ys = tf(cell @ Rf.T)
            op = 0.06 + 0.7 * min(1, abs(val))
            body.append(f'<polygon points="{poly(xs, ys)}" fill="{col}" fill-opacity="{op:.2f}" '
                        f'stroke="{col}" stroke-opacity="{op:.2f}" stroke-width="0.3"/>')
    xs, ys = tf(np.vstack([corners, corners[:1]]) @ Rf.T)
    body.append(f'<polyline points="{poly(xs, ys)}" fill="none" stroke="{DEEP_SLATE}" stroke-opacity="0.6" stroke-width="1"/>')
    link(float(xs[3]) + 0, float(ys[3]), 1.0, 5.55, WINE)

    title = "Geometric and functional data on a curved latent manifold"
    desc = ("Line drawing of a gently curved parametric surface standing for a latent manifold. Around it, four "
            "kinds of data are each linked to a point on the surface: a wireframe surface mesh and a point cloud "
            "(geometric data), and a set of time-series signals and a gridded spatial field (functional data).")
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
