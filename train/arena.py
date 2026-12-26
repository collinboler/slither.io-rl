"""Real-scale slither.io arena: hundreds of snakes per arena, giants up to ~100k length.

Same physics, rewards and observation as SlitherSim, but every snake only interacts with its K nearest
snakes (distance from its head to any part of their body), like the real client only receives nearby
snakes. That turns the O(N^2 * P) collision/vision cost into O(N * K * P).
With K >= N-1 the result is identical to SlitherSim (checked by arena_check.py).
obs_v2=True (passed through to SlitherSim) appends the far block (sim.FAR_*), computed by SlitherSim.far_obs exactly over
ALL snakes and food of the env, not from the K-neighbour lists: those are refreshed only every nbr_every steps (at the
screen scale, N=480 R=14300 K=48, they missed ~1% of the window's known snakes: snakes that respawned since the last
refresh) and are capped at K (the densest spots had 45 snakes within NBR_MAX_DIST). far_obs finds the known pairs
itself from sector-occupancy integral images, every step, at a fraction of the v1 cost.
"""
import math
import torch

from sim import (SlitherSim, sector_of, VALUE_C, K as NSEC, R_NEAR, R_FAR, R_OWN, R_FOOD_NEAR, OWN_SKIP, BOOST_SP,
                 MIN_BOOST_S, MSCPS)

NBR_MAX_DIST = 3000.0  # neighbours further than this (to any body part) are ignored
CELL = 1500.0  # food grid cell; a snake looks at its own cell + the 8 around it (covers >= 1500 px)
CELL_CAP = 1024  # max food per cell considered; overflow is counted in self.cell_overflow


class ArenaSim(SlitherSim):
    def __init__(self, E, N, K=48, P=400, food_density=50e-6, F_dead=4096, R=6500.0, nbr_every=4, **kw):
        Rmax = max(R) if isinstance(R, (tuple, list)) else R
        F_nat = int(food_density * math.pi * Rmax ** 2)
        self.Kn, self.nbr_every = min(K, N - 1), nbr_every
        self.nbr = None
        self.Rmax = Rmax
        self.G = int(math.ceil(2 * Rmax / CELL)) + 1
        super().__init__(E, N, P=P, F_nat=F_nat, F_dead=F_dead, R=R, **kw)

    # ---------- food grid ----------
    def food_candidates(self):
        """For each snake: indices of food in the 3x3 grid cells around its head. -> idx[E,N,C], mask[E,N,C]"""
        E, N, G = self.E, self.N, self.G
        fx = ((self.food_pos[..., 0] + self.Rmax) / CELL).long().clamp(0, G - 1)
        fy = ((self.food_pos[..., 1] + self.Rmax) / CELL).long().clamp(0, G - 1)
        cid = torch.where(self.food_val > 0, fy * G + fx, torch.full_like(fx, G * G))
        order = cid.argsort(dim=1)
        counts = torch.zeros(E, G * G + 1, dtype=torch.long, device=self.dev).scatter_add_(1, cid, torch.ones_like(cid))
        start = torch.cumsum(counts, 1) - counts
        cmax = counts[:, : G * G].max().item()
        self.cell_overflow = int(cmax > CELL_CAP)
        cap = min(CELL_CAP, max(64, -(-cmax // 64) * 64))  # pad only to the busiest cell this step (multiple of 64)
        sx = ((self.head[..., 0] + self.Rmax) / CELL).long().clamp(0, G - 1)
        sy = ((self.head[..., 1] + self.Rmax) / CELL).long().clamp(0, G - 1)
        off = torch.tensor([-1, 0, 1], device=self.dev)
        cx = (sx[..., None, None] + off[None, None, None, :]).expand(E, N, 3, 3)
        cy = (sy[..., None, None] + off[None, None, :, None]).expand(E, N, 3, 3)
        inb = (cx >= 0) & (cx < G) & (cy >= 0) & (cy < G)
        c = torch.where(inb, cy * G + cx, torch.full_like(cx, G * G)).reshape(E, N * 9)
        st = start.gather(1, c).view(E, N, 9)
        cnt = torch.where(inb.view(E, N, 9), counts.gather(1, c).view(E, N, 9), 0).clamp(max=cap)
        ar = torch.arange(cap, device=self.dev)
        m = ar < cnt[..., None]  # E,N,9,CAP
        pos = torch.where(m, st[..., None] + ar, 0).view(E, N * 9 * cap)
        idx = order.gather(1, pos).view(E, N, 9 * cap)
        return idx, m.view(E, N, 9 * cap)

    def eat(self, eat_r):
        E, N = self.E, self.N
        idx, m = self.food_candidates()
        e = torch.arange(E, device=self.dev)[:, None, None]
        fp = self.food_pos[e, idx]  # E,N,C,2
        fv = self.food_val[e, idx]
        mult = VALUE_C * torch.where(idx >= self.F_nat, 1.0, self.food_scale)
        d = (self.head[:, :, None] - fp).norm(dim=-1)
        can = m & (d < eat_r[..., None]) & (fv > 0)
        key = torch.where(can, d, torch.full_like(d, 1e9))
        fmin = torch.full((E, self.F), 1e9, device=self.dev).scatter_reduce_(1, idx.view(E, -1), key.view(E, -1), "amin")
        win = can & (key <= fmin.gather(1, idx.view(E, -1)).view(E, N, -1))
        gain = (fv * mult * win).sum(-1)
        orb = (fv * mult * win * ((idx >= self.F_nat) & (idx < self.F_nat + self.F_dead))).sum(-1)
        eaten = fmin < 1e9
        return gain, orb, eaten

    # ---------- neighbour lists ----------
    def update_nbrs(self, pts, valid):
        E, N = self.E, self.N
        samp = pts[:, :, ::8]  # coarse body samples (incl. head)
        sv = valid[:, :, ::8]
        dmin = torch.empty(E, N, N, device=self.dev)
        B = 128
        for i0 in range(0, N, B):
            h = self.head[:, i0 : i0 + B]
            d = (h[:, :, None, None] - samp[:, None]).norm(dim=-1)  # E,b,N,S
            dmin[:, i0 : i0 + B] = torch.where(sv[:, None], d, torch.full_like(d, 1e9)).amin(-1)
        ar = torch.arange(N, device=self.dev)
        dmin[:, ar, ar] = 1e9
        self.nbr_d, self.nbr = dmin.topk(self.Kn, dim=-1, largest=False)
        self.nbr_t = self.t

    def _nbr(self, pts, valid):
        if self.nbr is None or self.t - self.nbr_t >= self.nbr_every:
            self.update_nbrs(pts, valid)
        e = torch.arange(self.E, device=self.dev)[:, None, None]
        npts = pts[e, self.nbr]  # E,N,K,P1,2
        ok = self.nbr_d < NBR_MAX_DIST
        nval = valid[e, self.nbr] & ok[..., None]
        return e, npts, nval, ok

    def encircle_potential(self, pts, valid):
        """For each learning snake: max over smaller neighbours of (fraction of 16 angular bins around their head
        that our body covers within a ring radius) * (their size in utility units). Returns [E, enc_slots]."""
        E, NP = self.E, self.enc_slots
        e = torch.arange(E, device=self.dev)[:, None, None]
        nb = self.nbr[:, :NP]
        th = self.head[e, nb]  # E,NP,K,2
        sct = self.sct(); sc = self.sc_of(sct)
        rel = pts[:, :NP, None] - th[:, :, :, None]  # E,NP,K,P1,2
        dist = rel.norm(dim=-1)
        ring = (250 + 60 * sc[e, nb])[..., None]
        inring = valid[:, :NP, None] & (dist < ring)
        b = torch.floor((torch.atan2(rel[..., 1], rel[..., 0]) + math.pi) / (2 * math.pi) * 16).long().clamp_(0, 15)
        cov = torch.zeros(*nb.shape, 16, device=self.dev).scatter_reduce_(3, b, inring.float(), "amax").mean(-1)
        St = self.S[e, nb]
        smaller = St < 0.8 * self.S[:, :NP, None]
        near = self.nbr_d[:, :NP] < 1500
        val = (self.U(St) - self.U(torch.full_like(St, 10.5))).clamp(min=0)
        self.last_cov = (cov * smaller * near).amax(-1)
        return (cov * val * smaller * near).amax(-1)

    def collide(self, pts, valid, sc):
        e, npts, nval, ok = self._nbr(pts, valid)
        d = (self.head[:, :, None, None] - npts).norm(dim=-1)  # E,N,K,P1
        thr = 14.5 * sc[e, self.nbr][..., None] + 8 * sc[:, :, None, None]
        hit_k = ((d < thr) & nval).any(-1)
        return torch.zeros(self.E, self.N, self.N, dtype=torch.bool, device=self.dev).scatter_(2, self.nbr, hit_k)

    # ---------- observation (mirrors SlitherSim.obs / bot.js) ----------
    def obs(self):
        E, N, P1, Kn = self.E, self.N, self.P + 1, self.Kn
        pts, valid = self.points()
        e, npts, nval, ok = self._nbr(pts, valid)
        sct = self.sct()
        sc = self.sc_of(sct)
        hx, hy = self.head[..., 0], self.head[..., 1]
        ang = self.ang

        def amax(sec, src, n):
            out = torch.zeros(E, N, NSEC, device=self.dev)
            return out.scatter_reduce_(2, sec.reshape(E, N, n), src.reshape(E, N, n), "amax")

        # enemy bodies (neighbours only)
        dx = npts[..., 0] - hx[:, :, None, None]
        dy = npts[..., 1] - hy[:, :, None, None]
        d = torch.sqrt(dx * dx + dy * dy)
        sec = sector_of(dx, dy, ang[:, :, None, None])
        ds = (d - 14.5 * sc[e, self.nbr][..., None]).clamp(min=0)
        near = torch.where(nval, (1 - ds / R_NEAR).clamp(0, 1), 0.0)
        far = torch.where(nval, (1 - ds / R_FAR).clamp(0, 1), 0.0)
        f_near, f_far = amax(sec, near, Kn * P1), amax(sec, far, Kn * P1)
        self.last_near = f_near.amax(-1)

        # own body
        odx = pts[..., 0] - hx[..., None]
        ody = pts[..., 1] - hy[..., None]
        ods = (torch.sqrt(odx * odx + ody * ody) - 14.5 * sc[..., None]).clamp(min=0)
        osec = sector_of(odx, ody, ang[..., None])
        mine = valid & (self.karange >= OWN_SKIP)[None, None]
        f_own = amax(osec, torch.where(mine, (1 - ods / R_OWN).clamp(0, 1), 0.0), P1)

        # neighbour heads
        nh = self.head[e, self.nbr]  # E,N,K,2
        hdx, hdy = nh[..., 0] - hx[..., None], nh[..., 1] - hy[..., None]
        hd = torch.sqrt(hdx * hdx + hdy * hdy)
        hsec = sector_of(hdx, hdy, ang[..., None])
        hprox = torch.where(ok, (1 - hd / R_FAR).clamp(0, 1), 0.0)
        to_me = torch.atan2(-hdy, -hdx)
        approach = torch.cos(self.ang[e, self.nbr] - to_me).clamp(min=0) * (self.sp[e, self.nbr] / BOOST_SP)
        bigger = hprox * torch.sigmoid(torch.log(self.S[e, self.nbr] / self.S[..., None]))
        f_head, f_threat, f_big = amax(hsec, hprox, Kn), amax(hsec, hprox * approach, Kn), amax(hsec, bigger, Kn)

        # food in the 3x3 grid cells around the head (every food within 1500 px is included)
        fidx, fm = self.food_candidates()
        fp = self.food_pos[torch.arange(E, device=self.dev)[:, None, None], fidx]
        fdx = fp[..., 0] - hx[..., None]
        fdy = fp[..., 1] - hy[..., None]
        fd = torch.sqrt(fdx * fdx + fdy * fdy)
        fsec = sector_of(fdx, fdy, ang[..., None])
        fv = torch.where(fm, self.food_val[torch.arange(E, device=self.dev)[:, None, None], fidx], 0.0)
        if self.food_vis is not None:  # only food in the client's food window (SlitherSim.food_known)
            fv = torch.where(self.food_known(fp[..., 0], fp[..., 1]), fv, 0.0)
        fnear = torch.where(fd < R_FOOD_NEAR, fv, 0.0)
        ffar = torch.where((fd >= R_FOOD_NEAR) & (fd < R_FAR), fv * (1 - fd / R_FAR), 0.0)
        food_n = torch.log1p(torch.zeros(E, N, NSEC, device=self.dev).scatter_add_(2, fsec, fnear) / 5)
        food_f = torch.log1p(torch.zeros(E, N, NSEC, device=self.dev).scatter_add_(2, fsec, ffar) / 20)

        # wall
        ra = ang[..., None] + self.kang
        ux, uy = ra.cos(), ra.sin()
        pu = hx[..., None] * ux + hy[..., None] * uy
        pp = (hx * hx + hy * hy)[..., None]
        t = -pu + torch.sqrt((pu * pu - (pp - self.Rv[:, None, None] ** 2)).clamp(min=0))
        f_wall = (1 - t / R_FAR).clamp(0, 1)

        r = self.head.norm(dim=-1)
        scal = torch.stack([
            torch.log(self.S) / 10, sc / 6, sct.float() / MSCPS, self.sp / BOOST_SP, self.q_boost[..., -1].float(),
            (self.S > MIN_BOOST_S).float(), 0.13 + 0.87 * ((7 - sc) / 6) ** 2,
            (1 - (self.Rv[:, None] - r) / R_FAR).clamp(0, 1), torch.sin(self.prev_off), torch.cos(self.prev_off)], -1)
        out = torch.cat([f_near, f_far, f_head, f_threat, f_big, food_n, food_f, f_wall, f_own, scal], -1)
        # far block (obs_v2): SlitherSim.far_obs over ALL snakes of the env, not the K-neighbour lists above
        return torch.cat([out, self.far_obs(pts, valid, sc)], -1) if self.obs_v2 else out
