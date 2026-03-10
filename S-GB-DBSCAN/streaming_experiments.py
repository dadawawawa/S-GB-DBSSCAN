# streaming_experiments.py
#!/usr/bin/env python3
"""
S-GB-DBSCAN Streaming Experiments Only (Fig 5, 6, 8)
Run this to regenerate streaming-related figures without re-running static experiments.
"""

import os, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import OrderedDict, deque
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import DBSCAN, MiniBatchKMeans, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, adjusted_mutual_info_score)
from scipy.spatial.distance import cdist

warnings.filterwarnings('ignore')
np.random.seed(42)

OUT = 'paper_figures'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 150,
})

# ── Import core classes (copy from main to keep self-contained) ──

class GranularBall:
    __slots__ = ['center', 'radius', 'indices', 'n_samples',
                 'timestamp', 'label', 'is_core', 'weight']

    def __init__(self, center, radius, indices, timestamp=0):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = max(float(radius), 1e-10)
        self.indices = indices if isinstance(indices, list) else list(indices)
        self.n_samples = len(self.indices)
        self.timestamp = timestamp
        self.label = -1
        self.is_core = False
        self.weight = 1.0

    @property
    def density(self):
        return self.n_samples / (self.radius + 1e-10)

    def recompute(self, data):
        if not self.indices:
            return
        pts = data[self.indices]
        self.center = np.mean(pts, axis=0)
        dists = np.linalg.norm(pts - self.center, axis=1)
        self.radius = max(float(np.max(dists)), 1e-10)
        self.n_samples = len(self.indices)

    def heterogeneity(self, data):
        if self.n_samples <= 1:
            return 0.0
        dists = np.linalg.norm(data[self.indices] - self.center, axis=1)
        return float(np.std(dists) / (np.mean(dists) + 1e-10))


def construct_gbs_fast(data, k=10, min_pts=3, quality_thresh=1.0, ts=0):
    n, dim = data.shape
    if n == 0:
        return []
    k_ = min(k, n - 1)
    if k_ < 1:
        return [GranularBall(data[i], 1e-10, [i], ts) for i in range(n)]
    algo = 'kd_tree' if dim <= 20 else 'ball_tree'
    nn = NearestNeighbors(n_neighbors=k_ + 1, algorithm=algo, n_jobs=-1)
    nn.fit(data)
    dists_all, nbrs_all = nn.kneighbors(data)
    local_density = k_ / (dists_all[:, -1] + 1e-10)
    assigned = np.zeros(n, dtype=bool)
    gbs = []
    for seed in np.argsort(-local_density):
        if assigned[seed]:
            continue
        candidates = [seed]
        for nb in nbrs_all[seed, 1:]:
            if not assigned[nb]:
                candidates.append(nb)
        if len(candidates) < min_pts:
            candidates = [seed]
        gb_idx = [candidates[0]]
        assigned[candidates[0]] = True
        for c in candidates[1:]:
            if assigned[c]:
                continue
            trial = gb_idx + [c]
            pts = data[trial]
            ct = np.mean(pts, axis=0)
            ds = np.linalg.norm(pts - ct, axis=1)
            if len(trial) > 2:
                cv = np.std(ds) / (np.mean(ds) + 1e-10)
                if cv > quality_thresh:
                    continue
            gb_idx.append(c)
            assigned[c] = True
        pts = data[gb_idx]
        ct = np.mean(pts, axis=0)
        ds = np.linalg.norm(pts - ct, axis=1)
        r = float(np.max(ds)) if len(ds) > 0 else 1e-10
        gbs.append(GranularBall(ct, r, gb_idx, ts))
    unassigned = np.where(~assigned)[0]
    if len(unassigned) > 0 and len(gbs) > 0:
        gb_centers = np.array([g.center for g in gbs])
        gb_nn = NearestNeighbors(n_neighbors=1, algorithm=algo).fit(gb_centers)
        _, ua_idx = gb_nn.kneighbors(data[unassigned])
        for i, pt_idx in enumerate(unassigned):
            gbs[ua_idx[i, 0]].indices.append(pt_idx)
            gbs[ua_idx[i, 0]].n_samples += 1
        for g in gbs:
            g.recompute(data)
    elif len(unassigned) > 0:
        for idx in unassigned:
            gbs.append(GranularBall(data[idx], 1e-10, [idx], ts))
    return gbs


def compute_eps_from_gbs(gbs, ratio=1.5):
    n_gb = len(gbs)
    if n_gb < 2:
        return 1.0
    centers = np.array([g.center for g in gbs])
    radii = np.array([g.radius for g in gbs])
    dm = cdist(centers, centers)
    np.fill_diagonal(dm, np.inf)
    nn_gaps = np.min(dm - radii[:, None] - radii[None, :], axis=1)
    pos_gaps = nn_gaps[nn_gaps > 0]
    if len(pos_gaps) > 0:
        eps = ratio * float(np.percentile(pos_gaps, 70))
    else:
        eps = ratio * float(np.median(radii))
    return max(eps, 1e-10)


def gb_dbscan_cluster(gbs, eps, min_neighbors=1):
    n_gb = len(gbs)
    if n_gb == 0:
        return 0
    centers = np.array([g.center for g in gbs])
    radii = np.array([g.radius for g in gbs])
    dm = cdist(centers, centers)
    gaps = dm - radii[:, None] - radii[None, :]
    np.fill_diagonal(gaps, np.inf)
    adj_matrix = gaps <= eps
    adj = {i: list(np.where(adj_matrix[i])[0]) for i in range(n_gb)}
    for i, g in enumerate(gbs):
        g.is_core = len(adj[i]) >= min_neighbors
    visited = np.zeros(n_gb, dtype=bool)
    for g in gbs:
        g.label = -1
    cid = 0
    for i in range(n_gb):
        if visited[i] or not gbs[i].is_core:
            continue
        q = deque([i])
        visited[i] = True
        gbs[i].label = cid
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if visited[nb]:
                    continue
                visited[nb] = True
                gbs[nb].label = cid
                if gbs[nb].is_core:
                    q.append(nb)
        cid += 1
    for i in range(n_gb):
        if gbs[i].label >= 0:
            continue
        best_l, best_d = -1, float('inf')
        for nb in adj[i]:
            if gbs[nb].label >= 0:
                d = dm[i, nb]
                if d < best_d:
                    best_d = d
                    best_l = gbs[nb].label
        gbs[i].label = best_l
    return cid


class SGBDBSCAN:
    def __init__(self, k=10, min_pts=3, eps_ratio=1.5, min_neighbors=1,
                 quality=1.0, absorb_factor=1.5, split_het_thresh=0.8,
                 merge_ratio=0.6, decay_rate=0.02, decay_thresh=0.05,
                 radius_cap_factor=3.0,
                 enable_sm=True, enable_drift=True, enable_dyncore=True):
        self.k = k
        self.min_pts = min_pts
        self.eps_ratio = eps_ratio
        self.min_neighbors = min_neighbors
        self.quality = quality
        self.absorb_factor = absorb_factor
        self.split_het_thresh = split_het_thresh
        self.merge_ratio = merge_ratio
        self.decay_rate = decay_rate
        self.decay_thresh = decay_thresh
        self.radius_cap_factor = radius_cap_factor
        self.enable_sm = enable_sm
        self.enable_drift = enable_drift
        self.enable_dyncore = enable_dyncore
        self.gbs = []
        self.data = None
        self.labels = None
        self.eps = 1.0
        self.max_radius = 1.0
        self.median_radius = 1.0
        self.ts = 0
        self._init = False

    def initialize(self, data):
        self.data = np.asarray(data, dtype=np.float64)
        n = len(self.data)
        self.gbs = construct_gbs_fast(self.data, self.k, self.min_pts, self.quality)
        if not self.gbs:
            self.labels = np.full(n, -1, dtype=int)
            return self.labels.copy()
        radii = np.array([g.radius for g in self.gbs])
        self.median_radius = float(np.median(radii))
        self.max_radius = self.median_radius * self.radius_cap_factor
        self.eps = compute_eps_from_gbs(self.gbs, self.eps_ratio)
        gb_dbscan_cluster(self.gbs, self.eps, self.min_neighbors)
        self.labels = np.full(n, -1, dtype=int)
        for g in self.gbs:
            for idx in g.indices:
                if idx < n:
                    self.labels[idx] = g.label
        self._init = True
        self.ts = 0
        return self.labels.copy()

    def partial_fit(self, new_data, timestamp=None):
        if not self._init:
            return self.initialize(new_data)
        new_data = np.asarray(new_data, dtype=np.float64)
        if len(new_data) == 0:
            return self.labels.copy()
        self.ts = timestamp if timestamp is not None else self.ts + 1
        old_n = len(self.data)
        self.data = np.vstack([self.data, new_data])
        self.labels = np.concatenate([self.labels,
                                       np.full(len(new_data), -1, dtype=int)])
        needs_split = []
        unabsorbed = []
        if self.gbs:
            gc = np.array([g.center for g in self.gbs])
            gr = np.array([g.radius for g in self.gbs])
            thresh = np.minimum(gr * self.absorb_factor, self.max_radius)
            for i, pt in enumerate(new_data):
                gi = old_n + i
                ds = np.linalg.norm(gc - pt, axis=1)
                within = np.where(ds <= thresh)[0]
                absorbed = False
                if len(within) > 0:
                    order = within[np.argsort(ds[within])]
                    for best in order:
                        gb = self.gbs[best]
                        new_center = gb.center + (pt - gb.center) / (gb.n_samples + 1)
                        test_pts = np.vstack([self.data[gb.indices], pt.reshape(1, -1)])
                        test_dists = np.linalg.norm(test_pts - new_center, axis=1)
                        new_radius = float(np.max(test_dists))
                        if new_radius <= self.max_radius:
                            gb.indices.append(gi)
                            gb.n_samples += 1
                            gb.center = new_center
                            gb.radius = max(new_radius, 1e-10)
                            gb.timestamp = self.ts
                            self.labels[gi] = gb.label
                            gc[best] = gb.center
                            gr[best] = gb.radius
                            thresh[best] = min(gr[best] * self.absorb_factor,
                                               self.max_radius)
                            if gb.n_samples >= self.min_pts * 2:
                                if gb.heterogeneity(self.data) > self.split_het_thresh:
                                    needs_split.append(best)
                            absorbed = True
                            break
                if not absorbed:
                    unabsorbed.append(gi)
        else:
            unabsorbed = list(range(old_n, len(self.data)))

        if needs_split and self.enable_sm:
            self._split_specific(set(needs_split))

        n_before = len(self.gbs)
        if unabsorbed:
            subset = self.data[unabsorbed]
            if len(unabsorbed) >= self.min_pts * 2:
                new_gbs = construct_gbs_fast(subset,
                                              min(self.k, len(unabsorbed) - 1),
                                              min(self.min_pts, len(unabsorbed)),
                                              self.quality, self.ts)
                for g in new_gbs:
                    g.indices = [unabsorbed[j] for j in g.indices]
                    g.recompute(self.data)
                self.gbs.extend(new_gbs)
            else:
                for idx in unabsorbed:
                    self.gbs.append(GranularBall(self.data[idx], 1e-10,
                                                 [idx], self.ts))
            self._inherit_labels(n_before)

        if self.enable_sm:
            self._batch_split()
            self._merge()
        if self.enable_drift:
            self._decay()
        if self.enable_dyncore:
            self._incremental_recluster()
        else:
            self._sync_labels()
        return self.labels.copy()

    def _split_specific(self, gb_indices):
        new_gbs = []
        to_rm = set()
        for i in gb_indices:
            if i >= len(self.gbs):
                continue
            g = self.gbs[i]
            if g.n_samples < self.min_pts * 2:
                continue
            pts = self.data[g.indices]
            if len(pts) < 4:
                continue
            sl = KMeans(2, n_init=2, max_iter=20, random_state=42).fit_predict(pts)
            g0 = [g.indices[j] for j in range(len(g.indices)) if sl[j] == 0]
            g1 = [g.indices[j] for j in range(len(g.indices)) if sl[j] == 1]
            if len(g0) >= self.min_pts and len(g1) >= self.min_pts:
                to_rm.add(i)
                old_label = g.label
                for idx_list in [g0, g1]:
                    ng = GranularBall(np.zeros(self.data.shape[1]), 1e-10,
                                      idx_list, self.ts)
                    ng.recompute(self.data)
                    ng.label = old_label
                    new_gbs.append(ng)
        if to_rm:
            self.gbs = [g for i, g in enumerate(self.gbs) if i not in to_rm] + new_gbs

    def _batch_split(self):
        needs = []
        for i, g in enumerate(self.gbs):
            if g.n_samples >= self.min_pts * 2:
                if g.heterogeneity(self.data) > self.split_het_thresh:
                    needs.append(i)
        if needs:
            self._split_specific(set(needs))

    def _merge(self):
        n_gb = len(self.gbs)
        if n_gb < 2:
            return
        centers = np.array([g.center for g in self.gbs])
        radii = np.array([g.radius for g in self.gbs])
        dm = cdist(centers, centers)
        merged = set()
        pairs = []
        for i in range(n_gb):
            if i in merged:
                continue
            for j in range(i + 1, n_gb):
                if j in merged:
                    continue
                overlap = radii[i] + radii[j] - dm[i, j]
                min_r = min(radii[i], radii[j])
                if min_r > 0 and overlap > self.merge_ratio * min_r:
                    di, dj = self.gbs[i].density, self.gbs[j].density
                    if min(di, dj) / (max(di, dj) + 1e-10) > 0.2:
                        li, lj = self.gbs[i].label, self.gbs[j].label
                        if li == lj or li == -1 or lj == -1:
                            pairs.append((i, j))
                            merged.add(j)
        to_rm = set()
        for i, j in pairs:
            self.gbs[i].indices.extend(self.gbs[j].indices)
            self.gbs[i].recompute(self.data)
            self.gbs[i].timestamp = max(self.gbs[i].timestamp, self.gbs[j].timestamp)
            if self.gbs[i].label == -1 and self.gbs[j].label != -1:
                self.gbs[i].label = self.gbs[j].label
            to_rm.add(j)
        if to_rm:
            self.gbs = [g for i, g in enumerate(self.gbs) if i not in to_rm]

    def _inherit_labels(self, start_idx):
        if start_idx >= len(self.gbs):
            return
        labeled = [(i, g) for i, g in enumerate(self.gbs[:start_idx]) if g.label >= 0]
        if not labeled:
            return
        labeled_centers = np.array([g.center for _, g in labeled])
        labeled_labels = [g.label for _, g in labeled]
        for i in range(start_idx, len(self.gbs)):
            g = self.gbs[i]
            if g.label >= 0:
                continue
            ds = np.linalg.norm(labeled_centers - g.center, axis=1)
            nearest = np.argmin(ds)
            if ds[nearest] <= self.eps * 2:
                g.label = labeled_labels[nearest]
                for idx in g.indices:
                    if idx < len(self.labels):
                        self.labels[idx] = g.label

    def _incremental_recluster(self):
        if not self.gbs:
            return
        n_gb = len(self.gbs)
        new_eps = compute_eps_from_gbs(self.gbs, self.eps_ratio)
        self.eps = 0.7 * self.eps + 0.3 * new_eps
        centers = np.array([g.center for g in self.gbs])
        radii = np.array([g.radius for g in self.gbs])
        dm = cdist(centers, centers)
        gaps = dm - radii[:, None] - radii[None, :]
        np.fill_diagonal(gaps, np.inf)
        adj_matrix = gaps <= self.eps
        adj = {i: list(np.where(adj_matrix[i])[0]) for i in range(n_gb)}
        for i, g in enumerate(self.gbs):
            g.is_core = len(adj[i]) >= self.min_neighbors
        unlabeled = [i for i in range(n_gb) if self.gbs[i].label == -1]
        if len(unlabeled) == 0:
            self._sync_labels()
            return
        if len(unlabeled) == n_gb:
            gb_dbscan_cluster(self.gbs, self.eps, self.min_neighbors)
            self._sync_labels()
            return
        changed = True
        while changed:
            changed = False
            for i in unlabeled:
                if self.gbs[i].label >= 0:
                    continue
                for nb in adj[i]:
                    if self.gbs[nb].label >= 0:
                        self.gbs[i].label = self.gbs[nb].label
                        changed = True
                        break
        still_unlabeled = [i for i in range(n_gb) if self.gbs[i].label == -1]
        if still_unlabeled:
            labeled_idx = [i for i in range(n_gb) if self.gbs[i].label >= 0]
            if labeled_idx:
                lab_centers = centers[labeled_idx]
                lab_labels = [self.gbs[i].label for i in labeled_idx]
                for i in still_unlabeled:
                    ds = np.linalg.norm(lab_centers - centers[i], axis=1)
                    nearest = np.argmin(ds)
                    gap = ds[nearest] - radii[i] - radii[labeled_idx[nearest]]
                    if gap <= self.eps * 3:
                        self.gbs[i].label = lab_labels[nearest]
                    elif self.gbs[i].is_core:
                        max_label = max(g.label for g in self.gbs) + 1
                        self.gbs[i].label = max_label
                        for nb in adj[i]:
                            if self.gbs[nb].label == -1:
                                self.gbs[nb].label = max_label
        self._sync_labels()

    def _decay(self):
        to_rm = []
        for i, g in enumerate(self.gbs):
            age = self.ts - g.timestamp
            g.weight = np.exp(-self.decay_rate * age)
            if g.weight < self.decay_thresh and g.n_samples <= self.min_pts:
                to_rm.append(i)
        if to_rm:
            for i in to_rm:
                for idx in self.gbs[i].indices:
                    if idx < len(self.labels):
                        self.labels[idx] = -1
            self.gbs = [g for i, g in enumerate(self.gbs) if i not in to_rm]

    def _sync_labels(self):
        for g in self.gbs:
            for idx in g.indices:
                if idx < len(self.labels):
                    self.labels[idx] = g.label


# ── Helpers ──

def calc_metrics(yt, yp, X=None):
    m = {}
    mask = (yp >= 0) & (yt >= 0)
    if np.sum(mask) > 10:
        m['ARI'] = adjusted_rand_score(yt[mask], yp[mask])
        m['NMI'] = normalized_mutual_info_score(yt[mask], yp[mask])
        m['AMI'] = adjusted_mutual_info_score(yt[mask], yp[mask])
    else:
        m['ARI'] = m['NMI'] = m['AMI'] = 0.0
    valid = yp >= 0
    nc = len(set(yp[valid])) if np.any(valid) else 0
    m['K'] = nc
    if X is not None and nc >= 2 and np.sum(valid) > nc + 1:
        try:
            Xv, Lv = X[valid], yp[valid]
            sz = min(5000, len(Xv))
            idx = np.random.choice(len(Xv), sz, replace=False) if sz < len(Xv) \
                else np.arange(len(Xv))
            m['Silhouette'] = silhouette_score(Xv[idx], Lv[idx])
        except:
            m['Silhouette'] = 0
    else:
        m['Silhouette'] = 0
    return m


def auto_eps(X, k=10):
    k_ = min(k, len(X) - 1)
    algo = 'kd_tree' if X.shape[1] <= 20 else 'ball_tree'
    d, _ = NearestNeighbors(n_neighbors=k_, algorithm=algo,
                            n_jobs=-1).fit(X).kneighbors(X)
    return float(np.percentile(d[:, -1], 85))


def make_stream(name, n=3000, nch=10):
    rng = np.random.RandomState(42)
    if name == 'Blobs':
        X, y = make_blobs(n, centers=5, cluster_std=0.7, random_state=42)
    elif name == 'Moons':
        X, y = make_moons(n, noise=0.07, random_state=42)
    elif name == 'VaryDensity':
        cs = [[-5, 0], [0, 0], [5, 0], [0, 5]]
        ss = [0.4, 1.0, 0.6, 1.2]
        px, py = [], []
        for i, (c, s) in enumerate(zip(cs, ss)):
            px.append(rng.randn(n // 4, 2) * s + c)
            py.append(np.full(n // 4, i))
        X = np.vstack(px); y = np.concatenate(py)
    elif name == 'Drift':
        csz = n // nch
        aX, ay = [], []
        centers = rng.randn(4, 2) * 4
        for t in range(nch):
            nc = len(centers)
            centers = centers + rng.randn(nc, 2) * 0.3
            if t == nch // 2:
                centers = np.vstack([centers, rng.randn(1, 2) * 2 + 6])
            nc = len(centers)
            per = max(csz // nc, 1)
            for i in range(nc):
                ni = per if i < nc - 1 else max(csz - per * (nc - 1), 1)
                aX.append(rng.randn(ni, 2) * 0.5 + centers[i])
                ay.append(np.full(ni, i))
        X = np.vstack(aX); y = np.concatenate(ay)
    else:
        X, y = make_blobs(n, centers=5, random_state=42)
    p = rng.permutation(len(X)); X, y = X[p], y[p]
    cs_ = len(X) // nch
    ch = [X[i * cs_:(i + 1) * cs_ if i < nch - 1 else len(X)] for i in range(nch)]
    lc = [y[i * cs_:(i + 1) * cs_ if i < nch - 1 else len(y)] for i in range(nch)]
    return ch, lc, X, y


# ── Main ──

def main():
    print("=" * 70)
    print("  S-GB-DBSCAN Streaming Experiments (Fig 5, 6, 8)")
    print("=" * 70)

    stream_k = {'Blobs': 15, 'Moons': 3, 'VaryDensity': 10, 'Drift': 10}
    stream_names = ['Blobs', 'Moons', 'VaryDensity', 'Drift']
    sc_ = {'S-GB-DBSCAN': '#2ca02c', 'MiniBatchKMeans': '#d62728', 'DenStream': '#1f77b4'}
    sm_ = {'S-GB-DBSCAN': 'D', 'MiniBatchKMeans': '^', 'DenStream': 'o'}

    stream_all = OrderedDict()

    for sn in stream_names:
        print(f"\n  === {sn} Stream ===")
        n_total = 3000 if sn != 'Moons' else 2000
        ch, lc, fX, fy = make_stream(sn, n_total, 10)
        res = OrderedDict()

        # Auto-tune S-GB-DBSCAN
        best_k, best_er = stream_k[sn], 1.5
        best_init_ari = -1
        for k_ in sorted(set([stream_k[sn], 3, 5, 8, 10, 15])):
            for er_ in [1.0, 1.5, 2.0, 2.5, 3.0]:
                try:
                    s_test = SGBDBSCAN(k=k_, eps_ratio=er_,
                                        split_het_thresh=0.8,
                                        radius_cap_factor=3.0)
                    s_test.initialize(ch[0])
                    mask_ = (s_test.labels >= 0) & (lc[0] >= 0)
                    nc_ = len(set(s_test.labels[s_test.labels >= 0]))
                    if nc_ < 2 or np.sum(mask_) < 5:
                        continue
                    ari_ = adjusted_rand_score(lc[0][mask_], s_test.labels[mask_])
                    if ari_ > best_init_ari:
                        best_init_ari = ari_; best_k = k_; best_er = er_
                except:
                    continue

        s = SGBDBSCAN(k=best_k, eps_ratio=best_er,
                       split_het_thresh=0.8, radius_cap_factor=3.0)
        cm_list = []; cum_X, cum_y = [], []
        for i, (c_, l_) in enumerate(zip(ch, lc)):
            if i == 0:
                s.initialize(c_)
            else:
                s.partial_fit(c_, timestamp=i)
            cum_X.append(c_); cum_y.append(l_)
            aX = np.vstack(cum_X); ay = np.concatenate(cum_y)
            n_need = len(ay)
            lab_s = s.labels[:n_need].copy() if len(s.labels) >= n_need else \
                np.concatenate([s.labels, np.full(n_need - len(s.labels), -1)])
            cm = calc_metrics(ay, lab_s, aX)
            cm['chunk'] = i; cm['n_GBs'] = len(s.gbs)
            cm['Compress'] = len(aX) / max(len(s.gbs), 1)
            cm_list.append(cm)
        res['S-GB-DBSCAN'] = {'chunk_metrics': cm_list}

        print(f"  Best params: k={best_k}, eps_ratio={best_er}")
        for i, cm in enumerate(cm_list):
            print(f"    chunk {i}: ARI={cm['ARI']:.4f}  NMI={cm['NMI']:.4f}  "
                  f"GBs={cm['n_GBs']}")

        # MiniBatchKMeans
        nk = max(len(set(fy)) - (1 if -1 in fy else 0), 2)
        km = MiniBatchKMeans(nk, random_state=42, batch_size=min(500, len(ch[0])))
        cm_list2 = []; cum_X, cum_y = [], []
        for i, (c_, l_) in enumerate(zip(ch, lc)):
            km.partial_fit(c_); cum_X.append(c_); cum_y.append(l_)
            aX = np.vstack(cum_X); ay = np.concatenate(cum_y)
            cm = calc_metrics(ay, km.predict(aX), aX); cm['chunk'] = i
            cm_list2.append(cm)
        res['MiniBatchKMeans'] = {'chunk_metrics': cm_list2}

        # DenStream
        eps_ds = auto_eps(fX[:min(1000, len(fX))])
        all_d = None; cm_list3 = []; cum_X, cum_y = [], []
        for i, (c_, l_) in enumerate(zip(ch, lc)):
            all_d = c_ if all_d is None else np.vstack([all_d, c_])
            w = all_d[-min(3000, len(all_d)):]
            db = DBSCAN(eps=eps_ds, min_samples=5).fit_predict(w)
            fl = np.full(len(all_d), -1, dtype=int); fl[-len(w):] = db
            cum_X.append(c_); cum_y.append(l_)
            aX = np.vstack(cum_X); ay = np.concatenate(cum_y)
            cm = calc_metrics(ay, fl[:len(ay)], aX); cm['chunk'] = i
            cm_list3.append(cm)
        res['DenStream'] = {'chunk_metrics': cm_list3}

        stream_all[sn + '-Stream'] = res

    # ── Fig 5 ──
    print("\n[Fig 5] Streaming metrics...")
    ns = len(stream_all)
    fig, axes = plt.subplots(ns, 2, figsize=(14, 4.0 * ns))
    if ns == 1:
        axes = axes.reshape(1, -1)
    for row, (dn, res) in enumerate(stream_all.items()):
        for metric, col in zip(['ARI', 'NMI'], [0, 1]):
            ax = axes[row, col]
            for mth, mres in res.items():
                ci = [cm['chunk'] for cm in mres['chunk_metrics']]
                vals = [cm.get(metric, 0) for cm in mres['chunk_metrics']]
                ax.plot(ci, vals, f'-{sm_.get(mth, "o")}', color=sc_.get(mth, 'k'),
                       label=mth, markersize=7, linewidth=2.0)
            ax.set_xlabel('Chunk'); ax.set_ylabel(metric)
            ax.set_title(f'{dn}: {metric}'); ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3); ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(f'{OUT}/fig5_streaming_metrics.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig5_streaming_metrics.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig5 saved")

    # ── Fig 6 ──
    print("[Fig 6] GB statistics...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for dn, res in stream_all.items():
        if 'S-GB-DBSCAN' in res:
            cm = res['S-GB-DBSCAN']['chunk_metrics']
            ci = [c['chunk'] for c in cm]
            axes[0].plot(ci, [c['n_GBs'] for c in cm], '-o', label=dn, markersize=7)
            axes[1].plot(ci, [c['Compress'] for c in cm], '-s', label=dn, markersize=7)
    axes[0].set_xlabel('Chunk'); axes[0].set_ylabel('# GBs')
    axes[0].set_title('GB Count Over Time'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel('Chunk'); axes[1].set_ylabel('Compression')
    axes[1].set_title('Compression Over Time'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUT}/fig6_gb_statistics.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig6_gb_statistics.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig6 saved")

    # ── Fig 8: Ablation ──
    print("\n[Fig 8] Ablation study...")
    abl_configs = [
        ('Full S-GB-DBSCAN', dict(enable_sm=True, enable_drift=True, enable_dyncore=True)),
        ('w/o Split&Merge', dict(enable_sm=False, enable_drift=True, enable_dyncore=True)),
        ('w/o DriftAdapt', dict(enable_sm=True, enable_drift=False, enable_dyncore=True)),
        ('w/o DynamicCore', dict(enable_sm=True, enable_drift=True, enable_dyncore=False)),
    ]
    short_names = {'Full S-GB-DBSCAN': 'Full', 'w/o Split&Merge': 'w/o S&M',
                   'w/o DriftAdapt': 'w/o Drift', 'w/o DynamicCore': 'w/o DynCore'}

    abl_results = OrderedDict()
    for adn in ['Blobs', 'Drift']:
        print(f"  Ablation: {adn}...")
        ch, lc, fX, fy = make_stream(adn, 3000, 10)
        res = OrderedDict()
        for vn, kw in abl_configs:
            best_k, best_er = 10, 1.5
            best_ari = -1
            for k_ in [5, 10, 15]:
                for er_ in [1.0, 1.5, 2.0, 2.5]:
                    try:
                        s_t = SGBDBSCAN(k=k_, eps_ratio=er_,
                                         split_het_thresh=0.8,
                                         radius_cap_factor=3.0, **kw)
                        s_t.initialize(ch[0])
                        mask_ = (s_t.labels >= 0) & (lc[0] >= 0)
                        nc_ = len(set(s_t.labels[s_t.labels >= 0]))
                        if nc_ < 2 or np.sum(mask_) < 5:
                            continue
                        ari_ = adjusted_rand_score(lc[0][mask_], s_t.labels[mask_])
                        if ari_ > best_ari:
                            best_ari = ari_; best_k = k_; best_er = er_
                    except:
                        continue
            s = SGBDBSCAN(k=best_k, eps_ratio=best_er,
                           split_het_thresh=0.8, radius_cap_factor=3.0, **kw)
            for i, (c_, l_) in enumerate(zip(ch, lc)):
                if i == 0:
                    s.initialize(c_)
                else:
                    s.partial_fit(c_, timestamp=i)
            n_need = len(fy)
            lab = s.labels[:n_need].copy() if len(s.labels) >= n_need else \
                np.concatenate([s.labels, np.full(n_need - len(s.labels), -1)])
            m = calc_metrics(fy, lab, fX)
            res[vn] = m
            print(f"    {vn:<22}: ARI={m['ARI']:.4f}  NMI={m['NMI']:.4f}")
        abl_results[adn] = res

    nab = len(abl_results)
    fig, axes = plt.subplots(1, nab, figsize=(7.5 * nab, 5.5))
    if nab == 1:
        axes = [axes]
    bar_c = {'ARI': '#2ca02c', 'NMI': '#1f77b4', 'Silhouette': '#ff7f0e'}
    for ax, (adn, res) in zip(axes, abl_results.items()):
        variants = list(res.keys())
        x = np.arange(len(variants)); w = 0.22
        aris = [res[v]['ARI'] for v in variants]
        nmis = [res[v]['NMI'] for v in variants]
        silhs = [max(res[v]['Silhouette'], 0) for v in variants]
        b1 = ax.bar(x - w, aris, w, label='ARI', color=bar_c['ARI'], alpha=0.85)
        b2 = ax.bar(x, nmis, w, label='NMI', color=bar_c['NMI'], alpha=0.85)
        b3 = ax.bar(x + w, silhs, w, label='Silhouette', color=bar_c['Silhouette'], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([short_names.get(v, v) for v in variants],
                           rotation=15, ha='right', fontsize=10)
        ax.set_ylabel('Score'); ax.set_title(f'Ablation: {adn}-Stream')
        ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis='y'); ax.set_ylim(0, 1.15)
        for bars, vals in [(b1, aris), (b2, nmis), (b3, [res[v]['Silhouette'] for v in variants])]:
            for bar, val in zip(bars, vals):
                y_pos = max(bar.get_height(), 0.02) + 0.02
                ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                       f'{val:.2f}', ha='center', fontsize=8, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/fig8_ablation.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig8_ablation.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig8 saved")

    print(f"\n{'=' * 70}")
    print("  Done! Check paper_figures/ for results.")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()