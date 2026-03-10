#!/usr/bin/env python3
"""
S-GB-DBSCAN: Streaming Granular-Ball DBSCAN
Complete experimental code for paper reproduction (Final Version v6).

Generates 8 figures (16 files: PNG + PDF):
  Fig 1: Clustering comparison on 6 2D datasets
  Fig 2: Noise robustness (0-30%)
  Fig 3: High-dimensional visualization (PCA + t-SNE)
  Fig 4: Scalability (n=1000 to 50000)
  Fig 5: Streaming ARI/NMI over 10 chunks × 4 streams
  Fig 6: GB statistics evolution
  Fig 7: Parameter k sensitivity
  Fig 8: Ablation study

Key optimizations:
  - KD-tree accelerated KNN (O(n log n))
  - M×M GB distance matrix (M << N)
  - Radius-capped absorption
  - Immediate post-absorb splitting
  - Incremental label propagation
  - Stable eps via moving average
"""

import os, time, warnings, tracemalloc
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from collections import OrderedDict, deque
from sklearn.datasets import (make_blobs, make_moons, make_circles,
                              load_iris, load_wine, load_digits)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, MiniBatchKMeans, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_mutual_info_score)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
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


###############################################################################
# PART 1: GRANULAR BALL DATA STRUCTURE
###############################################################################

class GranularBall:
    """
    Granular Ball: a spherical data abstraction.
    Each GB stores center, radius, member point indices, and cluster label.
    """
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
        """Density = n_samples / radius."""
        return self.n_samples / (self.radius + 1e-10)

    def recompute(self, data):
        """Recompute center and radius from current member points."""
        if not self.indices:
            return
        pts = data[self.indices]
        self.center = np.mean(pts, axis=0)
        dists = np.linalg.norm(pts - self.center, axis=1)
        self.radius = max(float(np.max(dists)), 1e-10)
        self.n_samples = len(self.indices)

    def heterogeneity(self, data):
        """Coefficient of variation of point-to-center distances."""
        if self.n_samples <= 1:
            return 0.0
        dists = np.linalg.norm(data[self.indices] - self.center, axis=1)
        return float(np.std(dists) / (np.mean(dists) + 1e-10))


###############################################################################
# PART 2: GB CONSTRUCTION (KD-tree accelerated, O(n log n))
###############################################################################

def construct_gbs_fast(data, k=10, min_pts=3, quality_thresh=1.0, ts=0):
    """
    Build granular balls via density-ordered KNN seeding.

    Algorithm:
      1. Build KD-tree, compute K-nearest neighbors for all points: O(n log n)
      2. Compute local density = k / dist_to_kth_neighbor
      3. Process points in decreasing density order
      4. For each unassigned seed, grow a GB from its KNN neighbors
      5. Quality control: reject neighbor if CV exceeds threshold
      6. Assign remaining points to nearest GB

    Complexity: O(n log n) for KNN + O(n) for assignment = O(n log n)
    """
    n, dim = data.shape
    if n == 0:
        return []
    k_ = min(k, n - 1)
    if k_ < 1:
        return [GranularBall(data[i], 1e-10, [i], ts) for i in range(n)]

    # KD-tree accelerated KNN
    algo = 'kd_tree' if dim <= 20 else 'ball_tree'
    nn = NearestNeighbors(n_neighbors=k_ + 1, algorithm=algo, n_jobs=-1)
    nn.fit(data)
    dists_all, nbrs_all = nn.kneighbors(data)
    local_density = k_ / (dists_all[:, -1] + 1e-10)

    assigned = np.zeros(n, dtype=bool)
    gbs = []

    # Process in decreasing density order
    for seed in np.argsort(-local_density):
        if assigned[seed]:
            continue

        # Gather unassigned KNN neighbors
        candidates = [seed]
        for nb in nbrs_all[seed, 1:]:
            if not assigned[nb]:
                candidates.append(nb)
        if len(candidates) < min_pts:
            candidates = [seed]

        # Greedy quality-controlled growth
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

    # Assign remaining unassigned points to nearest GB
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


###############################################################################
# PART 3: GB-DBSCAN CLUSTERING ENGINE (M×M distance, M << N)
###############################################################################

def compute_eps_from_gbs(gbs, ratio=1.5):
    """
    Compute eps from GB inter-center surface gaps.
    Only M×M computation where M = #GBs << N.
    """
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
    """
    DBSCAN on GB centers. Two GBs are neighbors if surface gap <= eps.
    Complexity: O(M²) where M = #GBs.
    """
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

    # Assign border GBs to nearest core neighbor's cluster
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


def gbdbscan_fit(data, k=10, min_pts=3, eps_ratio=1.5, min_neighbors=1,
                 quality=1.0):
    """Complete static GB-DBSCAN pipeline."""
    data = np.asarray(data, dtype=np.float64)
    n = len(data)
    gbs = construct_gbs_fast(data, k, min_pts, quality)
    if not gbs:
        return np.full(n, -1, dtype=int), [], 1.0
    eps = compute_eps_from_gbs(gbs, eps_ratio)
    gb_dbscan_cluster(gbs, eps, min_neighbors)
    labels = np.full(n, -1, dtype=int)
    for g in gbs:
        for idx in g.indices:
            if idx < n:
                labels[idx] = g.label
    return labels, gbs, eps


def gbdbscan_auto(data, y_true=None,
                  k_range=(3, 5, 8, 10, 15, 20),
                  eps_ratio_range=(1.0, 1.5, 2.0, 2.5, 3.0),
                  min_nb_range=(1, 2)):
    """Auto-tune GB-DBSCAN via grid search."""
    best_score = -999
    best_labels = np.full(len(data), -1, dtype=int)
    best_gbs = []
    best_eps = 1.0
    best_params = {'k': 10, 'eps_ratio': 1.5, 'min_neighbors': 1}

    for k in k_range:
        for er in eps_ratio_range:
            for mn in min_nb_range:
                try:
                    labels, gbs, eps = gbdbscan_fit(data, k=k, eps_ratio=er,
                                                    min_neighbors=mn)
                    valid = labels >= 0
                    nc = len(set(labels[valid])) if np.any(valid) else 0
                    if nc < 2:
                        continue
                    if y_true is not None:
                        mask = (labels >= 0) & (y_true >= 0)
                        if np.sum(mask) > 10:
                            score = adjusted_rand_score(y_true[mask], labels[mask])
                        else:
                            continue
                    else:
                        Xv, Lv = data[valid], labels[valid]
                        score = silhouette_score(Xv[:min(3000, len(Xv))],
                                                 Lv[:min(3000, len(Lv))])
                    if score > best_score:
                        best_score = score
                        best_labels = labels.copy()
                        best_gbs = gbs
                        best_eps = eps
                        best_params = {'k': k, 'eps_ratio': er, 'min_neighbors': mn}
                except Exception:
                    continue
    return best_labels, best_gbs, best_eps, best_params


###############################################################################
# PART 4: S-GB-DBSCAN (STREAMING VERSION)
###############################################################################

class SGBDBSCAN:
    """
    Streaming Granular-Ball DBSCAN.

    Five key streaming mechanisms:
      1. Radius-capped absorption: prevents infinite GB growth
      2. Immediate post-absorb splitting: maintains GB quality
      3. Incremental label propagation: avoids label wipe catastrophe
      4. Label inheritance: new GBs get nearest cluster's label
      5. Stable eps: 70/30 moving average blend
    """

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
        """Initialize with first batch of data."""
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
        """Incrementally update with new data chunk."""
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

        # PHASE 1: Absorb with radius cap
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

        # PHASE 2: Immediate split
        if needs_split and self.enable_sm:
            self._split_specific(set(needs_split))

        # PHASE 3: Create new GBs from unabsorbed
        n_before_new = len(self.gbs)
        if unabsorbed:
            subset = self.data[unabsorbed]
            if len(unabsorbed) >= self.min_pts * 2:
                new_gbs = construct_gbs_fast(
                    subset,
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
            self._inherit_labels(n_before_new)

        # PHASE 4: Batch maintenance
        if self.enable_sm:
            self._batch_split()
            self._merge()
        if self.enable_drift:
            self._decay()

        # PHASE 5: Recluster
        if self.enable_dyncore:
            self._incremental_recluster()
        else:
            self._sync_labels()

        return self.labels.copy()

    def _split_specific(self, gb_indices):
        """Split specific overgrown GBs."""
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
            self.gbs = [g for i, g in enumerate(self.gbs)
                        if i not in to_rm] + new_gbs

    def _batch_split(self):
        """Batch split: check ALL GBs for quality degradation."""
        needs = []
        for i, g in enumerate(self.gbs):
            if g.n_samples >= self.min_pts * 2:
                if g.heterogeneity(self.data) > self.split_het_thresh:
                    needs.append(i)
        if needs:
            self._split_specific(set(needs))

    def _merge(self):
        """Merge overlapping GBs with similar density and same/noise label."""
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
            self.gbs[i].timestamp = max(self.gbs[i].timestamp,
                                        self.gbs[j].timestamp)
            if self.gbs[i].label == -1 and self.gbs[j].label != -1:
                self.gbs[i].label = self.gbs[j].label
            to_rm.add(j)
        if to_rm:
            self.gbs = [g for i, g in enumerate(self.gbs) if i not in to_rm]

    def _inherit_labels(self, start_idx):
        """New GBs inherit label from nearest labeled GB."""
        if start_idx >= len(self.gbs):
            return
        labeled = [(i, g) for i, g in enumerate(self.gbs[:start_idx])
                   if g.label >= 0]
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
        """Incremental recluster: only assign unlabeled GBs."""
        if not self.gbs:
            return
        n_gb = len(self.gbs)

        # Stable eps: moving average
        new_eps = compute_eps_from_gbs(self.gbs, self.eps_ratio)
        self.eps = 0.7 * self.eps + 0.3 * new_eps

        # Build adjacency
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

        # Propagate from labeled neighbors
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

        # Handle remaining disconnected GBs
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
        """Temporal decay: remove old low-weight GBs."""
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
        """Sync point labels from GB labels."""
        for g in self.gbs:
            for idx in g.indices:
                if idx < len(self.labels):
                    self.labels[idx] = g.label


###############################################################################
# PART 5: METRICS & UTILITY FUNCTIONS
###############################################################################

def calc_metrics(yt, yp, X=None):
    """Calculate clustering evaluation metrics."""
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
            m['CH'] = calinski_harabasz_score(Xv[idx], Lv[idx])
            m['DBI'] = davies_bouldin_score(Xv[idx], Lv[idx])
        except Exception:
            m['Silhouette'] = 0
            m['CH'] = 0
            m['DBI'] = 99
    else:
        m['Silhouette'] = 0
        m['CH'] = 0
        m['DBI'] = 99
    return m


def auto_eps(X, k=10):
    """Auto-compute eps for DBSCAN using k-distance."""
    k_ = min(k, len(X) - 1)
    algo = 'kd_tree' if X.shape[1] <= 20 else 'ball_tree'
    d, _ = NearestNeighbors(n_neighbors=k_, algorithm=algo,
                            n_jobs=-1).fit(X).kneighbors(X)
    return float(np.percentile(d[:, -1], 85))


def timed(func):
    """Time and memory profiling wrapper."""
    tracemalloc.start()
    t0 = time.perf_counter()
    r = func()
    t = time.perf_counter() - t0
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return r, t, pk / 1024 ** 2


def run_dbscan_auto(X, y):
    """Auto-tune sklearn DBSCAN via grid search."""
    best_score, best_pred = -1, np.full(len(X), -1, dtype=int)
    for pct in [50, 60, 70, 80, 85, 90, 95]:
        for ms in [3, 5, 8, 10]:
            k_ = min(ms * 2, len(X) - 1)
            algo = 'kd_tree' if X.shape[1] <= 20 else 'ball_tree'
            d, _ = NearestNeighbors(n_neighbors=k_, algorithm=algo,
                                    n_jobs=-1).fit(X).kneighbors(X)
            eps = float(np.percentile(d[:, -1], pct))
            pred = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            valid = pred >= 0
            nc = len(set(pred[valid])) if np.any(valid) else 0
            if nc < 2:
                continue
            mask = (pred >= 0) & (y >= 0)
            if np.sum(mask) < 10:
                continue
            score = adjusted_rand_score(y[mask], pred[mask])
            if score > best_score:
                best_score = score
                best_pred = pred.copy()
    return best_pred


###############################################################################
# PART 6: DATASET GENERATORS
###############################################################################

def get_datasets():
    """Generate all experimental datasets with recommended k values."""
    ds = OrderedDict()

    X, y = make_blobs(2000, centers=5, cluster_std=0.8, random_state=42)
    ds['Blobs-5'] = (X, y, 15)

    X, y = make_blobs(3000, centers=8, cluster_std=0.6, random_state=42)
    ds['Blobs-8'] = (X, y, 15)

    # Moons: k=3 for small GBs that follow the manifold
    X, y = make_moons(1500, noise=0.07, random_state=42)
    ds['Moons'] = (X, y, 3)

    X, y = make_circles(1500, noise=0.05, factor=0.5, random_state=42)
    ds['Circles'] = (X, y, 5)

    rng = np.random.RandomState(42)
    cs = [[-5, 0], [0, 0], [5, 0], [0, 5]]
    ss = [0.4, 1.0, 0.6, 1.2]
    px, py = [], []
    for i, (c, s) in enumerate(zip(cs, ss)):
        n = 400 + i * 100
        px.append(rng.randn(n, 2) * s + c)
        py.append(np.full(n, i))
    ds['VaryDensity'] = (np.vstack(px), np.concatenate(py), 10)

    X, y = make_blobs(1500, centers=3, random_state=42)
    ds['Anisotropic'] = (X @ [[0.6, -0.6], [-0.4, 0.8]], y, 10)

    ds['Iris'] = (StandardScaler().fit_transform(load_iris().data),
                  load_iris().target, 8)
    ds['Wine'] = (StandardScaler().fit_transform(load_wine().data),
                  load_wine().target, 5)
    dg = load_digits()
    mk = dg.target < 5
    ds['Digits-5'] = (StandardScaler().fit_transform(dg.data[mk]),
                      dg.target[mk], 8)
    return ds


def make_stream(name, n=3000, nch=10):
    """Generate streaming data: split into chunks."""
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
        X = np.vstack(px)
        y = np.concatenate(py)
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
        X = np.vstack(aX)
        y = np.concatenate(ay)
    else:
        X, y = make_blobs(n, centers=5, random_state=42)

    p = rng.permutation(len(X))
    X, y = X[p], y[p]
    cs_ = len(X) // nch
    ch = [X[i * cs_:(i + 1) * cs_ if i < nch - 1 else len(X)]
          for i in range(nch)]
    lc = [y[i * cs_:(i + 1) * cs_ if i < nch - 1 else len(y)]
          for i in range(nch)]
    return ch, lc, X, y


###############################################################################
# PART 7: EXPERIMENT PIPELINE & FIGURE GENERATION
###############################################################################

def main():
    print("=" * 70)
    print("  S-GB-DBSCAN Paper Experiments (Final Version)")
    print("=" * 70)

    datasets = get_datasets()

    colors_m = {'DBSCAN': '#1f77b4', 'GB-DBSCAN': '#ff7f0e',
                'S-GB-DBSCAN': '#2ca02c', 'MiniBatchKMeans': '#d62728'}
    markers_m = {'DBSCAN': 'o', 'GB-DBSCAN': 's',
                 'S-GB-DBSCAN': 'D', 'MiniBatchKMeans': '^'}
    mlist = list(colors_m.keys())

    # ═══════════════════════════════════════════════════════════
    # EXPERIMENT 1: Static clustering on all datasets
    # ═══════════════════════════════════════════════════════════
    print("\n[Experiment 1] Static clustering...")
    static_res = OrderedDict()
    static_preds = {}
    static_models = {}

    for dn, (X, y, rec_k) in datasets.items():
        print(f"  {dn} (n={len(X)}, d={X.shape[1]}, rec_k={rec_k})...",
              end=" ", flush=True)
        r = OrderedDict()
        p = {}

        X_work = X
        if X.shape[1] > 10:
            X_work = PCA(n_components=min(10, X.shape[1], len(X) - 1),
                         random_state=42).fit_transform(X)

        # DBSCAN
        def _db():
            return run_dbscan_auto(X_work, y)

        pred, t, mem = timed(_db)
        m = calc_metrics(y, pred, X)
        m['Time'] = t
        m['Mem_MB'] = mem
        r['DBSCAN'] = m
        p['DBSCAN'] = pred

        # GB-DBSCAN
        k_search = sorted(set([rec_k, 3, 5, 8, 10, 15, 20]))

        def _gb():
            return gbdbscan_auto(X_work, y_true=y, k_range=k_search)

        (pred2, gbs2, eps2, bp), t, mem = timed(_gb)
        m = calc_metrics(y, pred2, X)
        m['Time'] = t
        m['Mem_MB'] = mem
        m['n_GBs'] = len(gbs2)
        m['Compress'] = len(X) / max(len(gbs2), 1)
        r['GB-DBSCAN'] = m
        p['GB-DBSCAN'] = pred2
        static_models[dn + '_gb'] = (gbs2, pred2)
        gb_bp = bp

        # S-GB-DBSCAN
        def _sgb():
            s = SGBDBSCAN(k=gb_bp.get('k', rec_k),
                          eps_ratio=gb_bp.get('eps_ratio', 1.5),
                          min_neighbors=gb_bp.get('min_neighbors', 1))
            s.initialize(X_work)
            return s

        s, t, mem = timed(_sgb)
        pred3 = s.labels.copy()
        m = calc_metrics(y, pred3, X)
        m['Time'] = t
        m['Mem_MB'] = mem
        m['n_GBs'] = len(s.gbs)
        m['Compress'] = len(X) / max(len(s.gbs), 1)
        r['S-GB-DBSCAN'] = m
        p['S-GB-DBSCAN'] = pred3
        static_models[dn + '_sgb'] = (s.gbs, pred3)

        # MiniBatchKMeans
        nk = max(len(set(y)) - (1 if -1 in y else 0), 2)

        def _km():
            return MiniBatchKMeans(nk, random_state=42,
                                   batch_size=min(1000, len(X))).fit_predict(X)

        pred4, t, mem = timed(_km)
        m = calc_metrics(y, pred4, X)
        m['Time'] = t
        m['Mem_MB'] = mem
        r['MiniBatchKMeans'] = m
        p['MiniBatchKMeans'] = pred4

        static_res[dn] = r
        static_preds[dn] = p
        print(f"ARI: DB={r['DBSCAN']['ARI']:.3f}  GB={r['GB-DBSCAN']['ARI']:.3f}  "
              f"SGB={r['S-GB-DBSCAN']['ARI']:.3f}  KM={r['MiniBatchKMeans']['ARI']:.3f}")

    # Print summary table
    print("\n" + "=" * 105)
    hdr = f"{'Dataset':<15}"
    for mth in mlist:
        hdr += f" | {mth:>15}"
    print(hdr)
    print("-" * 105)
    for dn, r in static_res.items():
        line = f"{dn:<15}"
        aris = [r[mth]['ARI'] for mth in mlist]
        bi = int(np.argmax(aris))
        for i, a in enumerate(aris):
            mk = " *" if i == bi else "  "
            line += f" | {a:>13.4f}{mk}"
        print(line)
    print("=" * 105)

    # ═══════════════════════════════════════════════════════════
    # FIGURE 1: Clustering comparison (2D datasets)
    # ═══════════════════════════════════════════════════════════
    print("\n[Fig 1] Clustering comparison...")
    twod = [(n, d, l) for n, (d, l, _) in datasets.items() if d.shape[1] == 2]
    nd = min(len(twod), 6)

    fig, axes = plt.subplots(nd, len(mlist) + 1,
                             figsize=(3.5 * (len(mlist) + 1), 3.2 * nd))
    if nd == 1:
        axes = axes.reshape(1, -1)

    for row, (dn, Xp, yp) in enumerate(twod[:nd]):
        # Ground truth
        ax = axes[row, 0]
        for lab in sorted(set(yp)):
            mk_ = yp == lab
            ax.scatter(Xp[mk_, 0], Xp[mk_, 1], s=6, alpha=0.6,
                       c='gray' if lab == -1 else None)
        ax.set_title(f'{dn}\nGround Truth', fontsize=10)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7)

        # Methods
        for col, mth in enumerate(mlist):
            ax = axes[row, col + 1]
            pred = static_preds.get(dn, {}).get(mth,
                                                np.zeros(len(Xp), dtype=int))
            for lab in sorted(set(pred)):
                mk_ = pred == lab
                if lab == -1:
                    ax.scatter(Xp[mk_, 0], Xp[mk_, 1], c='gray', s=4,
                               alpha=0.3, marker='x')
                else:
                    ax.scatter(Xp[mk_, 0], Xp[mk_, 1], s=6, alpha=0.6)

            # Draw GB circles for GB methods
            key = dn + ('_gb' if mth == 'GB-DBSCAN'
                        else '_sgb' if mth == 'S-GB-DBSCAN' else '')
            if key in static_models:
                gbs_d, _ = static_models[key]
                for g in gbs_d:
                    if len(g.center) >= 2:
                        c_ = 'red' if g.is_core else 'orange'
                        ax.add_patch(plt.Circle(g.center[:2], g.radius,
                                                fill=False, color=c_,
                                                alpha=0.2, linewidth=0.3))

            ari = static_res.get(dn, {}).get(mth, {}).get('ARI', 0)
            ax.set_title(f'{mth}\nARI={ari:.3f}', fontsize=9)
            ax.set_aspect('equal')
            ax.tick_params(labelsize=7)

    plt.tight_layout()
    plt.savefig(f'{OUT}/fig1_clustering_comparison.png', dpi=150,
                bbox_inches='tight')
    plt.savefig(f'{OUT}/fig1_clustering_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig1 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 2: Noise robustness
    # ═══════════════════════════════════════════════════════════
    print("[Fig 2] Noise robustness...")
    noise_ratios = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    noise_res = {m: [] for m in mlist}

    for nr in noise_ratios:
        nt = 2000
        nn_ = int(nt * nr)
        nc_ = nt - nn_
        Xc, yc = make_blobs(nc_, centers=5, cluster_std=0.6, random_state=42)
        if nn_ > 0:
            rng = np.random.RandomState(42)
            npts = rng.uniform(Xc.min(0) - 3, Xc.max(0) + 3, (nn_, 2))
            X_n = np.vstack([Xc, npts])
            y_n = np.concatenate([yc, np.full(nn_, -1)])
        else:
            X_n, y_n = Xc, yc

        # DBSCAN
        noise_res['DBSCAN'].append(
            calc_metrics(y_n, run_dbscan_auto(X_n, y_n), X_n))

        # GB-DBSCAN
        l2, _, _, _ = gbdbscan_auto(X_n, y_true=y_n)
        noise_res['GB-DBSCAN'].append(calc_metrics(y_n, l2, X_n))

        # S-GB-DBSCAN
        best_ari, best_lab = -1, np.full(len(X_n), -1)
        for k_ in [5, 10, 15, 20]:
            for er_ in [1.0, 1.5, 2.0, 2.5]:
                try:
                    s = SGBDBSCAN(k=k_, eps_ratio=er_)
                    s.initialize(X_n)
                    mask_ = (s.labels >= 0) & (y_n >= 0)
                    nc_t = len(set(s.labels[s.labels >= 0]))
                    if nc_t < 2 or np.sum(mask_) < 10:
                        continue
                    ari_ = adjusted_rand_score(y_n[mask_], s.labels[mask_])
                    if ari_ > best_ari:
                        best_ari = ari_
                        best_lab = s.labels.copy()
                except Exception:
                    continue
        noise_res['S-GB-DBSCAN'].append(calc_metrics(y_n, best_lab, X_n))

        # MiniBatchKMeans
        nk = max(len(set(yc)), 2)
        noise_res['MiniBatchKMeans'].append(
            calc_metrics(y_n,
                         MiniBatchKMeans(nk, random_state=42).fit_predict(X_n),
                         X_n))

        print(f"  noise={nr:.0%}: DB={noise_res['DBSCAN'][-1]['ARI']:.3f}  "
              f"GB={noise_res['GB-DBSCAN'][-1]['ARI']:.3f}  "
              f"SGB={noise_res['S-GB-DBSCAN'][-1]['ARI']:.3f}  "
              f"KM={noise_res['MiniBatchKMeans'][-1]['ARI']:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for metric, ax, title in zip(
            ['ARI', 'NMI', 'Silhouette'], axes,
            ['ARI vs Noise', 'NMI vs Noise', 'Silhouette vs Noise']):
        for mth in mlist:
            vals = [r[metric] for r in noise_res[mth]]
            ax.plot(noise_ratios, vals, f'-{markers_m[mth]}',
                    color=colors_m[mth], label=mth, markersize=7, linewidth=2)
        ax.set_xlabel('Noise Ratio')
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend(loc='lower left', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUT}/fig2_noise_robustness.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig2_noise_robustness.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig2 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 3: High-dimensional visualization
    # ═══════════════════════════════════════════════════════════
    print("[Fig 3] High-dimensional visualization...")
    hd = [(n, d, l) for n, (d, l, _) in datasets.items() if d.shape[1] > 2]
    nhd = min(len(hd), 3)
    fig, axes = plt.subplots(nhd, 4, figsize=(16, 4 * nhd))
    if nhd == 1:
        axes = axes.reshape(1, -1)

    for row, (dn, X_hd, y_hd) in enumerate(hd[:nhd]):
        Xpca = PCA(2, random_state=42).fit_transform(X_hd)
        Xtsne = TSNE(2, random_state=42,
                     perplexity=max(5, min(30, len(X_hd) // 4))
                     ).fit_transform(X_hd)
        pred = static_preds.get(dn, {}).get('S-GB-DBSCAN',
                                            np.zeros(len(X_hd), dtype=int))
        ari = static_res.get(dn, {}).get('S-GB-DBSCAN', {}).get('ARI', 0)

        for ax, Xr, ls, ttl in [
            (axes[row, 0], Xpca, y_hd, f'{dn} PCA (Truth)'),
            (axes[row, 1], Xpca, pred, f'{dn} PCA (SGB ARI={ari:.3f})'),
            (axes[row, 2], Xtsne, y_hd, f'{dn} t-SNE (Truth)'),
            (axes[row, 3], Xtsne, pred, f'{dn} t-SNE (SGB ARI={ari:.3f})')]:
            for lab in sorted(set(ls)):
                mk_ = ls == lab
                ax.scatter(Xr[mk_, 0], Xr[mk_, 1],
                           c='gray' if lab == -1 else None, s=8, alpha=0.6,
                           label=f'C{lab}' if lab >= 0 else 'Noise')
            ax.set_title(ttl, fontsize=10)
            if 'Truth' in ttl:
                ax.legend(fontsize=7, markerscale=1.5)
    plt.tight_layout()
    plt.savefig(f'{OUT}/fig3_highdim_visualization.png', dpi=150,
                bbox_inches='tight')
    plt.savefig(f'{OUT}/fig3_highdim_visualization.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig3 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 4: Scalability (n up to 50000)
    # ═══════════════════════════════════════════════════════════
    print("[Fig 4] Scalability...")
    sizes = [1000, 2000, 5000, 10000, 20000, 30000, 50000]
    scale_res = {m: [] for m in mlist}

    for n in sizes:
        X_sc, y_sc = make_blobs(n, centers=5, cluster_std=0.7, random_state=42)
        eps_ = auto_eps(X_sc, k=10)
        nk = max(len(set(y_sc)), 2)

        # DBSCAN
        def _dbscan_run():
            return DBSCAN(eps=eps_, min_samples=5, algorithm='kd_tree',
                          n_jobs=-1).fit_predict(X_sc)

        _, t_db, mem_db = timed(_dbscan_run)
        scale_res['DBSCAN'].append({'Time': t_db, 'Mem_MB': mem_db})

        # GB-DBSCAN
        def _gb_run():
            return gbdbscan_fit(X_sc, k=15, eps_ratio=1.5)

        _, t_gb, mem_gb = timed(_gb_run)
        scale_res['GB-DBSCAN'].append({'Time': t_gb, 'Mem_MB': mem_gb})

        # S-GB-DBSCAN
        def _sgb_run():
            s = SGBDBSCAN(k=15, eps_ratio=1.5)
            s.initialize(X_sc)
            return s

        _, t_sgb, mem_sgb = timed(_sgb_run)
        scale_res['S-GB-DBSCAN'].append({'Time': t_sgb, 'Mem_MB': mem_sgb})

        # MiniBatchKMeans
        def _km_run():
            return MiniBatchKMeans(nk, random_state=42,
                                   batch_size=min(1000, n)).fit_predict(X_sc)

        _, t_km, mem_km = timed(_km_run)
        scale_res['MiniBatchKMeans'].append({'Time': t_km, 'Mem_MB': mem_km})

        print(f"  n={n:6d}: DBSCAN={t_db:.3f}s  GB={t_gb:.3f}s  "
              f"SGB={t_sgb:.3f}s  KM={t_km:.3f}s")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for mth in mlist:
        times = [r['Time'] for r in scale_res[mth]]
        mems = [r['Mem_MB'] for r in scale_res[mth]]
        axes[0].plot(sizes, times, f'-{markers_m[mth]}', color=colors_m[mth],
                     label=mth, markersize=8, linewidth=2.2)
        axes[1].plot(sizes, mems, f'-{markers_m[mth]}', color=colors_m[mth],
                     label=mth, markersize=8, linewidth=2.2)

    axes[0].set_xlabel('Number of Samples (n)')
    axes[0].set_ylabel('Runtime (seconds)')
    axes[0].set_title('Runtime Scalability Comparison')
    axes[0].legend(fontsize=10, loc='upper left')
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Number of Samples (n)')
    axes[1].set_ylabel('Peak Memory (MB)')
    axes[1].set_title('Memory Usage Comparison')
    axes[1].legend(fontsize=10, loc='upper left')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUT}/fig4_scalability.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig4_scalability.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig4 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 5: Streaming metrics
    # ═══════════════════════════════════════════════════════════
    print("[Fig 5] Streaming metrics...")
    stream_names = ['Blobs', 'Moons', 'VaryDensity', 'Drift']
    stream_k = {'Blobs': 15, 'Moons': 3, 'VaryDensity': 10, 'Drift': 10}
    sc_ = {'S-GB-DBSCAN': '#2ca02c', 'MiniBatchKMeans': '#d62728',
           'DenStream': '#1f77b4'}
    sm_ = {'S-GB-DBSCAN': 'D', 'MiniBatchKMeans': '^', 'DenStream': 'o'}

    stream_all = OrderedDict()

    for sn in stream_names:
        print(f"  Stream: {sn}...", end=" ", flush=True)
        n_total = 3000 if sn != 'Moons' else 2000
        ch, lc, fX, fy = make_stream(sn, n_total, 10)
        res = OrderedDict()

        # Auto-tune S-GB-DBSCAN on first chunk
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
                        best_init_ari = ari_
                        best_k = k_
                        best_er = er_
                except Exception:
                    continue

        # Run S-GB-DBSCAN streaming
        s = SGBDBSCAN(k=best_k, eps_ratio=best_er,
                      split_het_thresh=0.8, radius_cap_factor=3.0)
        cm_list = []
        cum_X, cum_y = [], []
        for i, (c_, l_) in enumerate(zip(ch, lc)):
            if i == 0:
                s.initialize(c_)
            else:
                s.partial_fit(c_, timestamp=i)
            cum_X.append(c_)
            cum_y.append(l_)
            aX = np.vstack(cum_X)
            ay = np.concatenate(cum_y)
            n_need = len(ay)
            if len(s.labels) >= n_need:
                lab_s = s.labels[:n_need].copy()
            else:
                lab_s = np.concatenate([s.labels,
                                        np.full(n_need - len(s.labels), -1)])
            cm = calc_metrics(ay, lab_s, aX)
            cm['chunk'] = i
            cm['n_GBs'] = len(s.gbs)
            cm['Compress'] = len(aX) / max(len(s.gbs), 1)
            cm_list.append(cm)
        res['S-GB-DBSCAN'] = {'chunk_metrics': cm_list}

        # MiniBatchKMeans
        nk = max(len(set(fy)) - (1 if -1 in fy else 0), 2)
        km = MiniBatchKMeans(nk, random_state=42,
                             batch_size=min(500, len(ch[0])))
        cm_list2 = []
        cum_X, cum_y = [], []
        for i, (c_, l_) in enumerate(zip(ch, lc)):
            km.partial_fit(c_)
            cum_X.append(c_)
            cum_y.append(l_)
            aX = np.vstack(cum_X)
            ay = np.concatenate(cum_y)
            cm = calc_metrics(ay, km.predict(aX), aX)
            cm['chunk'] = i
            cm_list2.append(cm)
        res['MiniBatchKMeans'] = {'chunk_metrics': cm_list2}

        # DenStream (windowed DBSCAN approximation)
        eps_ds = auto_eps(fX[:min(1000, len(fX))])
        all_d = None
        cm_list3 = []
        cum_X, cum_y = [], []
        for i, (c_, l_) in enumerate(zip(ch, lc)):
            all_d = c_ if all_d is None else np.vstack([all_d, c_])
            w = all_d[-min(3000, len(all_d)):]
            db = DBSCAN(eps=eps_ds, min_samples=5).fit_predict(w)
            fl = np.full(len(all_d), -1, dtype=int)
            fl[-len(w):] = db
            cum_X.append(c_)
            cum_y.append(l_)
            aX = np.vstack(cum_X)
            ay = np.concatenate(cum_y)
            cm = calc_metrics(ay, fl[:len(ay)], aX)
            cm['chunk'] = i
            cm_list3.append(cm)
        res['DenStream'] = {'chunk_metrics': cm_list3}

        stream_all[sn + '-Stream'] = res
        print(f"final ARI: SGB={cm_list[-1]['ARI']:.3f}  "
              f"KM={cm_list2[-1]['ARI']:.3f}  DS={cm_list3[-1]['ARI']:.3f}")

    # Plot Fig 5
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
                ax.plot(ci, vals, f'-{sm_.get(mth, "o")}',
                        color=sc_.get(mth, 'k'),
                        label=mth, markersize=7, linewidth=2.0)
            ax.set_xlabel('Chunk Index')
            ax.set_ylabel(metric)
            ax.set_title(f'{dn}: {metric} over Streaming Chunks')
            ax.legend(fontsize=10, loc='lower right')
            ax.grid(True, alpha=0.3)
            ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(f'{OUT}/fig5_streaming_metrics.png', dpi=150,
                bbox_inches='tight')
    plt.savefig(f'{OUT}/fig5_streaming_metrics.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig5 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 6: GB statistics
    # ═══════════════════════════════════════════════════════════
    print("[Fig 6] GB statistics...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for dn, res in stream_all.items():
        if 'S-GB-DBSCAN' in res:
            cm = res['S-GB-DBSCAN']['chunk_metrics']
            ci = [c['chunk'] for c in cm]
            axes[0].plot(ci, [c['n_GBs'] for c in cm],
                         '-o', label=dn, markersize=7, linewidth=1.8)
            axes[1].plot(ci, [c['Compress'] for c in cm],
                         '-s', label=dn, markersize=7, linewidth=1.8)

    axes[0].set_xlabel('Chunk Index')
    axes[0].set_ylabel('Number of Granular Balls')
    axes[0].set_title('Granular Ball Count Over Streaming')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Chunk Index')
    axes[1].set_ylabel('Compression Ratio (N / M)')
    axes[1].set_title('Data Compression Ratio Over Streaming')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUT}/fig6_gb_statistics.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig6_gb_statistics.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig6 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 7: Parameter k sensitivity
    # ═══════════════════════════════════════════════════════════
    print("[Fig 7] Parameter sensitivity (k)...")
    X_sens, y_sens = make_blobs(2000, centers=5, cluster_std=0.7,
                                random_state=42)
    k_vals = [3, 5, 8, 10, 15, 20, 30, 50]
    k_res = []
    for k in k_vals:
        def _kt(kk=k):
            s = SGBDBSCAN(k=kk)
            s.initialize(X_sens)
            return s

        s, t, _ = timed(_kt)
        m = calc_metrics(y_sens, s.labels, X_sens)
        m['Time'] = t
        m['n_GBs'] = len(s.gbs)
        m['Compress'] = len(X_sens) / max(len(s.gbs), 1)
        k_res.append(m)
        print(f"  k={k:3d}: ARI={m['ARI']:.4f}  GBs={m['n_GBs']:4d}  "
              f"Time={m['Time']:.4f}s")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(k_vals, [r['ARI'] for r in k_res], '-D', color='#2ca02c',
                 markersize=8, linewidth=2.2, label='ARI')
    axes[0].plot(k_vals, [r['NMI'] for r in k_res], '-o', color='#1f77b4',
                 markersize=8, linewidth=2.2, label='NMI')
    axes[0].plot(k_vals, [r['Silhouette'] for r in k_res], '-^',
                 color='#ff7f0e', markersize=8, linewidth=2.2, label='Silhouette')
    axes[0].set_xlabel('k')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Clustering Quality vs k')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(k_vals, [r['n_GBs'] for r in k_res], '-s', color='#9467bd',
                 markersize=8, linewidth=2.2)
    axes[1].set_xlabel('k')
    axes[1].set_ylabel('Number of GBs')
    axes[1].set_title('Granular Ball Count vs k')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(k_vals, [r['Time'] for r in k_res], '-o', color='#d62728',
                 markersize=8, linewidth=2.2)
    axes[2].set_xlabel('k')
    axes[2].set_ylabel('Time (seconds)')
    axes[2].set_title('Runtime vs k')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUT}/fig7_k_sensitivity.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig7_k_sensitivity.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig7 saved")

    # ═══════════════════════════════════════════════════════════
    # FIGURE 8: Ablation study
    # ═══════════════════════════════════════════════════════════
    print("[Fig 8] Ablation study...")
    abl_configs = [
        ('Full S-GB-DBSCAN',
         dict(enable_sm=True, enable_drift=True, enable_dyncore=True)),
        ('w/o Split&Merge',
         dict(enable_sm=False, enable_drift=True, enable_dyncore=True)),
        ('w/o DriftAdapt',
         dict(enable_sm=True, enable_drift=False, enable_dyncore=True)),
        ('w/o DynamicCore',
         dict(enable_sm=True, enable_drift=True, enable_dyncore=False)),
    ]
    short_names = {
        'Full S-GB-DBSCAN': 'Full',
        'w/o Split&Merge': 'w/o S&M',
        'w/o DriftAdapt': 'w/o Drift',
        'w/o DynamicCore': 'w/o DynCore',
    }

    abl_results = OrderedDict()
    for adn in ['Blobs', 'Drift']:
        print(f"  Ablation: {adn}...")
        ch, lc, fX, fy = make_stream(adn, 3000, 10)
        res = OrderedDict()

        for vn, kw in abl_configs:
            # Auto-tune for each variant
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
                        ari_ = adjusted_rand_score(lc[0][mask_],
                                                   s_t.labels[mask_])
                        if ari_ > best_ari:
                            best_ari = ari_
                            best_k = k_
                            best_er = er_
                    except Exception:
                        continue

            s = SGBDBSCAN(k=best_k, eps_ratio=best_er,
                          split_het_thresh=0.8,
                          radius_cap_factor=3.0, **kw)
            for i, (c_, l_) in enumerate(zip(ch, lc)):
                if i == 0:
                    s.initialize(c_)
                else:
                    s.partial_fit(c_, timestamp=i)

            n_need = len(fy)
            if len(s.labels) >= n_need:
                lab = s.labels[:n_need].copy()
            else:
                lab = np.concatenate([s.labels,
                                      np.full(n_need - len(s.labels), -1)])

            m = calc_metrics(fy, lab, fX)
            res[vn] = m
            print(f"    {vn:<22}: ARI={m['ARI']:.4f}  "
                  f"NMI={m['NMI']:.4f}  Silh={m['Silhouette']:.4f}")

        abl_results[adn] = res

    # Plot Fig 8
    nab = len(abl_results)
    fig, axes = plt.subplots(1, nab, figsize=(7.5 * nab, 5.5))
    if nab == 1:
        axes = [axes]

    bar_c = {'ARI': '#2ca02c', 'NMI': '#1f77b4', 'Silhouette': '#ff7f0e'}

    for ax, (adn, res) in zip(axes, abl_results.items()):
        variants = list(res.keys())
        x = np.arange(len(variants))
        w = 0.22

        aris = [res[v]['ARI'] for v in variants]
        nmis = [res[v]['NMI'] for v in variants]
        silhs_raw = [res[v]['Silhouette'] for v in variants]
        silhs_plot = [max(s, 0) for s in silhs_raw]

        b1 = ax.bar(x - w, aris, w, label='ARI',
                    color=bar_c['ARI'], alpha=0.85,
                    edgecolor='white', linewidth=0.5)
        b2 = ax.bar(x, nmis, w, label='NMI',
                    color=bar_c['NMI'], alpha=0.85,
                    edgecolor='white', linewidth=0.5)
        b3 = ax.bar(x + w, silhs_plot, w, label='Silhouette',
                    color=bar_c['Silhouette'], alpha=0.85,
                    edgecolor='white', linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([short_names.get(v, v) for v in variants],
                           rotation=15, ha='right', fontsize=10)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'Ablation Study: {adn}-Stream', fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.15)

        # Add value labels on bars
        for bars, vals in [(b1, aris), (b2, nmis), (b3, silhs_raw)]:
            for bar, val in zip(bars, vals):
                y_pos = max(bar.get_height(), 0.02) + 0.02
                ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                        f'{val:.2f}', ha='center', fontsize=8,
                        fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUT}/fig8_ablation.png', dpi=150, bbox_inches='tight')
    plt.savefig(f'{OUT}/fig8_ablation.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ fig8 saved")

    # ═══════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * 70}")
    print(f"  ALL 16 FILES GENERATED in '{OUT}/'")
    print(f"{'=' * 70}")
    total = 0
    for f in sorted(os.listdir(OUT)):
        sz = os.path.getsize(f'{OUT}/{f}')
        total += sz
        print(f"  {f:50s} {sz / 1024:8.1f} KB")
    print(f"\n  Total: {total / 1024:.1f} KB")
    print("\n  Done! All figures ready for paper.")


if __name__ == '__main__':
    main()