"""ClusterBART-inspired salience partitioning and O(n) streaming MMR clustering."""

from __future__ import annotations

import numpy as np

from .features import ScoredSegment


class StreamingClusterReservoir:
    """O(n)-time, bounded-memory streaming reservoir for 200MB+ document coverage.

    Inspired by:
    - Toward Automatic Generation of an Objective Function (partitional centroid coverage)
    - ClusterBART (salient C_p vs non-salient C_n separation)
    - MMR (Maximum Marginal Relevance) cross-chunk deduplication
    """

    def __init__(self, max_clusters: int = 28, similarity_merge_threshold: float = 0.78) -> None:
        self.max_clusters = max_clusters
        self.similarity_merge_threshold = similarity_merge_threshold
        self.representatives: list[ScoredSegment] = []
        self.cluster_counts: list[int] = []
        self.total_seen: int = 0

    def ingest_batch(self, segments: list[ScoredSegment]) -> None:
        """Stream a batch of scored segments into diverse semantic clusters."""
        for seg in segments:
            self.total_seen += 1
            if not self.representatives:
                self.representatives.append(seg)
                self.cluster_counts.append(1)
                continue

            # Compute cosine similarity against existing cluster centroids
            centroids = np.stack([r.semantic_vector for r in self.representatives], axis=0)
            sims = centroids @ seg.semantic_vector
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            if best_sim >= self.similarity_merge_threshold:
                # Same semantic cluster: keep whichever segment has higher salience (update centroid count)
                self.cluster_counts[best_idx] += 1
                if seg.salience_score > self.representatives[best_idx].salience_score:
                    self.representatives[best_idx] = seg
            elif len(self.representatives) < self.max_clusters:
                self.representatives.append(seg)
                self.cluster_counts.append(1)
            else:
                # Reservoir capacity reached: merge weakest cluster or replace if new segment is much more salient
                scores = np.array(
                    [
                        r.salience_score + 0.03 * np.log1p(c)
                        for r, c in zip(self.representatives, self.cluster_counts)
                    ],
                    dtype=np.float32,
                )
                weakest_idx = int(np.argmin(scores))
                if seg.salience_score > self.representatives[weakest_idx].salience_score:
                    self.representatives[weakest_idx] = seg
                    self.cluster_counts[weakest_idx] = 1
                else:
                    self.cluster_counts[best_idx] += 1

    def select_diverse_top_k(
        self,
        k: int,
        lambda_mmr: float = 0.72,
        balance_sections: bool = False,
        total_segments: int = 0,
    ) -> list[ScoredSegment]:
        """Select top-K segments using MMR (optionally section-balanced) in chronological order."""
        if not self.representatives:
            return []
        candidates = list(self.representatives)
        if len(candidates) <= k:
            return sorted(candidates, key=lambda s: s.index)

        selected_indices: list[int] = []
        remaining = list(range(len(candidates)))

        if balance_sections and len(candidates) >= 2 and k >= 2:
            max_idx = max(max(c.index for c in candidates), total_segments - 1, 1)
            if total_segments >= 6 and k >= 6:
                buckets: dict[str, list[int]] = {"early": [], "middle": [], "late": []}
                for i, c in enumerate(candidates):
                    ratio = c.index / max_idx
                    if ratio < 0.33:
                        buckets["early"].append(i)
                    elif ratio < 0.67:
                        buckets["middle"].append(i)
                    else:
                        buckets["late"].append(i)
                zones = ("early", "middle", "late")
                quota_per_zone = max(1, k // 4)
            else:
                # Guarantee both first-half and second-half paragraph coverage on compact multi-para inputs
                buckets = {"first_half": [], "second_half": []}
                for i, c in enumerate(candidates):
                    if (c.index / max_idx) < 0.5:
                        buckets["first_half"].append(i)
                    else:
                        buckets["second_half"].append(i)
                zones = ("first_half", "second_half")
                quota_per_zone = max(1, k // 2)

            for zone in zones:
                zone_pool = sorted(
                    buckets[zone], key=lambda idx: -candidates[idx].salience_score
                )
                picked_here = 0
                for idx in zone_pool:
                    if picked_here >= quota_per_zone or len(selected_indices) >= k:
                        break
                    if selected_indices:
                        sel_vecs = np.stack([candidates[s].semantic_vector for s in selected_indices], axis=0)
                        if float(np.max(sel_vecs @ candidates[idx].semantic_vector)) > 0.90:
                            continue
                    selected_indices.append(idx)
                    if idx in remaining:
                        remaining.remove(idx)
                    picked_here += 1

        if not selected_indices and remaining:
            best_first = max(remaining, key=lambda idx: candidates[idx].salience_score)
            selected_indices.append(best_first)
            remaining.remove(best_first)

        while remaining and len(selected_indices) < k:
            sel_vecs = np.stack([candidates[s].semantic_vector for s in selected_indices], axis=0)
            best_mmr = -1e9
            best_idx = remaining[0]
            for idx in remaining:
                cand = candidates[idx]
                rel = cand.salience_score
                red = float(np.max(sel_vecs @ cand.semantic_vector))
                mmr = lambda_mmr * rel - (1.0 - lambda_mmr) * red
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

        selected = [candidates[i] for i in selected_indices]
        return sorted(selected, key=lambda s: s.index)
