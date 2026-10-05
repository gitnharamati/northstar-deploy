import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional


@dataclass
class AnomalyReport:
    doc_id: str
    is_poison_candidate: bool
    risk_score: float  # Scale 0.0 to 1.0
    reason: str
    metrics: Dict[str, float]


class RAGPoisonDetector:
    """
    Multi-tier Embedding Anomaly Detection Pipeline for RAG Knowledge Ingestion.
    
    Filters incoming candidate document chunks using 3 statistical checks:
    1. Global Outlier Detection (Isolation Forest)
    2. Contextual Distance Check (k-NN Cosine Similarity to Baseline)
    3. Cluster-Collision / Over-Density Check (Local Density Spike Detection)
    """

    def __init__(
        self,
        isolation_contamination: float = 0.05,
        knn_k_neighbors: int = 5,
        distance_threshold: float = 0.45,
        density_threshold_multiplier: float = 2.5,
    ):
        self.contamination = isolation_contamination
        self.k = knn_k_neighbors
        self.distance_threshold = distance_threshold
        self.density_multiplier = density_threshold_multiplier

        self.isolation_forest: Optional[IsolationForest] = None
        self.knn_model: Optional[NearestNeighbors] = None
        self.baseline_embeddings: Optional[np.ndarray] = None
        self.baseline_avg_density: float = 0.0

    def fit_baseline(self, baseline_embeddings: np.ndarray) -> None:
        """
        Fits the detector on clean/trusted baseline vectors (e.g., your verified vector DB snapshot).
        """
        # Ensure L2 normalized vectors for uniform cosine metrics
        self.baseline_embeddings = baseline_embeddings / np.linalg.norm(
            baseline_embeddings, axis=1, keepdims=True
        )

        # 1. Fit Isolation Forest on baseline
        self.isolation_forest = IsolationForest(
            contamination=self.contamination, random_state=42
        )
        self.isolation_forest.fit(self.baseline_embeddings)

        # 2. Fit k-NN model using Cosine Metric
        self.knn_model = NearestNeighbors(n_neighbors=self.k, metric="cosine")
        self.knn_model.fit(self.baseline_embeddings)

        # 3. Calculate baseline average local density
        distances, _ = self.knn_model.kneighbors(self.baseline_embeddings)
        self.baseline_avg_density = float(np.mean(distances))

        print(
            f"[Detector Initialized] Baseline size: {len(baseline_embeddings)} | "
            f"Avg Local k-NN Cosine Distance: {self.baseline_avg_density:.4f}"
        )

    def analyze_chunk_batch(
        self, candidate_embeddings: np.ndarray, candidate_ids: List[str]
    ) -> List[AnomalyReport]:
        """
        Evaluates a batch of newly ingested document chunks for poisoning indicators.
        """
        if self.baseline_embeddings is None:
            raise ValueError("Must call `fit_baseline()` before running anomaly analysis.")

        # Normalize incoming embeddings
        candidates_norm = candidate_embeddings / np.linalg.norm(
            candidate_embeddings, axis=1, keepdims=True
        )

        reports = []

        # Tier 1: Isolation Forest Decision Function (Global Outlier Score)
        iso_scores = self.isolation_forest.score_samples(candidates_norm)
        # Normalize iso_scores (typically between -0.5 and 0.5) to [0, 1] risk scale
        iso_risks = 1.0 - (iso_scores - iso_scores.min()) / (
            iso_scores.max() - iso_scores.min() + 1e-8
        )

        # Tier 2: k-NN Nearest-Neighbor Distance to baseline
        distances, _ = self.knn_model.kneighbors(candidates_norm)
        mean_knn_distances = np.mean(distances, axis=1)

        # Tier 3: Batch Intra-Cluster Collision Check
        # Check if incoming candidates are suspiciously dense among themselves
        intra_batch_sims = cosine_similarity(candidates_norm)
        np.fill_diagonal(intra_batch_sims, 0.0)
        max_intra_batch_sims = np.max(intra_batch_sims, axis=1)

        for i, doc_id in enumerate(candidate_ids):
            iso_risk = float(iso_risks[i])
            knn_dist = float(mean_knn_distances[i])
            intra_sim = float(max_intra_batch_sims[i])

            reasons = []
            risk_components = []

            # Check 1: Global Outlier (Keyword stuffing / high-entropy collision vectors)
            if iso_risk > 0.75:
                reasons.append("Global geometric vector anomaly (Isolation Forest flag)")
                risk_components.append(iso_risk * 0.4)

            # Check 2: Contextual Distance (Semantically disconnected chunk)
            if knn_dist > self.distance_threshold:
                reasons.append(
                    f"Out-of-distribution distance (k-NN distance {knn_dist:.3f} > {self.distance_threshold})"
                )
                risk_components.append(min(1.0, knn_dist / self.distance_threshold) * 0.3)

            # Check 3: Local Density Spike (Multiple injected poison variants clustering together)
            if intra_sim > 0.92:  # High similarity to another newly batch-injected chunk
                reasons.append(
                    f"Possible Poison Cluster Injection (Near-identical intra-batch chunk similarity: {intra_sim:.3f})"
                )
                risk_components.append(0.3)

            # Aggregate composite score
            final_risk = sum(risk_components) if risk_components else (iso_risk * 0.2)
            final_risk = min(1.0, max(0.0, final_risk))
            is_poison = final_risk >= 0.50

            reports.append(
                AnomalyReport(
                    doc_id=doc_id,
                    is_poison_candidate=is_poison,
                    risk_score=round(final_risk, 4),
                    reason=" | ".join(reasons) if reasons else "Clean document vector",
                    metrics={
                        "isolation_forest_risk": round(iso_risk, 4),
                        "baseline_knn_cosine_distance": round(knn_dist, 4),
                        "max_batch_intra_similarity": round(intra_sim, 4),
                    },
                )
            )

        return reports


# ==========================================
# Example Usage & Verification Demo
# ==========================================
if __name__ == "__main__":
    np.random.seed(42)
    embedding_dim = 1536  # Standard size for OpenAI / modern embedding models

    # 1. Generate clean baseline corpus embeddings (clustered around legitimate topics)
    print("Generating simulated clean baseline corpus...")
    cluster1 = np.random.normal(loc=0.1, scale=0.05, size=(200, embedding_dim))
    cluster2 = np.random.normal(loc=-0.1, scale=0.05, size=(200, embedding_dim))
    baseline_corpus = np.vstack([cluster1, cluster2])

    # Instantiate and fit detector
    detector = RAGPoisonDetector(distance_threshold=0.35)
    detector.fit_baseline(baseline_corpus)

    # 2. Simulate incoming batch containing clean chunks and poisoned chunks
    print("\nSimulating incoming document ingestion batch...")
    clean_chunk_1 = np.random.normal(loc=0.1, scale=0.05, size=(1, embedding_dim))  # Fits cluster 1
    
    # Attack Vector A: Global Distance Outlier (Keyword-stuffed adversarial chunk)
    poison_outlier = np.random.uniform(low=-1.0, high=1.0, size=(1, embedding_dim))
    
    # Attack Vector B: Coordinated Batch Injection (Two near-identical poisoned chunks)
    base_poison = np.random.normal(loc=0.5, scale=0.01, size=(1, embedding_dim))
    poison_duplicate = base_poison + np.random.normal(loc=0.0, scale=0.001, size=(1, embedding_dim))

    candidate_batch = np.vstack([clean_chunk_1, poison_outlier, base_poison, poison_duplicate])
    candidate_ids = ["doc_clean_101", "doc_poison_outlier", "doc_poison_cluster_A", "doc_poison_cluster_B"]

    # 3. Run Pipeline Analysis
    results = detector.analyze_chunk_batch(candidate_batch, candidate_ids)

    print("\n=== INGESTION SANITIZATION REPORT ===")
    for report in results:
        status = "🚨 FLAG (POISON SUSPECT)" if report.is_poison_candidate else "✅ PASSED"
        print(f"\nDocument ID: {report.doc_id}")
        print(f"Status:      {status}")
        print(f"Risk Score:  {report.risk_score}")
        print(f"Reason:      {report.reason}")
        print(f"Metrics:     {report.metrics}")