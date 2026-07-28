# mzansi_production_pipeline.py
# Phase 5: Production Pipeline, Streaming Inference & Pseudo-Labeling
# Mzansi Customer Segmentation System

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import RandomForestClassifier
from scipy.spatial.distance import cdist

# Import Phase 1
from mzansi_data_pipeline import (MzansiPreprocessor, load_and_clean,
                                   NUMERIC_FEATURES)


class MzansiProductionPipeline:
    """
    Bundles preprocessing, dimensionality reduction, and clustering into
    a single serialisable Scikit-Learn Pipeline for production deployment.

    Also provides a live streaming inference engine capable of processing
    raw JSON payloads with schema validation and confidence scoring.

    Pipeline steps:
      1. 'scaler' : StandardScaler — prevents scale dominance
      2. 'pca'    : PCA(n_components=6) — reduces to 95% variance components
      3. 'kmeans' : KMeans(n_clusters=3, init='k-means++') — final clustering

    Using sklearn.pipeline.Pipeline ensures:
      - All steps are applied consistently at training AND inference time
      - No risk of applying raw unscaled data to the model
      - Single joblib artifact for full reproducibility
    """

    def __init__(self):
        self.pipeline     = None
        self._feature_cols = None   # ordered column list for schema validation

    # ── 1. build_and_serialize ────────────────────────────────────────────
    def build_and_serialize(self, X_train: pd.DataFrame,
                             model_path: str = 'mzansi_pipeline.joblib',
                             n_clusters: int = 3,
                             n_pca_components: int = 6) -> str:
        """
        Bundles StandardScaler + PCA + KMeans into a single sklearn Pipeline,
        fits it on X_train, and saves it using joblib.dump().

        Parameters
        ----------
        X_train          : pd.DataFrame — scaled feature matrix
        model_path       : str          — path to save the .joblib artifact
        n_clusters       : int          — K for KMeans (default 3, from Phase 2)
        n_pca_components : int          — PCA components (default 6, from Phase 4)

        Returns
        -------
        str : path to the saved .joblib artifact
        """
        # Store ordered column list for schema validation at inference time
        if isinstance(X_train, pd.DataFrame):
            self._feature_cols = list(X_train.columns)
            X_arr = X_train.values
        else:
            X_arr = X_train

        # ── Create Pipeline with 'scaler', 'pca', and 'kmeans' steps ──────
        # Note: StandardScaler is re-applied here within the pipeline
        # because the Pipeline must be self-contained for serialisation.
        # The input X_train coming in is already the selected features
        # (post Phase 1 filtering), but raw/unscaled for the pipeline to handle.
        self.pipeline = Pipeline(steps=[
            ('scaler', StandardScaler()),
            ('pca',    PCA(n_components=n_pca_components, random_state=42)),
            ('kmeans', KMeans(
                n_clusters=n_clusters,
                init='k-means++',
                n_init=10,
                random_state=42,
                max_iter=300
            )),
        ])

        # ── Fit the pipeline on X_train ────────────────────────────────────
        self.pipeline.fit(X_arr)

        # Report pipeline performance
        labels   = self.pipeline.predict(X_arr)
        inertia  = self.pipeline.named_steps['kmeans'].inertia_
        unique_k = len(np.unique(labels))

        print(f"[build_and_serialize] Pipeline fitted:")
        print(f"  Steps         : scaler → pca → kmeans")
        print(f"  Training rows : {len(X_arr):,}")
        print(f"  PCA components: {n_pca_components}")
        print(f"  K clusters    : {unique_k} (inertia={inertia:,.1f})")
        print(f"  Cluster sizes : "
              f"{dict(zip(*np.unique(labels, return_counts=True)))}")

        # ── Save the fitted pipeline using joblib.dump() ───────────────────
        joblib.dump(self.pipeline, model_path, compress=3)

        import os
        size_kb = os.path.getsize(model_path) / 1024
        print(f"  Artifact saved: {model_path} ({size_kb:.1f} KB)")

        return model_path

    # ── 2. load_and_predict_stream ────────────────────────────────────────
    def load_and_predict_stream(self, record_json: dict,
                                 model_path: str = 'mzansi_pipeline.joblib',
                                 feature_cols: list = None) -> dict:
        """
        Loads the serialised pipeline and processes a single incoming
        production record (raw JSON payload).

        Steps:
          1. Load pipeline from .joblib (guarantees same scaler/PCA/KMeans)
          2. Validate JSON schema — enforce exact column ordering
          3. Pass through full pipeline (scaler → PCA → KMeans)
          4. Calculate Euclidean distance to assigned centroid as confidence

        Confidence score interpretation:
          Distance to centroid = how far the customer is from the cluster centre
          Smaller distance → higher confidence → more typical of that segment
          Larger distance → lower confidence → borderline / atypical customer

        Parameters
        ----------
        record_json  : dict — raw JSON payload (one customer record)
        model_path   : str  — path to the .joblib artifact
        feature_cols : list — ordered feature columns for schema validation

        Returns
        -------
        dict : {
            'cluster_label'   : int   — assigned cluster (0-indexed)
            'confidence_score': float — Euclidean distance to centroid
                                        (lower = more confident assignment)
            'n_clusters'      : int   — total clusters in model
        }
        """
        # ── Load the pipeline from disk ────────────────────────────────────
        loaded_pipeline = joblib.load(model_path)

        # ── Schema validation and column ordering ──────────────────────────
        cols = feature_cols or self._feature_cols
        if cols is None:
            raise ValueError(
                "feature_cols must be provided or build_and_serialize() "
                "must be called first to set self._feature_cols."
            )

        missing = [c for c in cols if c not in record_json]
        if missing:
            raise ValueError(
                f"Payload missing required fields: {missing}. "
                f"Expected {len(cols)} features: {cols}"
            )

        # Convert to single-row DataFrame with exact column ordering
        record_df = pd.DataFrame(
            [{col: record_json[col] for col in cols}]
        )[cols]   # enforces exact column order

        # ── Predict cluster through the full pipeline ──────────────────────
        cluster_label = int(loaded_pipeline.predict(record_df)[0])

        # ── Calculate Euclidean distance to assigned centroid ──────────────
        # Get the PCA-transformed representation for distance computation
        # Pipeline transform (without kmeans step) → scaled + PCA output
        scaler_step = loaded_pipeline.named_steps['scaler']
        pca_step    = loaded_pipeline.named_steps['pca']
        kmeans_step = loaded_pipeline.named_steps['kmeans']

        # Transform through scaler and PCA (before KMeans assignment)
        X_scaled_record = scaler_step.transform(record_df)
        X_pca_record    = pca_step.transform(X_scaled_record)

        # Centroids are in PCA-transformed space
        centroids = kmeans_step.cluster_centers_   # shape: (k, n_pca_components)

        # Euclidean distance to ALL centroids (cdist as required)
        distances = cdist(X_pca_record, centroids, metric='euclidean')
        # Distance to the assigned centroid
        confidence_score = float(distances[0, cluster_label])

        result = {
            'cluster_label':    cluster_label,
            'confidence_score': round(confidence_score, 6),
            'distances_all':    distances[0].tolist(),
            'n_clusters':       len(kmeans_step.cluster_centers_),
        }

        print(f"[load_and_predict_stream] "
              f"cluster={cluster_label} | "
              f"distance_to_centroid={confidence_score:.4f} | "
              f"all_distances={[round(d,4) for d in distances[0].tolist()]}")

        return result


class SemiSupervisedBootstrapper:
    """
    Implements semi-supervised learning via high-confidence pseudo-labeling.

    Strategy:
      When labeled data is scarce (common in African fintech contexts where
      formal credit histories are limited), we can leverage the large pool
      of unlabeled customer data:

      1. Fit GMM on unlabeled data → soft probabilistic cluster assignments
      2. Filter for high-confidence assignments (prob > threshold)
      3. Use these pseudo-labels to augment the small labeled dataset
      4. Train a Random Forest on the combined (true + pseudo) labels

    This bootstrapping loop bridges unsupervised clustering and supervised
    classification, maximising predictive value when ground truth is scarce.
    """

    def __init__(self, X_labeled: np.ndarray, y_labeled: np.ndarray,
                 X_unlabeled: np.ndarray):
        self.X_labeled   = X_labeled
        self.y_labeled   = y_labeled
        self.X_unlabeled = X_unlabeled

    # ── 1. generate_pseudo_labels ─────────────────────────────────────────
    def generate_pseudo_labels(self,
                                confidence_threshold: float = 0.90) -> tuple:
        """
        Uses a Gaussian Mixture Model to generate high-confidence
        pseudo-labels for unlabeled data.

        GMM vs KMeans for pseudo-labeling:
          - KMeans: hard assignments (every point gets a label)
          - GMM: soft probabilistic assignments — predict_proba() returns
            P(cluster k | x) for each cluster k
          - We filter to only high-confidence assignments (max_prob > threshold)
            to avoid propagating noisy labels into the classifier training

        Confidence filtering ensures that:
          - Only the top ~20% most confidently clustered points are used
          - Borderline / uncertain assignments are discarded
          - The pseudo-labels that DO pass are high quality

        Parameters
        ----------
        confidence_threshold : float — minimum max probability for inclusion
                               (default 0.90 = top ~20% most confident)

        Returns
        -------
        (X_pseudo, y_pseudo) : tuple
          X_pseudo : np.ndarray — high-confidence unlabeled feature rows
          y_pseudo : np.ndarray — their GMM cluster assignments (pseudo-labels)
        """
        print(f"[generate_pseudo_labels] "
              f"GMM pseudo-labeling | "
              f"Unlabeled pool: {len(self.X_unlabeled):,} | "
              f"Confidence threshold: {confidence_threshold}")

        # ── Initialise and fit GaussianMixture ────────────────────────────
        gmm = GaussianMixture(
            n_components=3,        # matches optimal K from Phase 2
            covariance_type='full',
            n_init=5,
            random_state=42,
            max_iter=200
        )
        gmm.fit(self.X_unlabeled)

        # ── Predict probabilities for each unlabeled point ─────────────────
        # proba shape: (n_unlabeled, n_components)
        proba = gmm.predict_proba(self.X_unlabeled)

        # Max probability per point — how confident GMM is about assignment
        max_proba = proba.max(axis=1)

        # ── Filter for high-confidence assignments ─────────────────────────
        high_conf_mask = max_proba > confidence_threshold

        X_pseudo = self.X_unlabeled[high_conf_mask]
        y_pseudo = proba[high_conf_mask].argmax(axis=1)   # hard label

        n_total       = len(self.X_unlabeled)
        n_pseudo      = len(X_pseudo)
        coverage      = n_pseudo / n_total * 100

        print(f"  GMM converged: {gmm.converged_} | "
              f"Log-likelihood: {gmm.lower_bound_:.4f}")
        print(f"  Max proba stats: "
              f"min={max_proba.min():.4f} | "
              f"mean={max_proba.mean():.4f} | "
              f"max={max_proba.max():.4f}")
        print(f"  High-confidence samples: {n_pseudo:,} / {n_total:,} "
              f"({coverage:.1f}% of unlabeled pool)")
        print(f"  Pseudo-label distribution: "
              f"{dict(zip(*np.unique(y_pseudo, return_counts=True)))}")

        assert n_pseudo > 0, (
            f"No samples passed the confidence threshold {confidence_threshold}. "
            f"Lower the threshold or check the input data."
        )
        assert n_pseudo < n_total, (
            "All unlabeled samples passed — confidence filtering not applied. "
            "Raise the threshold."
        )

        return X_pseudo, y_pseudo

    # ── 2. train_downstream_classifier ───────────────────────────────────
    def train_downstream_classifier(self, X_pseudo: np.ndarray,
                                     y_pseudo: np.ndarray) -> RandomForestClassifier:
        """
        Trains a Random Forest classifier on the combined dataset of
        true labels + high-confidence pseudo-labels.

        This semi-supervised approach dramatically increases the effective
        training set size when labeled data is scarce, while maintaining
        quality by using only high-confidence pseudo-labels.

        Parameters
        ----------
        X_pseudo : np.ndarray — high-confidence unlabeled features
        y_pseudo : np.ndarray — their pseudo-labels (from GMM)

        Returns
        -------
        RandomForestClassifier : trained on X_labeled ∪ X_pseudo
        """
        # ── Concatenate labeled with high-confidence pseudo-labeled data ───
        X_combined = np.concatenate([self.X_labeled, X_pseudo], axis=0)
        y_combined = np.concatenate([self.y_labeled, y_pseudo], axis=0)

        n_true   = len(self.X_labeled)
        n_pseudo = len(X_pseudo)
        n_total  = len(X_combined)

        print(f"[train_downstream_classifier]")
        print(f"  True labeled samples   : {n_true:,}")
        print(f"  Pseudo-labeled samples : {n_pseudo:,}")
        print(f"  Combined training set  : {n_total:,} "
              f"({n_pseudo/n_total*100:.1f}% pseudo)")
        print(f"  Combined label dist    : "
              f"{dict(zip(*np.unique(y_combined, return_counts=True)))}")

        # ── Fit RandomForestClassifier ─────────────────────────────────────
        clf = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',   # handles class imbalance
            oob_score=True             # free validation via out-of-bag
        )
        clf.fit(X_combined, y_combined)

        # Evaluate
        train_acc = clf.score(X_combined, y_combined)
        oob_acc   = clf.oob_score_

        print(f"  Train accuracy         : {train_acc:.4f}")
        print(f"  OOB accuracy           : {oob_acc:.4f} "
              f"(unbiased estimate)")
        print(f"  Feature importances    :")
        for i, imp in enumerate(clf.feature_importances_):
            print(f"    Feature {i}: {imp:.4f}")

        return clf


# ══════════════════════════════════════════════════════════════════════════
# Standalone execution
# ══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import os

    print("\n" + "="*60)
    print("  MZANSI PRODUCTION PIPELINE — PHASE 5")
    print("="*60)

    # ── Generate data if needed ───────────────────────────────────────────
    if not os.path.exists('mzansi_customers.csv'):
        from generate_mzansi_data import generate_mzansi_data
        generate_mzansi_data()

    # ── Load and preprocess via Phase 1 ───────────────────────────────────
    print("\n[1/5] Loading and preprocessing data...")
    df = load_and_clean('mzansi_customers.csv')
    preprocessor = MzansiPreprocessor(df)

    # Use raw (unscaled) features as input — the Pipeline handles scaling
    raw_features = df[NUMERIC_FEATURES].copy()
    # Impute median for any nulls before pipeline
    for col in NUMERIC_FEATURES:
        raw_features[col] = raw_features[col].fillna(
            raw_features[col].median())

    # ── 2. Build and serialise pipeline ───────────────────────────────────
    print("\n[2/5] Building and serialising production pipeline...")
    prod_pipeline = MzansiProductionPipeline()
    artifact_path = prod_pipeline.build_and_serialize(
        X_train=raw_features,
        model_path='mzansi_pipeline.joblib',
        n_clusters=3,
        n_pca_components=6
    )

    # Verify artifact exists
    assert os.path.exists(artifact_path), \
        f"Artifact not found at {artifact_path}"
    print(f"  ✓ Artifact verified: {artifact_path}")

    # ── 3. Streaming inference test ───────────────────────────────────────
    print("\n[3/5] Testing streaming inference (mock JSON payload)...")

    # Build a mock JSON payload from the first row of the dataset
    first_row = raw_features.iloc[0].to_dict()
    mock_payload = {col: float(first_row[col]) for col in NUMERIC_FEATURES}

    print(f"  Mock payload features: {list(mock_payload.keys())}")

    result = prod_pipeline.load_and_predict_stream(
        record_json=mock_payload,
        model_path=artifact_path,
        feature_cols=NUMERIC_FEATURES
    )

    print(f"\n  ✓ Inference result:")
    print(f"    cluster_label    : {result['cluster_label']}")
    print(f"    confidence_score : {result['confidence_score']:.4f} "
          f"(Euclidean dist to centroid)")
    print(f"    n_clusters       : {result['n_clusters']}")

    # Validate output schema
    assert 'cluster_label'    in result, "Missing 'cluster_label' in output"
    assert 'confidence_score' in result, "Missing 'confidence_score' in output"
    assert isinstance(result['cluster_label'], int),   "cluster_label must be int"
    assert isinstance(result['confidence_score'], float), \
        "confidence_score must be float"
    print(f"  ✓ Output schema validated")

    # ── 4. Semi-supervised bootstrapping ──────────────────────────────────
    print("\n[4/5] Semi-supervised pseudo-labeling bootstrapping...")

    # Get cluster labels from pipeline as "true" labels for labeled portion
    X_arr    = raw_features.values
    all_labels = prod_pipeline.pipeline.predict(X_arr)

    # Simulate: 10% labeled, 90% unlabeled (scarce label scenario)
    n_labeled   = int(len(X_arr) * 0.10)
    idx_labeled = np.random.RandomState(42).choice(
        len(X_arr), n_labeled, replace=False)
    idx_unlabeled = np.array(
        [i for i in range(len(X_arr)) if i not in set(idx_labeled)])

    X_labeled   = X_arr[idx_labeled]
    y_labeled   = all_labels[idx_labeled]
    X_unlabeled = X_arr[idx_unlabeled]

    print(f"  Labeled set   : {len(X_labeled):,} samples "
          f"({len(X_labeled)/len(X_arr)*100:.0f}%)")
    print(f"  Unlabeled set : {len(X_unlabeled):,} samples "
          f"({len(X_unlabeled)/len(X_arr)*100:.0f}%)")

    bootstrapper = SemiSupervisedBootstrapper(
        X_labeled=X_labeled,
        y_labeled=y_labeled,
        X_unlabeled=X_unlabeled
    )

    # Generate pseudo-labels from high-confidence GMM assignments
    print("\n--- 4a. Generate Pseudo-Labels (GMM, threshold=0.90) ---")
    X_pseudo, y_pseudo = bootstrapper.generate_pseudo_labels(
        confidence_threshold=0.90)

    # Train downstream classifier on combined data
    print("\n--- 4b. Train Downstream Random Forest Classifier ---")
    classifier = bootstrapper.train_downstream_classifier(X_pseudo, y_pseudo)

    # ── 5. Final validation ───────────────────────────────────────────────
    print("\n[5/5] Final validation checks...")

    # Confirm pipeline serialisation
    loaded = joblib.load(artifact_path)
    assert hasattr(loaded, 'predict'), "Loaded pipeline missing predict()"
    assert hasattr(loaded, 'named_steps'), "Loaded pipeline missing named_steps"
    assert 'scaler' in loaded.named_steps, "Missing 'scaler' step"
    assert 'pca'    in loaded.named_steps, "Missing 'pca' step"
    assert 'kmeans' in loaded.named_steps, "Missing 'kmeans' step"
    print(f"  ✓ Pipeline steps confirmed: "
          f"{list(loaded.named_steps.keys())}")

    # Confirm classifier was trained
    assert hasattr(classifier, 'oob_score_'), "RF missing OOB score"
    print(f"  ✓ Downstream RF classifier: "
          f"OOB accuracy = {classifier.oob_score_:.4f}")

    print("\n" + "="*60)
    print("  PHASE 5 COMPLETE — PRODUCTION SYSTEM READY")
    print("="*60)
    print(f"  Pipeline artifact : {artifact_path}")
    print(f"  Pipeline steps    : scaler → pca(6) → kmeans(k=3)")
    print(f"  Inference test    : cluster={result['cluster_label']} | "
          f"dist={result['confidence_score']:.4f}")
    print(f"  Pseudo-labels     : {len(X_pseudo):,} high-confidence samples")
    print(f"  RF OOB accuracy   : {classifier.oob_score_:.4f}")
    print("="*60 + "\n")
