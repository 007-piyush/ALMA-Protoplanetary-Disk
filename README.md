# 🌌 ALMA Protoplanetary Disk Unsupervised Clustering
### Synthetic 1250 μm Continuum Observations — Feature Extraction & Planet-Signature Discovery

---

## Overview

This notebook implements a **fully automated, end-to-end unsupervised machine learning pipeline** for clustering ALMA synthetic protoplanetary disk images. The pipeline is designed to recover physically meaningful groupings — particularly clustering disks by **planet presence and multiplicity**.

### Pipeline Architecture
```
FITS Data → Preprocessing → Augmentation
                                 ↓
                   Convolutional Autoencoder (CAE)
                       (Feature Extraction)
                                 ↓
                   UMAP Dimensionality Reduction
                                 ↓
                        HDBSCAN Clustering
                                 ↓
             Visualization + Cluster Characterization
```

### Key Design Choices
- **Convolutional Autoencoder**: Learns compact latent representations sensitive to morphological features (gaps, rings, spirals — planetary signatures) rather than global orientation
- **Rotation-invariant augmentation**: Prevents the model from clustering by viewing angle
- **UMAP + HDBSCAN**: State-of-the-art non-linear dimensionality reduction + density-based clustering that handles arbitrary cluster shapes and noise
- **Silhouette + Davies-Bouldin scoring**: Quantitative cluster quality metrics


---
