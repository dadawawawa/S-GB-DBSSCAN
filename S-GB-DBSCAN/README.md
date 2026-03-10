<!-- README.md -->
# S-GB-DBSCAN: Streaming Granular-Ball DBSCAN

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation for the paper:

> **S-GB-DBSCAN: A Streaming Density-Based Clustering Algorithm via Granular-Ball Computing**

## 🔑 Key Contributions

- **Granular-Ball DBSCAN (GB-DBSCAN)**: Replaces point-level DBSCAN with granular-ball-level clustering, achieving O(n log n + M²) complexity where M ≪ N
- **Streaming Extension (S-GB-DBSCAN)**: Incremental granular-ball maintenance with 5 mechanisms:
  1. Radius-capped absorption
  2. Immediate post-absorb splitting
  3. Incremental label propagation
  4. Label inheritance for new GBs
  5. Stable eps via moving average
- **Ablation study** validating each component's contribution

## 📊 Generated Figures


| Figure | Description |
|--------|-------------|
| Fig 1 | Clustering comparison on 6 synthetic + 3 real datasets |
| Fig 2 | Noise robustness (0–30% noise ratio) |
| Fig 3 | High-dimensional visualization (PCA + t-SNE) |
| Fig 4 | Scalability (n = 1,000 to 50,000) |
| Fig 5 | Streaming ARI/NMI over 10 chunks × 4 streams |
| Fig 6 | Granular-ball statistics evolution |
| Fig 7 | Parameter k sensitivity analysis |
| Fig 8 | Ablation study |


## 🚀 Quick Start

### Requirements

```bash
pip install -r requirements.txt