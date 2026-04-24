# 🔗 Graph Analysis Case Study — Bitcoin Alpha Trust Network

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.x-green)](https://networkx.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-latest-orange?logo=pytorch)](https://pytorch-geometric.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Bitcoin%20Alpha%20(SNAP)-lightgrey)](https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A full graph-theoretic analysis of the **Bitcoin Alpha trust network** — a signed, directed social graph where cryptocurrency traders rate one another as trusted or distrusted. The project covers graph construction, centrality analysis, exploratory data analysis, traditional ML models, and a Graph Neural Network (GraphSAGE) for link prediction.

**Author:** CB.PS.I5DAS22019 — Gayathre V

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Stages](#pipeline-stages)
- [Models](#models)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Requirements](#requirements)
- [References](#references)
- [License](#license)

---

## Overview

Trust prediction in online platforms is a critical problem for fraud detection, recommendation systems, and platform safety. This project analyses the Bitcoin Alpha network — a real-world signed social graph — using a layered approach:

1. **Graph theory** to understand network structure and node importance
2. **Traditional ML** with hand-crafted graph features for trust/distrust classification
3. **Graph Neural Networks** that learn structural representations end-to-end

---

## Dataset

**Source:** [Bitcoin Alpha Trust Weighted Signed Network — SNAP (Stanford Network Analysis Project)](https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html)

This is a **who-trusts-whom** network of people who trade using Bitcoin on [Bitcoin Alpha](http://www.btcalpha.com/). Since Bitcoin users are anonymous, the platform maintains a reputation system to prevent transactions with fraudulent or risky users. Members rate other members on a scale of **−10 (total distrust) to +10 (total trust)** in steps of 1. This is the first explicit weighted signed directed network made available for research.

| Column | Description |
|---|---|
| `source` | ID of the rating user |
| `target` | ID of the rated user |
| `rating` | Trust score: −10 (total distrust) to +10 (total trust) |
| `timestamp` | Unix timestamp of the rating event |

**Official network statistics (from SNAP):**

| Metric | Value |
|---|---|
| Nodes | 3,783 |
| Edges | 24,186 |
| Edge weight range | −10 to +10 |
| Positive edges | 93% |

The network's heavy class imbalance (93% positive) and scale-free degree distribution are key challenges addressed in the modelling sections.

A similar network from another Bitcoin platform, **Bitcoin OTC**, is also available at [snap.stanford.edu](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html) and can be used for cross-network generalisation experiments.

---

## Project Structure

```
graph-analysis/
│
├── graph-theory.ipynb       # Main notebook (fully documented)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

The dataset is downloaded directly from SNAP — no manual file management required.

---

## Pipeline Stages

```
Data Loading → Graph Cleaning → Centrality Analysis → EDA → ML Models → GNN → Embeddings
```

### 1. ⚙️ Setup & Data Loading
- Install dependencies (`networkx`, `pandas`, `matplotlib`, `torch_geometric`)
- Load the Bitcoin Alpha edge list directly from SNAP via GitHub mirror
- Check for missing values, duplicate edges, and self-loops
- Construct a `nx.DiGraph` and print basic graph statistics

### 2. 📐 Centrality Analysis
Five centrality measures are computed on the cleaned graph:

| Metric | Interpretation |
|---|---|
| Degree Centrality | Local connectivity / trading activity |
| Closeness Centrality | Speed of reputation propagation |
| Betweenness Centrality | Broker nodes that bridge communities |
| Eigenvector Centrality | Influence weighted by neighbour influence |
| Clustering Coefficient | Local cliquishness / community tightness |

### 3. 🗺️ Graph Visualisation
- Spring layout (force-directed) of the full graph
- Five centrality-coloured visualisations with dual node-size + colour encoding
- Each plot uses a different colormap (viridis, plasma, coolwarm, magma, cividis)

### 4. 🔍 Exploratory Data Analysis
- Trust vs. distrust class distribution (pie chart)
- Feature distributions by trust class (histograms)
- Rating score distribution (−10 to +10)
- Signed network subgraph (green = trust, red = distrust)
- Temporal evolution of rating activity (bar chart by month)
- In-degree and out-degree distributions (log-log scale)
- Community detection via Louvain algorithm

### 5. 🤖 Traditional ML (Random Forest & XGBoost)
**18 hand-crafted graph features per edge:**
- Raw degree (in/out for source and target)
- Signed degree (positive/negative in/out for source and target)
- Trust ratios (proportion of positive ratings, in/out, for source and target)
- Reciprocity (whether a return edge exists and its sign)

**Outputs:** accuracy comparison, confusion matrices, feature importance, ROC curves with AUC.

### 6. 🧠 Graph Neural Network (GraphSAGE)
- **Architecture:** 2-layer GraphSAGE encoder → MLP decoder for link prediction
- **Node features:** 6-dimensional (in/out degree × positive/negative)
- **Training:** Adam optimiser, BCEWithLogitsLoss, 10 epochs
- **Evaluation:** AUC-ROC, accuracy, confusion matrix on held-out test edges

### 7. 📐 Node Embeddings
- Extract 64-dim GNN embeddings after training
- Reduce to 2D with PCA for scatter-plot visualisation
- Colour active-user subgraph nodes by embedding principal component

---

## Models

| Model | Type | Features | Library |
|---|---|---|---|
| Random Forest | Ensemble (Bagging) | 18 graph-derived edge features | scikit-learn |
| XGBoost | Ensemble (Boosting) | 18 graph-derived edge features | xgboost |
| **GraphSAGE** | Graph Neural Network | 6 node structural features | PyTorch Geometric |

---

## Results

> ⚠️ Exact numbers vary by random seed and edge sampling. Run the notebook end-to-end for reproducible results.

**Key findings:**
- Trust ratio features dominate ML model importance — a user's historical rating behaviour is the strongest predictor of edge sign
- Reciprocity is a highly informative feature — mutual trust is common in the network
- GraphSAGE achieves competitive AUC-ROC learning purely from graph structure, without hand-crafted features
- Louvain detects clear community structure with a few large communities and many small peripheral ones

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/graph-analysis-bitcoin.git
cd graph-analysis-bitcoin
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows
```

### 3. Install core dependencies

```bash
pip install -r requirements.txt
```

### 4. Install PyTorch Geometric

For CPU only:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch_geometric
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```

For GPU (CUDA 11.8), replace `cpu` with `cu118` in the URLs above.

---

## Usage

```bash
jupyter notebook graph-theory.ipynb
```

Run all cells top-to-bottom. The dataset is fetched automatically — no local file needed.

> 💡 **Google Colab:** Runs as-is. The install cells handle all dependencies automatically.

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
networkx
scikit-learn
xgboost
torch
torch_geometric
jupyter
```

Install core requirements (PyTorch Geometric needs separate setup as shown above):

```bash
pip install pandas numpy matplotlib seaborn networkx scikit-learn xgboost jupyter
```

---

## References

- S. Kumar, F. Spezzano, V.S. Subrahmanian, C. Faloutsos. *Edge Weight Prediction in Weighted Signed Networks*. IEEE ICDM, 2016. ([PDF](http://cs.stanford.edu/~srijan/pubs/wsn-icdm16.pdf))
- S. Kumar, B. Hooi, D. Makhija, M. Kumar, V.S. Subrahmanian, C. Faloutsos. *REV2: Fraudulent User Prediction in Rating Platforms*. ACM WSDM, 2018. ([PDF](http://cs.stanford.edu/~srijan/pubs/rev2-wsdm18.pdf))
- W.L. Hamilton, R. Ying, J. Leskovec. *Inductive Representation Learning on Large Graphs*. NeurIPS, 2017. ([arXiv:1706.02216](https://arxiv.org/abs/1706.02216))
- J. Leskovec & A. Krevl. *SNAP Datasets: Stanford Large Network Dataset Collection*, 2014. ([snap.stanford.edu](http://snap.stanford.edu/data))

---

## License

This project is licensed under the [MIT License](LICENSE).

---

*Produced as part of a graph analysis case study.*
