# 🪐 Planetary Fate Prediction in 2D Parallel Universes

> **🏆 2nd Place (2/26) on Public (A) & Private (B) Leaderboards — Public A Score: `0.9832`**  
> **Project for the AI4S TEEN CUP 2026 (2nd AI4S Challenge Camp)**  
> Predicting the earliest catastrophic event (collision, ejection, or thermal destruction) and its exact occurrence time for a planet orbiting a 2D three-star system.

---

## 1. Scientific Problem & Background

In a 2D parallel universe containing one planet and three stars, chaotic gravitational interactions can lead to catastrophic planetary fates over a 200-year evolution (2,001 frames at 0.1-year intervals).

Given 600 labeled training trajectories (in global absolute coordinates) and 400 unlabeled evaluation trajectories (in planet-centered relative coordinates), this project solves three tasks:
- **Q1 (Collision):** Earliest collision (`event = 1`) and its occurrence time.
- **Q2 (Dynamical Destruction):** Earliest event among collision (`1`) and ejection (`2`).
- **Q3 (Full Fate):** Earliest event among collision (`1`), ejection (`2`), and thermal destruction (`3`).

---

## 2. Key Challenges & My Approach

Instead of treating the trajectories purely as a black-box tabular problem, this solution combines **physics-informed signal extraction**, **data-driven rule calibration**, and **leakage-free model selection**:

- **Coordinate Alignment:** Transformed the global absolute coordinates in `train/` into planet-centered relative coordinates (`star_i - planet`) to unify the reference frame with `val/` and `test/`.
- **Physics-Informed Signal Extraction:** Derived three core physical signals directly from the relative star positions at every frame:
  - `dmin` (minimum star-planet distance) $\rightarrow$ **Collision (Event 1)**
  - `rcom` (distance to the three-star barycenter) $\rightarrow$ **Ejection (Event 2)**
  - `flux` (total incident stellar flux, $\sum 1/d_i^2$) $\rightarrow$ **Thermal Destruction (Event 3)**
- **Data-Driven Physical Rule Calibration:** All thresholds and persistence windows are learned from the training set rather than hardcoded:
  - *Collision:* Optimal distance threshold calibrated from the separation gap between positive and negative frames.
  - *Ejection:* Jointly tuned barycenter distance threshold $R$ and consecutive frame persistence $N$ (`rcom > R` for $\ge N$ frames).
  - *Thermal Destruction:* Modeled planetary thermal inertia via Exponential Moving Average (EMA) over transformed stellar flux (supporting both overheating and overcooling branches), and automatically benchmarked it against a boundary-focused `HistGradientBoostingClassifier` using an onset-aware cost function.
- **Experiment-Level Cross-Validation & ML Fallback:** Built a trajectory-level `RandomForest` (Classifier + Regressor) pipeline using extended dynamical features (sorted/pairwise star distances, velocities via `np.gradient`, log-flux rates, quantiles, and multi-window time fingerprints). To prevent frame-level data leakage and overfitting, each task (Q1–Q3) selects between the calibrated physics model and the Random Forest via **experiment-level K-Fold CV** evaluated strictly on the official competition metric.

---

## 3. Results

The competition evaluates each task using a combined metric: `0.7 × Macro-F1 + 0.3 × Time Score`, averaged equally across Q1, Q2, and Q3.

| Submission / Benchmark | Leaderboard Score | Notes |
| :--- | :---: | :--- |
| Official Baseline | `0.5195` | Provided by organizers |
| Reference Result | `0.8234` | Official scientific committee reference |
| **My Solution** | **`0.9909`** | **2nd Place (2/26) on Public A & Private B Leaderboards** |

![Leaderboard Ranking](figures/leaderboard.png)

---

## 4. Repository Structure

```text
ai4s-planetary-fate-prediction/
├── notebooks/       # Main solution Jupyter Notebook (.ipynb)
├── figures/         # Leaderboard screenshot (leaderboard.png)
└── README.md
