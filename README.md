# Credit Card Customer Segmentation

This folder is an AI-assisted reference project. It does not claim compliance with a course rule that prohibits AI. The measured numbers below come from `python train.py` in this environment. They are not placeholders.

The course brief asks for the Kaggle credit-card clustering dataset, IQR outlier identification, a comparison of Min-Max and z-score scaling, and a SOM. It allows a 10 by 10 or 15 by 15 grid, rectangular or hexagonal topology, and random or PCA initialization. This run uses a 10 by 10 rectangle, PCA initialization, a Gaussian neighborhood, and Euclidean BMUs. The brief's learning-rate path (0.5 toward 0.01), radius path (3 toward 1), and iteration range (10,000 to 50,000) are followed: 20,000 iterations, with quantization error recorded every 500 iterations and on the last step.

One split in this folder goes beyond that brief. An 80/20 row split (seed 42) is taken before the median imputer and the scaler are fit. The brief does not require a holdout. The SOM and both scalers see only the training rows. Every customer is then mapped for the assignment file. A 15 by 15 grid, a hexagonal lattice, and random initialization were not searched. 10 by 10 is not claimed to be an optimal size.

## Data

Requested dataset: [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata).

Official download did not run. There is no `%USERPROFILE%\.kaggle\kaggle.json`, and this request timed out:

`https://www.kaggle.com/api/v1/datasets/download/arjunbhasin2013/ccdata`

The file used is a public copy of the same table:

`https://raw.githubusercontent.com/hamzagorgulu/Credit-Card-Dataset-Analysis/main/CC%20GENERAL.csv`

It was checked before training: 8,950 data rows and these columns: `CUST_ID`, `BALANCE`, `BALANCE_FREQUENCY`, `PURCHASES`, `ONEOFF_PURCHASES`, `INSTALLMENTS_PURCHASES`, `CASH_ADVANCE`, `PURCHASES_FREQUENCY`, `ONEOFF_PURCHASES_FREQUENCY`, `PURCHASES_INSTALLMENTS_FREQUENCY`, `CASH_ADVANCE_FREQUENCY`, `CASH_ADVANCE_TRX`, `PURCHASES_TRX`, `CREDIT_LIMIT`, `PAYMENTS`, `MINIMUM_PAYMENTS`, `PRC_FULL_PAYMENT`, `TENURE`.

The raw file stays outside this folder, at `%USERPROFILE%\.cache\cc_clustering\CC_GENERAL.csv`. `CUST_ID` is kept on the assignment file and is not a model feature. Missing values in this file: `CREDIT_LIMIT` 1, `MINIMUM_PAYMENTS` 313. Duplicate ids: 0. Duplicate rows: 0.

Median imputation and IQR fences are fit on the training rows only. 4,974 of 7,160 training rows (69.5%) cross at least one fence. Frequency features are piled at zero, so the fence marks the non-zero tail. No row is removed.

Ratio features, computed after imputation, are `PURCHASES_TO_LIMIT`, `CASH_ADVANCE_TO_LIMIT`, `PAYMENTS_TO_LIMIT`, and `BALANCE_TO_LIMIT`. A non-positive credit limit becomes a zero ratio.

## Setup

Commands use the dedicated virtual environment for this project. Do not install these packages into another assignment environment.

```powershell
py -3 -m venv D:\AfterQuery\venvs\ninad_a4_som
D:\AfterQuery\venvs\ninad_a4_som\Scripts\python.exe -m pip install -r D:\AfterQuery\Credit_Card_Customer_Segmentation\requirements.txt
```

CPU only. NumPy, pandas, matplotlib, scikit-learn, SciPy, and fpdf2 are the runtime dependencies. The SOM does not use a GPU.

## Run

From this folder:

```powershell
D:\AfterQuery\venvs\ninad_a4_som\Scripts\python.exe train.py
D:\AfterQuery\venvs\ninad_a4_som\Scripts\python.exe validate.py
D:\AfterQuery\venvs\ninad_a4_som\Scripts\python.exe report_pdf.py
```

`train.py` writes `outputs/`. `validate.py` reloads the weights, the preprocessor, and the assignment file, recomputes BMUs, and checks that each customer's segment is the cluster of that BMU. `report_pdf.py` writes `report.pdf` from `outputs/results.json`. The notebook `experiments.ipynb` only reads those saved files.

The virtual environment used for the recorded run lives at `D:\AfterQuery\venvs\ninad_a4_som` (Python 3.13). It is not part of the zip.

## Measured sample

Seed 42 for the split, the SOM, K-means, and PCA. Training rows 7,160. Held-out rows 1,790.

| Scaler | Final quantization error (scaled units) | Mean distance to BMU after inverse transform |
| --- | ---: | ---: |
| Min-Max | 0.2882 | 4070.80 |
| Standard | 2.1112 | 3197.62 |

Scaled errors are not compared with each other. Standard scaling is the map used for segments and figures because its original-unit distance is smaller. Amount features dominate that distance because dollars and rates share one Euclidean sum. Both weight files are saved: `outputs/som_weights_minmax.npy` and `outputs/som_weights_standard.npy`. `outputs/som_weights.npy` is the standard-scaler map.

Neuron weights were clustered with K-means for k = 3, 4, and 5. Training-customer silhouette was 0.166, 0.143, and 0.157. k = 3 was kept. Empty neurons in this run: 0 of 100. Segment sizes use customers, not neurons.

| Segment | Customers | Share | Balance | Purchases | Cash advance | Full-payment rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,307 | 14.6% | 2130.38 | 3992.80 | 510.92 | 0.303 |
| 1 | 2,680 | 29.9% | 3101.84 | 273.56 | 2499.95 | 0.022 |
| 2 | 4,963 | 55.5% | 585.27 | 609.90 | 280.73 | 0.185 |

Segment 0, labeled High-purchase payers, is high on one-off purchase frequency, purchase transactions, and purchases, and its full-payment rate is above the portfolio average. A rewards offer matches that profile better than a balance-transfer offer.

Segment 1, labeled Cash-advance users, is high on cash-advance frequency, cash-advance transactions, and balance, and low on purchase frequency. Cash-advance activity is high and purchase volume is below the portfolio average. A fee review and a repayment plan match that profile better than a purchase reward. The file has no churn label. This segment is the at-risk review list because of that measured profile, not because a churn model was fit.

Segment 2, labeled Moderate-activity majority, has no feature at least 0.5 standard deviations from the portfolio mean. It is the majority of the book. A small reactivation offer matches that profile better than a credit-limit increase. Its mean installment purchases (342.62) are above its mean one-off purchases (267.68), so an installment-linked offer is the cross-sell suggestion that matches that mix. It has not been tested.

Those names are rules applied after the run. They are stored on the assignment file and are not source columns. `cluster_profiles.md` records the same measured profiles.

Direct K-means with the same k, the same scaled training rows, and the same held-out rows:

| | SOM | Direct K-means |
| --- | ---: | ---: |
| Silhouette, training | 0.166 | 0.175 |
| Silhouette, held-out | 0.166 | 0.173 |
| Davies-Bouldin, training | 1.848 | 1.785 |

Adjusted Rand between the two labelings: 0.630 on training rows and 0.632 on held-out rows. Silhouette and Davies-Bouldin reward compact groups in the scaled space. They do not measure whether an offer will work. Adjusted Rand is agreement, not accuracy. The modest silhouette means the groups overlap.

The first three principal components explain 24.0%, 18.4%, and 10.2% of training variance in the chosen scaled space.

## Outputs

- `outputs/som_weights.npy`, `som_weights_standard.npy`, `som_weights_minmax.npy`
- `outputs/neuron_clusters.npy`, `preprocessor.json`, `config.json`
- `outputs/train_indices.npy`, `eval_indices.npy`
- `outputs/customer_assignments.csv` (id, split, original features, BMU, SOM segment, K-means segment, segment name)
- `outputs/preprocessed_with_clusters.csv` (scaled features and SOM labels)
- `cluster_profiles.md`
- `outputs/segment_feature_stats.csv`, `anova_features.csv`, `feature_distributions.csv`
- `outputs/quantization_history.csv`, `results.json`
- `outputs/figures/`: correlation heatmap, raw feature histograms, 2D PCA, 3D PCA, U-matrix, component planes, hit map, cluster map, radar charts, box plots, quantization-error curve
- `report.pdf`: AI-assisted reference, 4 pages, page 1 is the executive summary

`validate.py` confirmed 8,950 assignment rows, unique customer ids, a disjoint split covering every row, BMUs recomputed from the saved weights, and segment labels equal to the BMU neuron's cluster.
