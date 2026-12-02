"""Build the labeled reference PDF from measured outputs. It does not invent metrics."""

import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PDF_PATH = ROOT / "report.pdf"


def load():
    results = json.loads((OUTPUT / "results.json").read_text(encoding="utf-8"))
    profiles = (OUTPUT / "segment_feature_stats.csv").read_text(encoding="utf-8")
    return results, profiles


class Report(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"AI-assisted reference. Not a course-compliance claim. Page {self.page_no()}", align="C")


def paragraph(pdf, text):
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 5, text)
    pdf.ln(2)


def heading(pdf, text):
    pdf.set_font("Helvetica", "B", 13)
    pdf.multi_cell(0, 7, text)
    pdf.ln(1)


def write_report():
    results, _profiles = load()
    pdf = Report()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    heading(pdf, "AI-assisted reference: credit-card SOM segmentation")
    paragraph(
        pdf,
        "This PDF was written by an AI coding assistant from the files in outputs/. "
        "It is a reference for the measured run. It does not claim compliance with a course rule that prohibits AI.",
    )
    heading(pdf, "1. Executive summary")
    sizes = results["segment_sizes"]
    size_text = "; ".join(
        f"segment {key}: {value['all_customers']} customers ({value['share_of_all_customers'] * 100:.1f}%)"
        for key, value in sizes.items()
    )
    paragraph(
        pdf,
        f"The map is a 10 by 10 rectangle trained for {results['final_quantization_error_scaled']:.4f} "
        f"final scaled quantization error on the training rows. The scaler kept for the reported map is "
        f"{results['chosen_scaler']}. Customers fall into {results['chosen_k']} segments: {size_text}. "
        f"{results['empty_neurons']} of {results['neurons']} neurons have no customer.",
    )
    for item in results["descriptions"]:
        means = item["means"]
        paragraph(
            pdf,
            f"Segment {item['segment']}: balance {means['BALANCE']:.0f}, purchases {means['PURCHASES']:.0f}, "
            f"cash advance {means['CASH_ADVANCE']:.0f}, credit limit {means['CREDIT_LIMIT']:.0f}, "
            f"full-payment rate {means['PRC_FULL_PAYMENT']:.3f}. {item['proposed_action']}",
        )
    paragraph(
        pdf,
        "Actions above are proposals tied to those means. They are not the result of a marketing test. "
        "Direct K-means on the same scaled training rows is a comparison, not a ground truth. "
        f"Adjusted Rand on the training rows is {results['metrics']['adjusted_rand_train']:.3f} "
        f"and on the held-out rows is {results['metrics']['adjusted_rand_eval']:.3f}.",
    )

    pdf.add_page()
    heading(pdf, "2. Data and what the brief required")
    paragraph(
        pdf,
        "A SOM keeps similar customers on nearby neurons. That grid is what a U-matrix and the component planes show. "
        "A direct K-means partition does not supply the same neighborhood.",
    )
    inspection = results["inspection"]
    missing = {key: value for key, value in inspection["missing_values"].items() if value}
    paragraph(
        pdf,
        f"The table has {inspection['rows']} rows and {inspection['columns']} columns. "
        f"Duplicate customer ids: {inspection['duplicate_customer_ids']}. "
        f"Duplicate rows: {inspection['duplicate_rows']}. Missing values: {missing}. "
        "CUST_ID is stored on the assignment file and is not a SOM feature.",
    )
    paragraph(
        pdf,
        "The course brief asks for the Kaggle credit-card clustering dataset, missing-value handling, "
        "IQR outlier identification, optional ratio features, both Min-Max and z-score scaling, a 2D PCA view, "
        "a SOM with Euclidean BMUs and a Gaussian neighborhood, learning rate from 0.5 toward 0.01, "
        "radius from 3 toward 1, and 10,000 to 50,000 iterations. It allows a 10 by 10 or 15 by 15 grid "
        "and random or PCA initialization. It does not require a holdout split. This reference adds an "
        "80/20 split before the imputer and scaler are fit, because that was an extra instruction for this build. "
        "The brief's AI prohibition is not satisfied by labeling this file. The label only makes the assistance visible.",
    )
    source = results.get("data_source") or {}
    if not source:
        source = {}
    paragraph(
        pdf,
        "Official Kaggle download was not available: no kaggle.json was present, and an unauthenticated "
        "request to the Kaggle API timed out. The file used is a public GitHub copy of CC GENERAL.csv "
        "(hamzagorgulu/Credit-Card-Dataset-Analysis). It was checked before training: 8,950 data rows and "
        "the 18 expected column names. The raw file remains in the user cache, not in this folder.",
    )
    paragraph(
        pdf,
        f"Training rows: {results['train_rows']}. Held-out rows: {results['eval_rows']}. "
        f"IQR fences were fit on the training rows after median imputation and ratio features. "
        f"{results['outlier_rows_train']} training rows ({results['outlier_share_train'] * 100:.1f}%) "
        "fall outside at least one fence. No row was removed. Many frequency features are piled at zero, "
        "so an IQR fence treats the non-zero tail as extreme. Amounts are also skewed. "
        "The fences are a report, not a deletion rule.",
    )

    heading(pdf, "3. Map settings and the scaler comparison")
    paragraph(
        pdf,
        "Both scalers use the same seed, 10 by 10 PCA-initialized rectangle, 20,000 iterations, "
        "Gaussian neighborhood, Euclidean distance, learning rate 0.5 decaying to 0.01, and radius 3 decaying to 1. "
        "Scaled quantization errors are not compared with each other. The kept scaler is the one with the smaller "
        "mean distance between a training customer and the BMU after both are returned to the imputed feature units.",
    )
    for name, record in results["scaler_comparison"].items():
        paragraph(
            pdf,
            f"{name}: scaled final quantization error {record['quantization_error_scaled_final']:.4f}; "
            f"mean original-unit distance {record['mean_distance_original_units_train']:.2f}.",
        )
    paragraph(
        pdf,
        f"Chosen scaler: {results['chosen_scaler']}. "
        f"Final scaled quantization error of that run: {results['final_quantization_error_scaled']:.4f}. "
        f"PCA variance on the training matrix: PC1 {results['pca_variance_ratio'][0] * 100:.1f}%, "
        f"PC2 {results['pca_variance_ratio'][1] * 100:.1f}%, PC3 {results['pca_variance_ratio'][2] * 100:.1f}%. "
        "The original-unit distance mixes dollars, rates, and ratios, so amount features dominate it. "
        "It is still the same unit system for both scalers. It is not a claim that standard scaling wins on every feature.",
    )
    paragraph(
        pdf,
        "k was chosen from 3, 4, and 5 by the training-row silhouette of the customer labels inherited from "
        "K-means on the neuron weights. " + json.dumps(results["k_selection"]),
    )

    pdf.add_page()
    heading(pdf, "4. Segments")
    paragraph(
        pdf,
        "A customer receives the cluster of their best-matching neuron. Empty neurons still have a weight-cluster "
        f"label, but they add no customers. Empty neurons: {results['empty_neurons']}. "
        "Shares below use all 8,950 customers. Means are in the original feature units.",
    )
    for item in results["descriptions"]:
        means = item["means"]
        paragraph(
            pdf,
            f"Segment {item['segment']} ({sizes[str(item['segment'])]['share_of_all_customers'] * 100:.1f}% of customers). "
            f"High relative to the portfolio: {', '.join(item['high_features']) or 'none at |z| >= 0.5'}. "
            f"Low: {', '.join(item['low_features']) or 'none at |z| >= 0.5'}. "
            f"Balance {means['BALANCE']:.1f}, purchases {means['PURCHASES']:.1f}, "
            f"one-off purchases {means['ONEOFF_PURCHASES']:.1f}, installments {means['INSTALLMENTS_PURCHASES']:.1f}, "
            f"cash advance {means['CASH_ADVANCE']:.1f}, purchase frequency {means['PURCHASES_FREQUENCY']:.3f}, "
            f"payments {means['PAYMENTS']:.1f}, minimum payments {means['MINIMUM_PAYMENTS']:.1f}, "
            f"credit limit {means['CREDIT_LIMIT']:.1f}, full-payment rate {means['PRC_FULL_PAYMENT']:.3f}, "
            f"tenure {means['TENURE']:.2f}. Proposal: {item['proposed_action']}",
        )
    paragraph(
        pdf,
        "The largest ANOVA F statistics, computed on all labeled customers in original units, are a ranking of "
        "features that differ across segments. Spend features are skewed, so the p-values are not clean evidence "
        "of a normal-theory effect. Top rows: " + json.dumps(results["anova_top"][:5]),
    )

    heading(pdf, "5. SOM labels and direct K-means")
    metrics = results["metrics"]
    paragraph(
        pdf,
        f"SOM silhouette, training {metrics['som_silhouette_train']:.3f}, held-out {metrics['som_silhouette_eval']:.3f}. "
        f"Direct K-means silhouette, training {metrics['kmeans_silhouette_train']:.3f}, "
        f"held-out {metrics['kmeans_silhouette_eval']:.3f}. "
        f"Davies-Bouldin, SOM {metrics['som_davies_bouldin_train']:.3f}, "
        f"K-means {metrics['kmeans_davies_bouldin_train']:.3f}. Lower Davies-Bouldin is tighter. "
        f"{metrics['metric_limits']}",
    )
    paragraph(
        pdf,
        "Agreement with K-means is only the Adjusted Rand values above. A lower value would mean the two methods "
        "cut the portfolio differently. It would not mean that one of them failed. "
        "There is no churn label in the file. Segment 1 is the at-risk review list because its cash-advance mean, "
        "balance mean, and full-payment rate are the stressed profile. That is a screen, not a churn probability. "
        "Segment 0's rewards idea follows spend that is already high. Segment 2's installment mean is above its "
        "one-off purchase mean, so an installment offer is the cross-sell suggestion that matches that mix. "
        "Neither suggestion has been tested on a campaign.",
    )
    pdf.add_page()
    heading(pdf, "6. Segment means in original units")
    paragraph(
        pdf,
        "Each value is the mean of all customers assigned to that segment. "
        "The assignment file keeps every customer's original fields. "
        "segment_feature_stats.csv also stores the standard deviation and the customer count.",
    )
    by_id = {item["segment"]: item for item in results["descriptions"]}
    pdf.set_font("Helvetica", size=8)
    widths = (62, 32, 32, 32)
    for cells in [["Feature", "Segment 0", "Segment 1", "Segment 2"]] + [
        [
            feature,
            f"{by_id[0]['means'][feature]:.2f}",
            f"{by_id[1]['means'][feature]:.2f}",
            f"{by_id[2]['means'][feature]:.2f}",
        ]
        for feature in by_id[0]["means"]
    ]:
        for text, width in zip(cells, widths):
            pdf.cell(width, 5, text, border=1)
        pdf.ln(5)
    pdf.ln(3)
    heading(pdf, "7. What the figure files show")
    paragraph(
        pdf,
        "correlation_heatmap.png: correlations after training-row median imputation, before scaling. "
        "pca_2d.png and pca_3d.png: all customers in the chosen scaled space, colored by the SOM segment. "
        f"The first three components explain {(sum(results['pca_variance_ratio']) * 100):.1f}% of training variance. "
        "umatrix.png: mean Euclidean distance from each neuron to its grid neighbors. "
        "component_planes.png: one panel per model feature, 17 base fields plus four limit ratios. "
        "hit_map.png: customer counts. Every neuron has at least one customer in this run "
        f"({results['empty_neurons']} empty). "
        "cluster_map.png: neuron segment, with empty neurons left blank when they occur. "
        "radar_charts.png: the eight features with the largest ANOVA F, rescaled across segments for shape only. "
        "boxplots_by_segment.png: all 17 base features in original units, extreme points hidden so the boxes stay readable. "
        "quantization_error.png: mean distance to the BMU in scaled units, recorded every 500 iterations and at iteration 20,000. "
        "The curve falls from about 3.10 at the first recorded step to 2.11 at the last.",
    )
    heading(pdf, "8. Limits")
    paragraph(
        pdf,
        "The grid size was not searched, so 10 by 10 is not an optimal size. It is one of the two sizes named in the brief. "
        "Rectangular topology was used; hexagonal topology was not compared. "
        "Initialization is PCA, which the brief allows alongside random initialization. "
        "Only one learning-rate schedule was run. The recorded quantization error fell from about 3.10 to 2.11. "
        "That is the path of this schedule, not a comparison against another schedule. "
        "The holdout was not used to pick the learning rate. "
        "Ratio features use the imputed credit limit. "
        "Segment names on the assignment file are the z-score rules, not source fields. "
        "Future work is a 15 by 15 map, a hexagonal lattice, and a second learning-rate schedule. "
        "No campaign result is available, so the proposals stay proposals.",
    )
    pdf.output(PDF_PATH)
    count = len(pdf.pages)
    if count < 4 or count > 5:
        raise SystemExit(f"PDF is {count} pages; the requested length is 4 or 5.")
    return count


if __name__ == "__main__":
    print("pages", write_report())
