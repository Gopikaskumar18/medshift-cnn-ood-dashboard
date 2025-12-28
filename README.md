Explainable CNN for Medical Image Shift Detection (ISIC 2019)
This project builds an explainable CNN pipeline that can detect when skin‑lesion images are out‑of‑distribution (OOD) due to distribution shift (e.g., different scanner/lighting) and visualizes this behavior in a Tableau dashboard.

Dashboard:
https://public.tableau.com/views/MedshiftDashboardCNN/AverageOODScoreNormalvsShiftedImages?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link

Problem
CNNs trained on medical images often fail silently when conditions change: new scanners, different patient populations, or altered acquisition settings. Models may still output confident predictions, even though the input is unlike the training data.
​

This project tackles the question:

“Can we detect when our skin‑lesion classifier is seeing shifted images and treat those predictions as unreliable?”

Data and model
Dataset: ISIC 2019 skin lesion classification (8 diagnostic classes: AK, BCC, BKL, DF, MEL, NV, SCC, VASC).
​

Preprocessing:

Original class folders are consolidated into data/processed/isic2019/images/.

isic_labels.csv stores image, label, class_name for 25k+ images.

Data is split into Train (70%), ID test (15%), shifted/OOD test (15%) using split_id_ood.py.

Model: ResNet‑18 with ImageNet pretrained weights, final FC layer replaced with 8‑class head and fine‑tuned on ISIC.
​

Training scripts:

preprocess_isic_from_folders.py – builds images/ and isic_labels.csv.

train.py – trains ResNet‑18 and saves models/resnet_isic_best.pt.

Distribution shift and OOD scoring
Simulated distribution shift
To mimic a new scanner / acquisition change, the OOD test split uses stronger image transformations:

Increased brightness/contrast (ColorJitter).

Gaussian blur to simulate different resolution/denoising.

The same underlying lesions are used, but their appearance is shifted relative to the training distribution.

Mahalanobis OOD score
For OOD detection, the project uses a Mahalanobis‑based distance in feature space, a common approach in medical imaging.
​

Steps:

Pass each image through the trained ResNet‑18 and take the penultimate layer features (512‑dim vector).

On ID test features, estimate a Gaussian with mean 
μ
μ and covariance 
Σ
Σ using EmpiricalCovariance.
​

For any feature vector 
z
z, compute the Mahalanobis distance:

OODScore
(
z
)
=
(
z
−
μ
)
T
Σ
−
1
(
z
−
μ
)
OODScore(z)= 
(z−μ) 
T
 Σ 
−1
 (z−μ)
 
Higher scores mean the feature is farther from the “normal” training distribution and is more likely OOD.
​

Scripts:

extract_features.py – saves ID/OOD feature matrices and labels.

compute_mahalanobis.py – computes OOD scores and writes results/medshift_results.csv.

add_predictions.py – adds model predictions, confidence, and correctness to produce medshift_results_with_preds.csv.

Each row of medshift_results_with_preds.csv contains:

image – filename.

true_label – ground‑truth class ID.

split – "id" or "ood_shifted".

ood_score – Mahalanobis OOD distance.

pred_label – predicted class ID.

pred_conf – predicted probability for that class.

correct – 1 if prediction matches true_label, else 0.

Tableau dashboard
The Tableau Public dashboard consumes medshift_results_with_preds.csv and provides three key views.

1. Average OOD Score: Normal vs Shifted Images
Sheet: Average OOD Score: Normal vs Shifted Images

View: Point/boxplot of OOD score grouped by split (id vs ood_shifted).

Insight:

Shifted images have higher average OOD scores, confirming that Mahalanobis distance recognizes them as farther from the training distribution.

This suggests the OOD detector can flag potentially unreliable inputs before the model makes a hard decision.
​

2. Confidence vs OOD Score
Sheet: Confidence vs OOD Score

View: Scatter plot:

X‑axis: Ood Score (how unusual the image is).

Y‑axis: Pred Conf (model’s predicted probability for its chosen class).

Color: Correct (1 = correct, 0 = wrong).

Insight:

Many correct predictions cluster at lower OOD scores with high confidence.

As OOD score increases, confidence becomes more scattered and the density of incorrect points (Correct = 0) rises.

This demonstrates that high OOD score correlates with unreliable predictions, and such cases should trigger alerts or human review.


How to run locally
bash
1. Preprocess data
python -m src.preprocess_isic_from_folders --raw_dir data/raw/isic2019 --out_dir data/processed/isic2019

2. Train classifier
python -m src.train --data_root data/processed/isic2019 --save_dir models --epochs 5 --batch_size 32

3. Split into Train / ID / OOD
python -m src.split_id_ood --data_root data/processed/isic2019

4. Extract features
python -m src.extract_features --data_root data/processed/isic2019 --model_path models/resnet_isic_best.pt --out_dir results/features

5. Compute OOD scores
python -m src.compute_mahalanobis --data_root data/processed/isic2019 --feat_dir results/features --out_dir results

6. Add predictions and confidence
python -m src.add_predictions --data_root data/processed/isic2019 --model_path models/resnet_isic_best.pt --results_dir results
Then open results/medshift_results_with_preds.csv in Tableau and use the published dashboard for interactive exploration.
​