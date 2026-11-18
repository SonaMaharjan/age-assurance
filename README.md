# Facial Age Estimation for Age Assurance
### *Error Analysis, Algorithmic Fairness, and Image-Quality Robustness*

---

## Executive Summary

Age assurance is the process of verifying a person's approximate age without requiring them to upload sensitive identity documents like passports, national ID cards, or driver's licenses. Driven by global child protection regulations (such as the UK Online Safety Act, the EU Digital Services Act, and the EU AI Act), digital platforms increasingly rely on computer vision models to estimate age directly from a selfie.

However, real-world deployment presents three fundamental challenges:
1. **The Human Agreement Ceiling:** Humans estimating age from faces achieve only ~60% exact agreement. High exact accuracy is bounded by natural human biological variance.
2. **Algorithmic Fairness:** Do age estimation models perform equally across gender, racial, and intersectional subgroups, or do they create unlawful disparate impact?
3. **Real-World Camera Degradation:** In production, users submit photos with motion blur, poor indoor lighting, low resolution, or mobile compression. At what point does model accuracy collapse, and does poor quality exacerbate demographic bias?

This repository contains a full, end-to-end applied computer vision investigation addressing these questions. Using **97,698 facial images** from the FairFace benchmark across 7 racial categories and 14 intersectional subgroups, we train, test, fairness-audit, and stress-test deep convolutional architectures to establish an operational, production-ready age assurance system.

---

## Performance Benchmark At-A-Glance

All models were evaluated on an independent, held-out test set of **14,655 faces** never seen during training or validation:

| Model Architecture | Input Resolution | Test Accuracy (Exact) | Macro-F1 Score | Off-By-One Accuracy (+/- 1 Bracket) | Cross-Entropy Loss |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Statistical Majority Baseline** | N/A | 29.57% | 0.076 | 62.18% | 1.558 |
| **3-Block ConvNet (Scratch)** | 224 x 224 | 35.07% | 0.354 | 75.54% | 1.440 |
| **ResNet50 (Frozen Backbone)** | 224 x 224 | 48.95% | 0.491 | 89.21% | 1.152 |
| **ResNet50 (Fine-Tuned + Aug)** | **224 x 224** | **55.78%** | **0.568** | **94.12%** | **1.013** |

### Key Insight on Accuracy:
While 55.78% exact accuracy might look modest in standard object recognition, in facial age estimation it is exceptionally high. Crowdsourced human annotators agree with each other only ~60% of the time on apparent age (the Bayes error rate ceiling). Published benchmarks on FairFace (Kärkkäinen & Joo, 2021) achieved ~59.7%. Furthermore, **94.12% of ResNet50 predictions are within +/- 1 adjacent age bracket**, providing a reliable safety foundation for tiered age verification.

---

## Project Architecture & Roadmap

```
Phase 1: Data Ingestion & Stratified Splitting  --> 01_data_ingestion_and_eda.ipynb
Phase 2: Architecture Design & Fine-Tuning       --> 02_model_training.ipynb
Phase 3: Model Evaluation & Metric Baselines    --> 03_model_testing.ipynb
Phase 4: Demographic Disparities Audit          --> 04_demographic_disparities.ipynb
Phase 5: Image-Quality Robustness Stress-Test   --> 05_image_quality_robustness.ipynb
Phase 6: Operational Policy Simulation (Next)   --> 06_policy_simulation.ipynb
```

---

## Detailed Project Walkthrough

### Phase 1: Data Ingestion, Consolidation & EDA
* **Dataset:** Hugging Face FairFace (`0.25` margin padding). The 0.25 margin provides a tight crop that preserves critical age markers (forehead lines, jawline, neck, and hairline) while eliminating background distractions.
* **Consolidation into 6 Ordinal Brackets:** FairFace's original 9 age bins were merged into 6 operationally meaningful categories to eliminate sample starvation at the extreme tails and match real-world regulatory policy boundaries:
  * `0-9` (Children)
  * `10-19` (Teens / Minor threshold)
  * `20-29` (Young adults / Dominant cohort)
  * `30-39` (Working adults)
  * `40-59` (Middle-aged adults)
  * `60+` (Seniors)
* **Stratified 70 / 15 / 15 Split:** A total of 97,698 faces were partitioned into:
  * **Train (68,388 faces):** Used strictly for backpropagation weight updates.
  * **Validation (14,655 faces):** Used for checkpoint selection and early stopping.
  * **Test (14,655 faces):** Locked away and evaluated strictly once to prevent data snooping.
  * **Stratification Matrix:** Stratified across 84 demographic strata (`6 age classes x 2 genders x 7 races`), ensuring every demographic intersection is proportionally represented in all splits.

---

### Phase 2: Model Architecture & Training Strategy

We evaluated two distinct paradigms:

#### 1. Minimal Architectural Baseline (3-Block ConvNet from Scratch)
* 3 convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPooling2D -> Dropout) followed by Dense layers (~300,000 parameters).
* **Role:** A scientific control answering: *What performance can a shallow network achieve on raw pixels without pre-existing knowledge?*
* **Outcome:** Achieved 35.71% validation accuracy. The model was bounded by **underfitting** due to a small receptive field that could not span full facial geometry.

#### 2. Deep Residual Transfer Learning & Fine-Tuning (ResNet50)
* **Stage 1 (Feature Extraction):** Loaded pre-trained ImageNet weights with all 50 layers frozen. Trained only the custom classification head. Accuracy reached **48.95%**.
* **Stage 2 (Fine-Tuning):**
  * **Selective Unfreezing:** Deep layers in ImageNet networks recognize generic objects (cars, dogs). We selectively unfroze the top residual block (`conv5_block1`, `conv5_block2`, `conv5_block3`), allowing deep convolutional kernels to specialize in facial wrinkles, skin elasticity, and bone structure.
  * **Micro Learning Rate (1e-5):** Dropping the learning rate by 100x prevented **catastrophic forgetting** (destroying pre-trained visual primitives with massive gradient updates).
  * **Data Augmentation:** Applied gentle rotation (5%), contrast shifts (10%), and horizontal flips to regularize the unfrozen parameter space.
* **Resolution Ablation (128x128 vs 224x224):** ResNet50 gained +4.3% accuracy at native 224x224 (44.63% -> 48.95%), proving that deep networks require native resolution to resolve fine facial wrinkles.

---

### Phase 3: Demographic Disparities & Algorithmic Fairness Audit

Using the 14,655 held-out test predictions, we audited algorithmic fairness across **Gender**, **7 Racial Categories**, and **14 Intersectional Subgroups** (Race x Gender) under the framework of the **EU AI Act (Article 10)**, **GDPR Recital 71**, and the **Four-Fifths (80%) Rule**:

#### 1. Gender Disparity & Directional Error Asymmetry
* **Exact Accuracy:** Male accuracy was **57.31%**; Female accuracy was **54.05%** (a 3.26 percentage point gap).
* **Systematic Directional Bias:**
  * Women are systematically predicted **younger** than their true age (mean directional error: **-0.096 brackets**).
  * Men are systematically predicted **older** than their true age (mean directional error: **+0.067 brackets**).
  * **Societal & Biological Cause:** Cosmetic use, hair styling, societal anti-aging skincare, and makeup smooth high-frequency facial gradients, biasing computer vision models toward younger predictions for adult women.

#### 2. Racial Disparities
* Accuracy spread ranged from **53.46% (Black)** to **58.02% (Middle Eastern)**, a maximum gap of 4.56 percentage points.
* Middle Eastern, Latino, White, and East Asian groups all achieved 55% to 58% accuracy, while Black and Indian groups experienced lower exact bracket precision.

#### 3. Intersectional Compounding (14 Subgroups)
* Aggregate racial statistics obscure severe gender-race interactions:
  * **Middle Eastern Males** achieved the highest accuracy: **58.9%**.
  * **Black Females** achieved the lowest accuracy: **49.5%**.
  * **The Intersectional Gap:** While Black males scored 57.4%, Black females dropped to 49.5% (an ~8-point intersectional penalty).
* **Regulatory Four-Fifths (80%) Compliance:**
  $$\text{Disparity Ratio} = \frac{\text{Lowest Subgroup Accuracy}}{\text{Highest Subgroup Accuracy}} = \frac{49.5\%}{58.9\%} = 84.0\%$$
  Because 84.0% exceeds the 80.0% statutory threshold, the model satisfies standard non-discrimination benchmarks under clean imaging conditions.

---

### Phase 4: Image-Quality Robustness Stress-Testing

Real-world users submit selfies taken with shaky hands, low-end webcams, in dark rooms, or compressed over messaging apps. In notebook `05`, we stress-tested ResNet50 against four realistic camera corruptions across 5 severity levels:

```
Robustness Spectrum:
[Low Light] < [Low Resolution] < [Gaussian Blur] < [JPEG Compression]
(Most Fragile)                                       (Most Resilient)
```

#### 1. Quantitative Degradation & Cliff Edges

| Perturbation Type | Clean Acc | Sev 1 Acc | Sev 3 Acc | Sev 5 Acc | Retention (Sev 5 / Clean) | Operational Cliff Edge |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Low Light** | 58.3% | 47.7% | 39.0% | 22.3% | 38.3% | **gamma < 0.4 (Earliest drop)** |
| **Low Resolution** | 58.3% | 56.7% | 35.7% | 17.3% | 29.7% | **< 64x64 px (Collapse to random chance)** |
| **Gaussian Blur** | 58.3% | 57.7% | 52.0% | 37.3% | 64.0% | **sigma > 3.0** |
| **JPEG Compression** | 58.3% | 58.3% | 55.7% | 33.3% | 57.1% | **q < 10 (Highly resilient down to q=25)** |

#### 2. The Low-Light Fairness Trap
The most hazardous finding of this project: **Poor image quality dynamically exacerbates demographic bias.**
* In dim lighting (gamma = 0.4), accuracy for **Black individuals collapsed from 43.6% down to 20.5%** (hovering just above random chance 16.7%).
* In contrast, East Asian faces retained **46.2%** accuracy under the exact same lighting.
* **Fairness Violation:** The Four-Fifths disparity ratio crashed from **63.0% down to 44.4%**, severely violating non-discrimination standards.
* **Root Cause:** Cameras underexposing darker skin clip shadow pixels to zero (black), obliterating facial landmark contours.

#### 3. Production Pre-Flight Quality Gate
To eliminate this risk, we designed an automated gatekeeper function (`check_image_quality_gate`) that evaluates images before inference:
* **Resolution Gate:** Rejects face crops smaller than **64 x 64 px**.
* **Luminance Gate:** Rejects images with mean grayscale luminance **< 40.0 / 255**.
* **Sharpness Gate:** Rejects images with spatial gradient variance **< 45.0**.
* **Compression Policy:** Permits standard mobile compression (**q >= 25** is fully admitted).

If an image fails any gate, the system refuses to predict and prompts the user with clear instructions (*"Image too dark. Move to a brighter room"* or *"Hold camera steady"*), guaranteeing both high accuracy and algorithmic fairness in deployment.

---

## Repository Structure

```
.
|-- 01_data_ingestion_and_eda.ipynb      # HuggingFace ingestion, 6-class consolidation, stratified split, EDA
|-- 02_model_training.ipynb              # Baseline scratch ConvNet, frozen ResNet50, fine-tuning, augmentation
|-- 03_model_testing.ipynb               # Test evaluation (14,655 faces), confusion matrices, custom inference
|-- 04_demographic_disparities.ipynb     # Fairness audit across gender, 7 races, 14 subgroups, 80% rule
|-- 05_image_quality_robustness.ipynb    # Synthetic corruptions, cliff edge analysis, pre-flight quality gate
|-- .gitignore                           # Excludes large weights, cached metadata, and local predictions
`-- README.md                            # Comprehensive project documentation
```

*Note: Large model weights (`*.keras`), dataset cache files, and generated output files (`test_predictions.csv`) are excluded from git tracking to maintain a lightweight repository. Running `03_model_testing.ipynb` locally reproduces `test_predictions.csv` directly on the 14,655 test split.*

---

## How to Run & Reproduce

### 1. Requirements
* Python 3.10 or 3.11
* TensorFlow >= 2.15
* PyTorch (optional, for Hugging Face streaming backend)
* Hugging Face `datasets`
* Pillow, NumPy, Pandas, Matplotlib, Seaborn, Scikit-Learn

```bash
pip install tensorflow datasets pandas numpy matplotlib seaborn scikit-learn pillow
```

### 2. Execution Order
1. Run `01_data_ingestion_and_eda.ipynb` to download the cached FairFace dataset and verify stratification.
2. Run `02_model_training.ipynb` to train baselines or load the pre-trained `resnet_model.keras`.
3. Run `03_model_testing.ipynb` to regenerate `test_predictions.csv` on the 14,655 test split.
4. Run `04_demographic_disparities.ipynb` to reproduce the fairness audit tables and heatmaps.
5. Run `05_image_quality_robustness.ipynb` to execute the degradation sweeps and pre-flight quality gate.

---

## Author & Acknowledgements
* **Developer:** Sona Maharjan
* **Dataset:** FairFace: Face Attribute Dataset with Balanced Race, Gender, and Age (Kärkkäinen & Joo, 2021)
* **Framework:** TensorFlow / Keras & Hugging Face Datasets
