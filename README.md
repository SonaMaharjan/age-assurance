# Facial Age Estimation for Age Assurance
### *Error Analysis, Algorithmic Fairness, and Image-Quality Robustness*

---

## Motivation: Child Online Safety, CSAM Prevention, and the Privacy Dilemma

The origin of this project came from a direct discussion with a **Child Sexual Abuse Material (CSAM) prevention specialist at a major Big Tech company**. 

While discussing operational prevention methods implemented across major social and content platforms (such as TikTok, Instagram, and YouTube) to protect minors and detect grooming behaviors, one critical vulnerability repeatedly emerged:
> **How can a platform verify that a user is not simply lying about their date of birth during registration?**

### The Scale of the Real-World Problem:
Self-declared age on the internet has completely broken down. According to research by the UK communications regulator **Ofcom (Children and Parents: Media Use and Attitudes Report, 2022)**, approximately **32% of children aged 8 to 11, and over 60% of children aged 12 to 15**, maintain social media accounts with adult age profiles simply by selecting an older birth year on signup forms. This unverified access exposes children to age-inappropriate content, direct messaging from adults, and commercial profiling.

### The Problem with Document and ID Uploads:
The default corporate reaction to tightening laws (such as the **UK Online Safety Act 2023**, the **EU Digital Services Act Art. 28**, and the **Irish Online Safety Code**) has been document verification - requiring users to upload government identity documents (passports, national ID cards, driver's licenses). However, this creates severe real-world problems:
1. **Severe Digital Privacy Risks:** Requiring millions of regular users to upload government IDs to private tech companies creates centralized honey pots for identity theft, surveillance, and catastrophic database breaches.
2. **User Reluctance and Abandonment:** Industry conversion audits show that asking for a government ID causes up to **40% to 50% user drop-off** during onboarding. Many digital citizens, including myself, are fundamentally uncomfortable handing over physical passports to social media companies.
3. **Exclusion of Youth:** Millions of legitimate teenagers and young adults do not possess driver's licenses or active passports, locking them out of age-appropriate digital participation.

### The Computer Vision Alternative:
This prompted an applied engineering investigation: **Can privacy-preserving computer vision offer a safer alternative?** 

Commercial age assurance providers (such as **Yoti**, audited under the UK Age Verification Certificate Scheme and deployed by Meta on Instagram) estimate age from an ephemeral selfie. The facial image is analyzed locally or transiently in memory to estimate age brackets, and then immediately deleted without extracting identity, indexing facial geometry, or building biometric databases.

### What This Project Tests:
Substituting physical ID cards with computer vision introduces four critical questions that must be audited before such systems can be trusted in production:
* **How accurate are these models in reality?** Can a convolutional network reliably separate minors from adults?
* **Is performance equitable across demographic groups?** Does the model exhibit algorithmic bias across gender, racial, and intersectional cohorts under the **EU AI Act (Art. 10)** and the **Four-Fifths Rule**?
* **How brittle is the model under real-world camera conditions?** When users submit photos taken in dim bedrooms, with motion blur, or with aggressive mobile compression, does accuracy gracefully degrade or hit a catastrophic cliff edge?
* **How should commercial policies (Challenge 18, Challenge 21, Challenge 25) be tuned?** What is the exact mathematical trade-off between stopping minors (**Safety Risk**) and inconveniencing legitimate adults (**Friction Rate**)?

This repository provides an empirical, end-to-end evaluation addressing these questions.

---

## Executive Summary

Using **97,698 facial images** from the benchmark FairFace dataset across 7 racial categories and 14 intersectional subgroups, we train, test, fairness-audit, and stress-test deep convolutional architectures to evaluate production age assurance feasibility.

---

## Performance Benchmark At-A-Glance

All models were evaluated on an independent, held-out test split of **14,655 faces** never seen during training or validation:

| Model Architecture | Input Resolution | Test Accuracy (Exact) | Macro-F1 Score | Off-By-One Accuracy (+/- 1 Bracket) | Cross-Entropy Loss |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Statistical Majority Baseline** | N/A | 29.57% | 0.076 | 62.18% | 1.558 |
| **3-Block ConvNet (Scratch)** | 224 x 224 | 35.07% | 0.354 | 75.54% | 1.440 |
| **ResNet50 (Frozen Backbone)** | 224 x 224 | 48.95% | 0.491 | 89.21% | 1.152 |
| **ResNet50 (Fine-Tuned + Aug)** | **224 x 224** | **55.78%** | **0.568** | **94.12%** | **1.013** |

### Evidence-Based Benchmark Context:
* **Why 55.78% exact accuracy is high in facial age estimation:** Unlike object recognition where an object is deterministically a cat or a dog, human apparent age is noisy and subjective. Published academic literature (**Han et al., 2015, IEEE T-PAMI**) demonstrates that human inter-annotator agreement on facial age estimation achieves only **~50% to 60% exact agreement** within decade brackets, with a Mean Absolute Error (MAE) of 5 to 7 years. Published benchmark models trained on FairFace (**Kärkkäinen & Joo, 2021, IEEE/CVF WACV**) achieved **~59.7%** exact accuracy.
* **The Off-By-One Safety Foundation:** **94.12% of our fine-tuned ResNet50 predictions are within +/- 1 adjacent age bracket**, providing a reliable basis for safety-buffered age gating.

---

## Project Roadmap

```
Phase 1: Data Ingestion & Stratified Splitting  --> 01_data_ingestion_and_eda.ipynb
Phase 2: Architecture Design & Fine-Tuning       --> 02_model_training.ipynb
Phase 3: Model Evaluation & Metric Baselines    --> 03_model_testing.ipynb
Phase 4: Demographic Disparities Audit          --> 04_demographic_disparities.ipynb
Phase 5: Image-Quality Robustness Stress-Test   --> 05_image_quality_robustness.ipynb
Phase 6: Operational Policy Simulation          --> 06_policy_simulation.ipynb
```

---

## Detailed Project Walkthrough

### Phase 1: Data Ingestion, Consolidation & EDA (`01_data_ingestion_and_eda.ipynb`)
* **Dataset Selection:** Hugging Face FairFace (`0.25` margin padding). The 0.25 margin provides a tight crop that preserves critical age markers (forehead lines, jawline, neck, and hairline) while eliminating background distractions.
* **Consolidation into 6 Ordinal Brackets:** FairFace original 9 age bins were merged into 6 operationally grounded categories to eliminate sample starvation at the extreme tails and match statutory policy boundaries:
  * `0-9` (Children)
  * `10-19` (Teens / Statutory Minor boundary)
  * `20-29` (Young adults / Dominant demographic cohort)
  * `30-39` (Working adults)
  * `40-59` (Middle-aged adults)
  * `60+` (Seniors)
* **Stratified 70 / 15 / 15 Split:** A total of 97,698 faces were partitioned into:
  * **Train (68,388 faces):** Used strictly for backpropagation weight updates.
  * **Validation (14,655 faces):** Used for checkpoint selection and early stopping.
  * **Test (14,655 faces):** Locked away and evaluated strictly once to prevent data snooping.
  * **Stratification Matrix:** Stratified across 84 demographic strata (`6 age classes x 2 genders x 7 races`), ensuring every demographic intersection is proportionally represented in all splits.

---

### Phase 2: Architecture Design & Training Strategy (`02_model_training.ipynb`)

We evaluated two distinct modeling paradigms:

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

### Phase 3: Demographic Disparities Audit (`04_demographic_disparities.ipynb`)

Using the 14,655 held-out test predictions, we audited algorithmic fairness across **Gender**, **7 Racial Categories**, and **14 Intersectional Subgroups** (Race x Gender) under the framework of the **EU AI Act (Article 10)**, **GDPR Recital 71**, and the **Four-Fifths (80%) Rule (US EEOC 29 C.F.R. § 1607.4(D))**:

#### 1. Gender Disparity & Directional Error Asymmetry
* **Exact Accuracy:** Male accuracy was **57.31%**; Female accuracy was **54.05%** (a 3.26 percentage point gap).
* **Systematic Directional Bias:**
  * Women are systematically predicted **younger** than their true age (mean directional error: **-0.096 brackets**).
  * Men are systematically predicted **older** than their true age (mean directional error: **+0.067 brackets**).
  * **Empirical Driver:** Societal cosmetics, hair styling, skincare regimens, and photographic filtering smooth high-frequency facial gradients, biasing computer vision models toward younger predictions for adult women.

#### 2. Racial Disparities
* Accuracy spread ranged from **53.46% (Black)** to **58.02% (Middle Eastern)**, a maximum gap of 4.56 percentage points.
* Middle Eastern, Latino, White, and East Asian groups all achieved 55% to 58% accuracy, while Black and Indian groups experienced lower exact bracket precision.

#### 3. Intersectional Compounding (14 Subgroups)
* Aggregate racial statistics obscure severe gender-race interactions:
  * **Middle Eastern Males** achieved the highest accuracy: **58.9%**.
  * **Black Females** achieved the lowest accuracy: **49.5%**.
  * **The Intersectional Gap:** While Black males scored 57.4%, Black females dropped to 49.5% (an ~8-point intersectional penalty).
* **Regulatory Four-Fifths (80%) Compliance:**
  Disparity Ratio = (Lowest Subgroup Accuracy) / (Highest Subgroup Accuracy) = 49.5% / 58.9% = **84.0%**.
  Because 84.0% exceeds the 80.0% statutory threshold, the model satisfies standard non-discrimination benchmarks under clean imaging conditions.

---

### Phase 4: Image-Quality Robustness Stress-Testing (`05_image_quality_robustness.ipynb`)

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
The most hazardous empirical finding of this project: **Poor image quality dynamically exacerbates demographic bias.**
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

### Phase 5: Operational Policy Simulation & Dual-Tier Architecture (`06_policy_simulation.ipynb`)

In real-world deployment, platforms do not use raw neural network predictions as unassisted binary gatekeepers. They enforce safety-buffered operational policies modeled after retail verification standards (**British Standards Institution PAS 1296:2018** and **ISO/IEC 27566**).

#### 1. Benchmark Policy Simulation (14,655 Test Faces)

| Operational Policy | Rule Definition | Safety Risk (Minors Passed) | Friction Rate (Adults Challenged) | Total Population Challenged |
| :--- | :--- | :--- | :--- | :--- |
| **Challenge 18 (Zero Buffer)** | Pass if predicted bracket >= 20+ | **15.25% (550 / 3,606)** | **9.77% (1,079 / 11,049)** | 28.22% (4,135 / 14,655) |
| **Challenge 21 (Moderate Buffer)** | Pass if predicted 20+ AND P(Adult) >= 0.85 | **4.66% (168 / 3,606)** | **30.28% (3,346 / 11,049)** | 46.29% (6,784 / 14,655) |
| **Challenge 25 (High Safety Buffer)** | Pass if predicted 30+ OR (20-29 with P(Adult) >= 0.95) | **3.63% (131 / 3,606)** | **38.84% (4,291 / 11,049)** | 52.99% (7,766 / 14,655) |

#### 2. The Pareto Frontier & Executive Decision Matrix
By sweeping the adult confidence threshold $\theta \in [0.0, 1.0]$ across 101 steps, we map the continuous operational Pareto frontier between child safety risk and adult friction:
* **The Regulatory Target Zone ($\le 5.0\%$ Risk):** Achieved at $\theta = 0.85$ (Challenge 21), where minor leakage is pushed down to 4.66%.
* **Diminishing Returns:** To push child leakage below 1.5% ($\theta = 0.94$), adult friction surges to **46.12%**, meaning nearly half of all adult users must be manually challenged to capture the final 3% of underage users.

#### 3. Demographic Disparities in Verification Friction
While Challenge 21 delivers regulatory child safety, the resulting 30.28% adult verification burden is demographically asymmetric:
* **Gender Friction Disparity:** Adult women face **41.70% friction** compared to **20.36% for adult men** (a 2.05x disparity). This is the direct real-world consequence of the female directional bias (-0.096 brackets younger) discovered in Phase 3.
* **Racial Disparity & Four-Fifths Violation:** East Asian adults face **48.91% friction** and Southeast Asian adults face **42.14% friction**, compared to **19.71% for Middle Eastern adults** and **24.46% for White adults**. Under the EEOC Four-Fifths rule, this represents an adverse impact ratio of 0.403 (well below the 0.80 compliance standard).
* **Age Cohort Concentration:** Friction is heavily concentrated in young adults: **55.10% of adults aged 20-29** are challenged, while mature adults (30+) experience less than 15% friction.

#### 4. Dual-Tier Production Routing Architecture
To resolve the binary gatekeeper failure, we implement a 3-tier triage architecture:
1. **Tier 1 (Instant Auto-Pass, P(Adult) >= 0.85):** **53.7% of all users** pass immediately with zero document upload and **97.87% adult purity** (only 2.13% minor contamination).
2. **Tier 2 (Step-Up ID Verification, Ambiguous Zone):** Only **29.0% of users** are routed to manual document upload (passport / driving licence), safely intercepting 1,056 real minors who attempt to pass.
3. **Tier 3 (Child-Safe Mode / Minor Quarantine, P(Minor) >= 0.85):** **17.3% of users** are placed directly into restricted child-safe mode with **93.96% minor precision**.
* **Financial Impact:** At industry-standard vendor rates ($1.50 per ID check), this architecture cuts document verification expenses from **$21,982.50 down to $6,373.50**, achieving a direct **71.0% cost reduction ($15,609 saved per 14.6k users)**.

---

## Repository Structure

```
.
|-- 01_data_ingestion_and_eda.ipynb      # HuggingFace ingestion, 6-class consolidation, stratified split, EDA
|-- 02_model_training.ipynb              # Baseline scratch ConvNet, frozen ResNet50, fine-tuning, augmentation
|-- 03_model_testing.ipynb               # Test evaluation (14,655 faces), confusion matrices, custom inference
|-- 04_demographic_disparities.ipynb     # Fairness audit across gender, 7 races, 14 subgroups, 80% rule
|-- 05_image_quality_robustness.ipynb    # Synthetic corruptions, cliff edge analysis, pre-flight quality gate
|-- 06_policy_simulation.ipynb           # Commercial policy simulation (Challenge 18/21/25), safety vs friction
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
6. Run `06_policy_simulation.ipynb` to execute the operational policy threshold simulations.

---

## References & Legal Frameworks
* **FairFace Dataset:** Kärkkäinen, K., & Joo, J. (2021). FairFace: Face Attribute Dataset with Balanced Race, Gender, and Age for Bias Measurement and Mitigation. *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*.
* **Human Age Estimation Baselines:** Han, H., Otto, C., Liu, X., & Jain, A. K. (2015). Demographic Estimation from Face Images: Human vs. Machine Performance. *IEEE Transactions on Pattern Analysis and Machine Intelligence (T-PAMI)*, 37(6), 1148-1161.
* **Demographic Bias in Vision:** Buolamwini, J., & Gebru, T. (2018). Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification. *Proceedings of Machine Learning Research (PMLR)*, 81, 1-15.
* **Statutory Frameworks:**
  * UK Online Safety Act 2023 (Part 3, Section 12: Duty to protect children from harmful content).
  * UK Ofcom (2022). Children and Parents: Media Use and Attitudes Report.
  * EU Digital Services Act (Regulation (EU) 2022/2065, Article 28: Protection of minors).
  * EU Artificial Intelligence Act (Regulation (EU) 2024/1689, Article 10: Data governance and bias mitigation in high-risk AI).
  * US Equal Employment Opportunity Commission (EEOC) Uniform Guidelines on Employee Selection Procedures, 29 C.F.R. § 1607.4(D) (The Four-Fifths / 80% Rule).
  * British Standards Institution (BSI) PAS 1296:2018 & ISO/IEC 27566 (Age Assurance Systems).

---

## Author
* **Developer:** Sona Maharjan
