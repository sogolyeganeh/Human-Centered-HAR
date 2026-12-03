# Beyond Accuracy: Human Activity Recognition
## Live Interactive Dashboard

Explore the interactive dashboard to investigate
cross-subject generalization, model calibration,
prediction uncertainty, and model reliability.

[Launch Live Dashboard]([YOUR_STREAMLIT_URL](https://human-centered-har-sogol.streamlit.app/)
**Cross-subject generalization, calibration, uncertainty and model reliability**  
Sougol Yeganeh Sarhangi | Independent research project | December 2026

## Overview

This project investigates whether machine-learning models trained to recognize human activities from smartphone sensor signals remain reliable when evaluated on unseen individuals. In addition to classification performance, it examines subject-level variation, confidence calibration, high-confidence errors and selective classification. An interactive Streamlit dashboard supports exploration of these results.

The project was motivated by the GLOBEM research on generalizable human behavior modeling and by an interest in human-centered interactive tools. It is an independent project, not a reproduction of GLOBEM or a collaboration with its authors.

## Research questions

- How do traditional machine-learning and deep-learning baselines compare?
- How consistently do models perform across unseen subjects?
- How well do predicted probabilities reflect empirical accuracy?
- What is the trade-off between prediction coverage and accuracy when low-confidence predictions are deferred?
- How can these results be made accessible through an interactive interface?

## Dataset and methods

The [UCI Human Activity Recognition Using Smartphones dataset](https://doi.org/10.24432/C54S4K) contains 10,299 windows from 30 volunteers performing six activities: walking, walking upstairs, walking downstairs, sitting, standing and laying. Signals were sampled at 50 Hz; each window contains 128 time steps. Random Forest and RBF-SVM use the 561 supplied features; a 1D-CNN uses nine preprocessed inertial-signal channels. The original nine-subject test set is held out; the original 21 training subjects are partitioned into 16 training and five validation subjects (seed 42). Additional scaling is fitted on the training partition only.

## Results

| Model | Validation accuracy | Validation macro F1 | Test accuracy (probability argmax) | Mean subject accuracy | Worst subject accuracy | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 93.45% | 92.64% | 92.47% | 92.40% | 84.62% | 10.65% |
| SVM | 95.00% | 94.53% | 94.74% | 94.81% | 91.24% | 0.64% |
| 1D-CNN | 97.72% | 97.69% | 91.96% | 91.36% | 68.03% | 3.49% |

The CNN had the highest validation accuracy, while SVM had the highest mean and worst-subject test accuracy and the lowest expected calibration error (10 bins). Random Forest had no errors with confidence at or above 90% in this test set, but was generally underconfident. SVM and CNN had 42 and 75 such errors, respectively.

Test accuracy in the table uses probability argmax, consistent with the dashboard. The validation and original subject-level metrics use the classifiers' prediction methods; SVM's `predict()` and probability argmax can differ. These are distinct evaluation conventions, not interchangeable metrics. Mean subject accuracy weights each participant equally, unlike pooled test accuracy.

![Subject-level performance](figures/subject_variability.png)

![Reliability diagram](figures/reliability_diagram.png)

![Accuracy-coverage trade-off](figures/accuracy_coverage.png)

Additional figures: [confidence distributions](figures/confidence_distribution.png), [validation confusion matrices](figures/validation_confusion_matrices.png).

## Interactive dashboard

The research prototype provides five views: model comparison, subject explorer, activity explorer, reliability analysis, and a confidence-based decision system. It visualizes saved test-set predictions and sensor windows rather than performing live inference. Ground-truth labels are available for retrospective exploration, not assumed to be available in deployment.

![Model comparison](screenshots/model_comparison.png)

![Activity explorer](screenshots/activity_explorer.png)

More screenshots: [Subject Explorer](screenshots/subject_explorer.png) · [Reliability Analysis](screenshots/reliability_analysis.png) · [Decision System](screenshots/decision_system.png).

## Research documents

- [Research report (PDF)](docs/HAR_Research_Report.pdf)
- [Dashboard documentation (PDF)](docs/HAR_Dashboard.pdf)

## Run locally

After downloading or cloning the repository, use the project root as your working directory. Python 3.10 or later is recommended; exact original package versions are not recorded here.

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501. The dashboard requires the exported `dashboard/predictions.csv`, `dashboard/signals.npz` and the analysis CSV files in `results/`.

## Reproduce the experiments

Open the original Colab notebooks in order:

1. `notebooks/01_HAR_Data_Exploration.ipynb` — download the dataset, explore the signals and prepare subject-disjoint splits.
2. `notebooks/02_HAR_Model_Training.ipynb` — train the models, evaluate generalization and uncertainty, and export dashboard assets.

The notebooks use Google Drive paths under `MyDrive/HAR_Project`. Adapt these paths if working outside Colab. Training dependencies are listed in `requirements-training.txt`; raw data, processed training arrays and model weights can be regenerated rather than committed.

## Limitations

The study uses a single public dataset with nine held-out test subjects and one development split. Results do not establish cross-dataset generalization or clinical validity. The model comparison also involves differing input representations. The dashboard is a research prototype and has not been evaluated through a formal user study. Confidence is not a guarantee of correctness. Threshold exploration on the test set is descriptive; operating thresholds should be selected using validation data, not test data.

## Data attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K. Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The exported dashboard signals are derived from the UCI preprocessed test windows (loaded, standardized, then returned to the original numerical scale). Predictions and evaluation summaries are generated by this project. The dataset license applies to the source data and its adaptations; it does not by itself set the license for original project code.
