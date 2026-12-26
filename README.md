# TB Vision: Tuberculosis Classification Using MobileNetV4

## Overview

TB Vision is a deep learning project that applies lightweight MobileNetV4 models to tuberculosis classification using chest X-ray radiographs and CT images.

The project explores two imaging modalities, model evaluation, explainability and the limitations associated with dataset source-domain confounding.

## Key Features

- Tuberculosis classification from chest X-ray images.
- Tuberculosis classification from CT images.
- MobileNetV4-based deep learning models.
- Model evaluation using accuracy, precision, sensitivity, specificity, F1-score and ROC-AUC.
- Explainable AI (XAI) visualisations.
- Streamlit application for interactive model inference.
- Comparison of X-ray and CT experimental results.

## Project Structure

```text
TB-Vision/
│
├── TB_Vision_APP/
│   ├── app.py
│   ├── models/
│   ├── pages/
│   └── src/
│
├── notebooks/
├── Figures/
├── public_results/
│   ├── CT/
│   ├── Xray/
│   └── Comparison/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Final Evaluation Results

### Chest X-ray Classification

| Metric | Result |
|---|---:|
| Test images | 460 |
| Accuracy | 98.70% |
| Sensitivity | 100% |
| Specificity | 98.42% |
| F1-score | 96.39% |
| ROC-AUC | 99.99% |

### CT Classification

| Metric | Result |
|---|---:|
| Test patients | 16 |
| Accuracy | 93.75% |
| Sensitivity | 87.50% |
| Specificity | 100% |
| F1-score | 93.33% |
| ROC-AUC | 100% |

**Important:** X-ray results are evaluated at image level, while CT results are evaluated at patient level. The test sets differ in size and evaluation unit; therefore, these figures should not be interpreted as a direct comparison of modality superiority. External validation is required, and CT source-domain confounding remains a limitation.

## Installation

Clone the repository:

```bash
git clone https://github.com/Jubriltechguy/TB-Vision.git
cd TB-Vision
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
cd TB_Vision_APP
streamlit run app.py
```

## Technologies Used

- Python
- PyTorch
- MobileNetV4
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Grad-CAM

## Research Note

This repository is intended for research and educational purposes. The models are not clinically validated and should not be used as a substitute for professional medical diagnosis.

## Author

**Ayodeji Jubril Alabi**

GitHub: [Jubriltechguy](https://github.com/Jubriltechguy)