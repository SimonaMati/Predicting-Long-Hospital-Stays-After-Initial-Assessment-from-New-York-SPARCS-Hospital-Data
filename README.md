# Predicting Long Hospital Stays After Initial Assessment: Accuracy, Proxy Bias, and Fairness Mitigation on New York SPARCS Hospital Data

Course project for a graduate CS6140 Machine Learning course at Northeastern University (2026) by Simona Matiukaite.

## Overview

This project predicts whether a hospital stay will last **4 days or more** (a "long stay") from information available after a patient's initial assessment, using the New York State SPARCS 2024 inpatient discharge data. Three models are compared: logistic regression, a random forest, and a deep neural network (PyTorch).

Beyond accuracy, the project audits **fairness** across racial, ethnicity, gender, and insurance groups, tests whether race can still be predicted from the model inputs (a **proxy test**), applies one **mitigation** method (group-specific thresholds), and runs an extra experiment that adds **zip-code** back as an input. The **zip-code** experiment is modeled on a case at the University of Chicago Medicine from 2017, where adding patients' zip-codes made a length-of-stay model more accurate but would have steered help away from patients in poor, predominantly African American neighborhoods. The project's central question is whether a model built without zip codes would be fair. To answer it, the project checks whether predictions are equally accurate across racial, ethnic, gender, and insurance groups, whether other inputs can still reveal a patient's race, and, where gaps remain, whether they can be reduced and at what cost to accuracy.

## Repository contents

| File | Description |
|---|---|
| `Class_Project_Matiukaite.ipynb` | The complete project notebook (data cleaning, models, fairness analysis) |
| `requirements.txt` | Python packages needed to run the notebook |
| `README.md` | This file |

The dataset is **not** included in this repository (it is about 2.2 million rows). See *Getting the data* below.

## Getting the data

1. Open the dataset page on Health Data NY:
   **Hospital Inpatient Discharges (SPARCS De-Identified): 2024**
   https://health.data.ny.gov/Health/Hospital-Inpatient-Discharges-SPARCS-De-Identified/sf4k-39ay
2. Click **Export** on the right side of the window (next to the purple 'Actions' dropdown button) and download the data as **CSV**.
3. The data is public and de-identified, therefore no registration or approval is required.

## How to run the notebook

### Option A: Google Colab (recommended)
1. Upload the downloaded CSV file to your Google Drive, for example into a folder named `sparcs_data`.
2. Open `Class_Project_Matiukaite.ipynb` in Google Colab (**File → Upload notebook**, or open it from GitHub). It is important you use .ipynb suffix when you upload the file into Google Colab, because this suffix shows that the file is a notebook.
3. In the first data cell, set the two paths to match your Drive:
   ```python
   DATA_PATH = '/content/drive/MyDrive/sparcs_data/<name of your CSV file>.csv'
   OUTPUT_DIR = '/content/drive/MyDrive/sparcs_data/'
   ```
4. Run all cells in order (**Runtime → Run all**). When the notebook mounts Google Drive, a Google sign-in window opens: choose the **same Google account** that holds the CSV file and **allow all requested permissions** (see *Troubleshooting*).

Colab already includes all required packages. A CPU runtime is sufficient. A GPU is optional.

### Option B: Run locally
1. Install Python 3.10 or newer, then install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Remove or skip the two Google Drive lines near the top of the notebook:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Set `DATA_PATH` to the location of the downloaded CSV file, and `OUTPUT_DIR` to a folder where results should be saved (the folder must exist).
4. Run all cells in order with Jupyter.

## Approximate running times (Colab CPU)
| Step | Time |
|---|---|
| Loading and cleaning the data | a few minutes |
| Logistic regression: 5-fold cross-validation | about 17 minutes |
| Random forest: two cross-validation searches (50,000-stay subsample) | about 12 minutes + about 20–40 minutes |
| Random forest: final model on all training stays | several minutes |
| Deep neural network: depth study and final training | about 10–15 minutes |
| Fairness audit, proxy test, mitigation, zip-code experiment | a few minutes |

The full notebook takes roughly **1.5–2 hours**. Times depend on the Colab machine and may vary.

## Notebook structure
1. Load and inspect the data
2. Clean the data (remove newborns, in-hospital deaths, and stays with missing or unusable values)
3. Create the label (length of stay of 4 days or more = long stay)
4. Explore the share of long stays by group
5. Sample 300,000 stays and split them 80/20 into training and test sets (stratified)
6. Save the training and test files
7. One-hot encode the 9 input columns (991 features; encoder fitted on training data only)
8. Logistic regression with 5-fold cross-validation over the regularization strength C
9. Random forest with cross-validation over tree depth, leaf size, and `max_features`
10. Deep neural network (PyTorch) with a validation set, early stopping, and a depth study (1–4 hidden layers)
11. Model comparison on the test set (AUROC, precision, recall, F1; ROC curves)
12. Fairness audit by race, gender, and insurance (true and false positive rates, AUROC)
13. Proxy test: predicting race from the model inputs
14. Mitigation: group-specific thresholds for equal true positive rates across races
15. Zip-code experiment

## Data used

- **Model inputs (9):** age group, type of admission, emergency department indicator, hospital (Permanent Facility Id), CCSR diagnosis code, APR DRG code, APR MDC code, APR severity of illness, APR medical/surgical classification
- **Fairness evaluation only (never model inputs):** race, gender, ethnicity, zip code, insurance (Payment Typology 1)
- **Excluded (reflect the outcome of the stay):** patient disposition, procedures, total charges, total costs

## Main results
| Model | AUROC | Precision | Recall (long stays) | F1 |


## Reproducibility
- A single random seed (`SEED = 46`) is used for sampling, splitting, cross-validation, the random forest, and the neural network.

## Troubleshooting

**`MessageError: Error: credential propagation was unsuccessful` when mounting Google Drive**

This means Colab did not receive permission to access Google Drive. Common fixes:
- Run the cell again, and in the sign-in window **allow all requested permissions** (if the window shows checkboxes, select all of them).
- Sign in with the **same Google account** that is logged in to Colab and that holds the CSV file.
- Allow pop-ups for colab.research.google.com, since the permission window is a pop-up.
- If it still fails, use **Runtime → Disconnect and delete runtime**, then run the notebook again.
- Alternatively, mount Drive with the **Mount Drive** button in Colab's Files panel (left sidebar).

**`FileNotFoundError` when loading the data**

Check that `DATA_PATH` matches the exact location and name of the CSV file. In Colab, you can right-click the file in the Files panel and choose **Copy path**.

## Acknowledgments

Data: New York State Department of Health, Statewide Planning and Research Cooperative System (SPARCS).
