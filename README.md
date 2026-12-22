# Cloud Computing Lab 13: Rice Image Classification

Cloud Computing Lab (CS-454 L), Ziauddin University, Fall 2026.

Classifies rice grain images into five varieties (Arborio, Basmati, Ipsala, Jasmine, Karacadag) with a support vector classifier.

## Files

| File | Purpose |
| --- | --- |
| `Cloud_Computing_Image_Classification.ipynb` | The lab as a notebook |
| `images.py` | The same code as a script |
| `requirements.txt` | Python packages |
| `report-results/` | Figures and output recorded in the lab report |

## Dataset

The images are not in this repository because the archive is about 219 MB. Download the [Rice Image Dataset from Kaggle](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset), rename the file to `rice.zip` and put it in this folder.

## Run it

Locally:

```
python -m pip install -r requirements.txt
python images.py
```

In Google Colab: open the notebook, run all cells and upload `rice.zip` when asked. The last cell saves the outputs to Google Drive.

A run creates `categories.png`, `image-confusion.png`, `rice-model.joblib` and two example predictions.

## Method

1. Sample 1,000 images per variety with a fixed seed.
2. Convert to grayscale, resize to 32 × 32, apply a median filter and scale to 0–1.
3. Split into 3,500 training, 750 validation and 750 test images.
4. Train with C=1 and C=10, and keep the one with the better validation accuracy.

## Results recorded in the lab report

| | Accuracy |
| --- | --- |
| Validation, C=1 | 95.87% |
| Validation, C=10 (selected) | 96.93% |
| Test, C=10 | **96.13%** |

![Confusion matrix](report-results/image-confusion.png)

## Credits

- Data: M. Koklu et al., Rice Image Dataset
- Code: from the Cloud Computing lab report by Ali Haider
