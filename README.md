# PULMO-VISION AI — working educational prototype

This is a Streamlit application and TensorFlow/Keras CNN training pipeline aligned with the supplied project report.

## Demo mode and model/data status

The report explicitly describes its 1,000-image dataset, Category A/B labels, and example evaluation scores as hypothetical placeholders. It does not identify an actual dataset or supply CT images or trained weights. To let you demonstrate the interface without a trained model, this version includes a **SIMULATED DEMO RESULT** mode. When no trained model is installed, the app generates illustrative Category A/Category B scores from the uploaded file hash. These scores are not produced by AI, do not analyze the image, and have no medical meaning.

The evaluation panel also displays the report's illustrative values (accuracy 91.3%, precision 90.1%, recall 89.0%, F1-score 89.5%) with a clear hypothetical-results warning. Do not describe these as actual experimental findings. Add a permitted, de-identified labelled dataset and run training to replace the demo mode with real CNN inference and measured evaluation results.

## 1. Install

Use Python 3.10 or 3.11 in a virtual environment:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Add the real dataset

Place images into one folder per exact dataset label. Keep the label names exactly as supplied by the dataset documentation:

```text
dataset/
  Category_A/
    sample001.png
    sample002.jpg
  Category_B/
    sample101.png
    sample102.jpg
```

`Category_A` and `Category_B` are only illustrative folder names. Replace them with the actual approved dataset class names. Use only data whose licence permits your use. Do not include names, identifiers, or identifiable patient scans. If the dataset has patient IDs, use patient-level train/validation/test splitting; the included script's default is stratified image-level splitting and may leak information when multiple slices from one patient are present.

## 3. Train and evaluate

From this folder run:

```bash
python train.py
```

The script validates image files, removes exact duplicate files by SHA-256, reports unreadable/duplicate counts, resizes to 224×224, converts to RGB, normalizes pixels to 0–1, creates a stratified 70%/15%/15% train/validation/test split, trains a CNN, and evaluates only on the held-out test split.

Outputs are saved under `artifacts/`:

- `pulmo_cnn.keras` — trained model used for inference
- `class_names.json` — exact class order
- `evaluation_metrics.json` — measured accuracy, macro precision, macro recall and macro F1
- `confusion_matrix.png` and `.csv`
- `classification_report.txt`
- `training_history.png`

Without a trained model, the app shows only the clearly labelled simulated demo output and hypothetical report metrics. After training, actual measured results replace the illustrative metrics.

## 4. Run the application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal. Upload a JPG, JPEG, PNG or WEBP sample. The app validates and previews it, resizes it to 224×224, normalizes it, and passes it to the saved CNN. It displays the predicted dataset category and each class score. If no trained model exists, it will show a clearly labelled simulated demonstration output instead of a real prediction. With model files installed, it runs genuine CNN inference.

## Project report alignment

- CNN-based image classification (report section 5)
- Image input, validation, resizing and normalization (sections 3 and 4)
- 70/15/15 train/validation/test plan (section 4)
- Accuracy, precision, recall, F1-score and confusion matrix (section 6)
- Educational-only safety notice and no identifiable patient data (sections 2, 3 and 7)

## Medical and scientific limitations

This is a student educational demonstration, not a medical device, screening tool, or diagnostic system. Dataset labels are not clinical diagnoses. Output scores are model scores, not the probability that a person has a disease. Results depend on dataset quality, label definitions, split design and training. Do not use this software for patient care or healthcare decisions. Clinical use would require independent external validation, expert oversight, privacy/security controls and all applicable approvals.
