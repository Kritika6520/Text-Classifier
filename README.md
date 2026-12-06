# Multilingual and Romanized Language Identification

A small, explainable NLP project that classifies short text as **English, Hindi, Gujarati, Marathi, or Telugu**. Indian languages may be entered in native scripts or typed with Latin letters. The model uses character n-gram TF-IDF features and a calibrated Linear SVM.

## Features

- Native-script and Romanized input, with script reported separately.
- Ranked language predictions with calibrated model scores.
- Command-line demo, reusable Python functions, and a Colab notebook.
- Reproducible training script that saves the model and evaluation artifacts.

## Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux
- Git (only needed to clone or publish the repository)

## Setup and run

Create an isolated environment and install dependencies.

```powershell
# Windows PowerShell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For macOS or Linux, use these environment commands instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Make a one-time prediction:

```bash
python app.py "Aap kaise ho?"
```

Start interactive mode:

```bash
python app.py
```

To retrain from the included CSV and regenerate the model, evaluation report, and confusion matrix:

```bash
python train.py
```

Conda is also supported:

```bash
conda env create -f environment.yml
conda activate romanized-language-id
```

## Python API

```python
from language_id import predict

print(predict("તમે કેમ છો?"))
```

## Notebook

Open `Multilingual_Romanized_Language_Identification.ipynb` in Google Colab and run all cells. It includes exploratory analysis, evaluation, error examples, model saving/loading, and an optional Gradio demo.

## Project structure

```text
├── app.py                         # Interactive and one-shot CLI
├── language_id.py                 # Shared preprocessing and inference
├── train.py                       # Training and holdout evaluation
├── requirements.txt
├── environment.yml                # Optional Conda environment
├── data/
│   ├── dataset.csv                # Starter examples
│   └── README.md                  # Dataset provenance and limitations
├── models/                        # Serialized classifier and vectorizer
├── outputs/                       # Evaluation report and confusion matrix
└── Multilingual_Romanized_Language_Identification.ipynb
```

## Evaluation and limitations

The bundled CSV contains 486 examples assembled as a starter dataset. It is useful for demonstrating the pipeline, but it is not a representative, independently collected benchmark. A stratified random holdout from this small dataset can overstate performance on new speakers, spellings, topics, or code-mixed text. Treat confidence values as model scores, not guaranteed probabilities of correctness. The saved evaluation report states this caveat.

For a credible internship or research portfolio, replace or supplement the starter rows with documented, licensed, diverse data; keep a separate test set that is not used for model choices; report per-language and per-script results; inspect errors; and compare against a simple baseline. Do not present the current holdout score as production accuracy.

The model supports four Indian languages plus English. It does not reliably identify arbitrary languages, code-mixed sentences, transliterate, or translate. English and Indian Romanized input share the Latin script, so script detection alone cannot identify the language.

## Method

1. Unicode normalization preserves native letters and combining marks.
2. Unicode ranges report script separately from the language prediction.
3. Character n-grams (2–5 characters) feed a Linear SVM.
4. Calibrated scores provide ranked alternatives for the demo.
5. `train.py` writes the fitted artifacts, holdout report, and confusion matrix.

## Dataset format

To replace `data/dataset.csv`, provide UTF-8 CSV columns `text`, `language`, and `script_type`. Use consistent labels (`English`, `Hindi`, `Gujarati`, `Marathi`, `Telugu`) and script types such as `Latin`, `Romanized`, and `Native`. Document data sources and licenses, and keep examples independent across training and final test sets.

## Publish to GitHub

Create an **empty** GitHub repository (do not initialize it with a README, license, or `.gitignore`), then run these commands from this project folder. Replace the URL with your repository URL.

```bash
git add .
git commit -m "Prepare language identification project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

The model and dataset files are small enough to commit directly. `.gitignore` excludes virtual environments, Python cache files, and secrets. The project does not require API keys or a `.env` file.
