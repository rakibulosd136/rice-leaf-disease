# 🌾 Rice Leaf Disease Detection

DS424 Deep Learning semester project (group of 2). A rice leaf photo goes in, the disease name comes out.
A web app lets a farmer upload a photo from a phone and see the result with a Grad-CAM heatmap.

**Models compared:** ANN baseline → Custom CNN → EfficientNetV2B0 (transfer learning)

## Dataset
Hasan, Mehedi; Khatun, Sonia; Raihan, Md. Abu; Uddin, Abdul Hasib (2023), "Rice Leaf Bacterial and Fungal Disease Dataset", Mendeley Data, V2, doi: 10.17632/hx6f852hw4.2

We use only the **Original** images (1,701, 8 classes). The Augmented folder is **not** used: augmented copies of the same photo in train and test would cause data leakage.
Dataset and trained models are **not** in this repo (too big). Keep them on Google Drive.

## Project structure
```
├── src/
│   ├── config.py, data.py, evaluate.py   shared
│   ├── cnn_model.py                      Person A (ANN + Custom CNN)
│   ├── effnet_model.py, gradcam.py, predict.py   Person B
├── notebooks/
│   ├── 01_ann_and_cnn_baselines.ipynb    Person A (Colab)
│   ├── 02_efficientnet_gradcam.ipynb     Person B (Colab)
│   └── 03_compare_results.ipynb          Person A
├── app/
│   ├── app.py                            Person B (Streamlit)
│   └── disease_info.py                   Person A
├── models/   trained models (not in git)
└── docs/     confusion matrices, curves, results (generated)
```

## Training (Google Colab)
1. Put this folder on Google Drive (e.g. `MyDrive/rice-leaf-disease`) and the extracted dataset folder (e.g. `MyDrive/Original Images`).
2. Open a notebook in Colab, set **Runtime → T4 GPU**, fix the two paths in the first cell.
3. Run notebook 01 and 02 (set `QUICK_TEST = True` first to check that the code runs). Both use the same `SEED`, so both models are tested on the **same test set**.
4. Run notebook 03 to get the comparison table.

Trained models are saved in `models/`: `ann_baseline.keras`, `custom_cnn.keras`, `efficientnetv2b0.keras`, and `class_names.json`.

## Run the app locally
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/app.py --server.address 0.0.0.0
```
Copy `efficientnetv2b0.keras` and `class_names.json` from Drive into `models/` first.
- On the PC: open http://localhost:8501
- On a phone: connect the phone and PC to the **same WiFi**, find the PC IP (`ipconfig`), open `http://<PC-IP>:8501` (allow Python/Streamlit through Windows Firewall if asked).

**Important:** the Keras/TensorFlow version used for training in Colab must match the one used locally, otherwise loading the model can fail. Copy the exact versions into `requirements.txt` (`pip freeze | grep -i -E "tensorflow|keras"` in Colab).

## Results
| Model | Test Accuracy | Macro F1 |
|---|---|---|
| ANN baseline | TODO | TODO |
| Custom CNN | TODO | TODO |
| EfficientNetV2B0 | TODO | TODO |

Add the confusion matrices, curves and Grad-CAM samples from `docs/` here.

## Limitations
- Small dataset (about 1.7k images), collected in two districts; accuracy may drop on photos taken in different conditions.
- The model only knows these 8 classes. A photo of anything else still gets one of them, so the app shows a warning when confidence is low.
- This is a student project. The result is a guide, not a final diagnosis.

## Team
- Person A: data pipeline, ANN/CNN, evaluation, disease info, README/report
- Person B: EfficientNet, Grad-CAM, prediction code, Streamlit app

See `docs/GIT_GUIDE.md` for the branch workflow.
