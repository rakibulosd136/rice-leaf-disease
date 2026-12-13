# Git guide (2 people, 1 repo)

## Who owns which file
| Shared (first commit on `main`) | Person A (`feature/baselines`) | Person B (`feature/effnet-app`) |
|---|---|---|
| README.md, requirements.txt, .gitignore | src/cnn_model.py | src/effnet_model.py |
| src/__init__.py, config.py, data.py, evaluate.py | notebooks/01_ann_and_cnn_baselines.ipynb | notebooks/02_efficientnet_gradcam.ipynb |
| models/.gitkeep, docs/.gitkeep, docs/GIT_GUIDE.md | notebooks/03_compare_results.ipynb | src/gradcam.py, src/predict.py |
| | app/disease_info.py | app/app.py |

Dujon alada file e kaj kore, tai merge conflict hoy na. Shared file bodlate hole age onno jon ke bolo.

## Step 1: Person A (repo owner) shared files push kore main banay
```bash
# GitHub e empty repo toiri koro (README/gitignore add korba na), tarpor:
cd rice-leaf-disease
git init
git branch -M main
git add README.md requirements.txt .gitignore src/__init__.py src/config.py src/data.py src/evaluate.py models/.gitkeep docs/.gitkeep docs/GIT_GUIDE.md
git commit -m "Add shared project setup"
git remote add origin https://github.com/<username>/<repo>.git
git push -u origin main
```
GitHub repo > Settings > Collaborators e friend ke add koro.

## Step 2: Person A nijer branch e push kore
```bash
git checkout -b feature/baselines
git add src/cnn_model.py app/disease_info.py notebooks/01_ann_and_cnn_baselines.ipynb notebooks/03_compare_results.ipynb
git commit -m "Add ANN/CNN baselines, comparison notebook, disease info"
git push -u origin feature/baselines
```

## Step 3: Person B (friend) clone kore nijer branch e push kore
```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
git checkout -b feature/effnet-app
# nijer file gulo ei folder e copy koro, tarpor:
git add src/effnet_model.py src/gradcam.py src/predict.py app/app.py notebooks/02_efficientnet_gradcam.ipynb
git commit -m "Add EfficientNet training, Grad-CAM and Streamlit app"
git push -u origin feature/effnet-app
```

## Step 4: Pull Request
GitHub e duita branch er jonno alada Pull Request kholo → onno jon review kore → **Merge** into `main`.
Merge er por duijon `git checkout main && git pull`.

## Rules
- Dataset (`.jpg`) ar model (`.keras`) kokhono push korba na (.gitignore e ache). Drive e rakho.
- Notebook push korar age Colab er output clear korle file chhoto thake (Edit → Clear all outputs).
- Direct `main` e push na, branch → Pull Request.
