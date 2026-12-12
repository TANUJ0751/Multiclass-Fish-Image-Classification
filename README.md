![Multiclass Fish Image Classification — 11 labels and five selectable models in Streamlit](docs/assets/readme/hero.svg)

# Multiclass Fish Image Classification

Upload a photo, choose a classifier, and see how it ranks **11 dataset labels**. The [Streamlit app](app.py) shows the top prediction alongside the full score table. The [training notebook](Main.ipynb) compares a small convolutional network with four pretrained TensorFlow/Keras models.

[Run locally](#run-locally) · [Dataset](#dataset) · [Results](#results) · [Training](#training) · [Limitations](#limitations)

![Streamlit displaying a trout photograph and the Custom CNN prediction of fish sea_food trout with a score of 92.92%](docs/assets/readme/screenshots/app.webp)

*Local run with the [trout test image](data/test/fish%20sea_food%20trout/0502DLCAPJ0S.jpg). The 92.92% score describes one prediction. See [results](#results) for accuracy across the full test set.*

## Run locally

Use Python 3.11, Git and Git LFS. The Custom CNN example above ran with TensorFlow 2.22.0 and Streamlit 1.68.0. Run the app from the repository root so it can find both the model weights and the label folders.

```bash
git lfs install
git clone https://github.com/TANUJ0751/Multiclass-Fish-Image-Classification.git
cd Multiclass-Fish-Image-Classification
git lfs pull
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt streamlit
python -m streamlit run app.py
```

Streamlit is imported by the app but missing from [requirements.txt](requirements.txt), so the command installs it explicitly. On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

1. Choose **Custom CNN** for a first run.
2. Upload a JPG, JPEG or PNG. Try the [trout sample](data/test/fish%20sea_food%20trout/0502DLCAPJ0S.jpg).
3. Compare the top label with the runners-up. The percentages are model scores for that image, not measured accuracy.

## Dataset

![10,504 JPEGs split into 6,225 training, 1,092 validation and 3,187 test images](docs/assets/readme/dataset.svg)

| Trout | Shrimp | Red sea bream |
|:---:|:---:|:---:|
| ![Test image from the trout folder](data/test/fish%20sea_food%20trout/0502DLCAPJ0S.jpg) | ![Test image from the shrimp folder](data/test/fish%20sea_food%20shrimp/00N6DBDOZ8R3.jpg) | ![Test image from the red sea bream folder](data/test/fish%20sea_food%20red_sea_bream/01TPLXVC2TKZ.jpg) |

These are folder labels from the [test split](data/test), not predictions. The categories mix broad groups such as `animal fish` with narrower labels and include shrimp. The app reads the sorted entries in [data/train](data/train) at startup. Keep those names and their order intact when using the saved weights.

## Results

The saved classification reports in [Main.ipynb](Main.ipynb) show **InceptionV3** with the highest reported accuracy among the five evaluated models. Each report covers 3,187 test images. Values below use the notebook's two-decimal precision and have not been independently reproduced.

| Model | Test accuracy | Training curves | Confusion matrix |
|---|---:|---|---|
| Custom CNN | 0.14 | [History](plots/Custom_CNN_history.png) | [Matrix](plots/Custom_CNN_confusion_matrix.png) |
| VGG16 | 0.16 | [History](plots/VGG16_history.png) | [Matrix](plots/VGG16_confusion_matrix.png) |
| ResNet50 | 0.31 | [History](plots/ResNet50_history.png) | [Matrix](plots/ResNet50_confusion_matrix.png) |
| MobileNetV2 | 0.16 | [History](plots/MobileNetV2_history.png) | [Matrix](plots/MobileNetV2_confusion_matrix.png) |
| InceptionV3 | 0.50 | [History](plots/InceptionV3_history.png) | [Matrix](plots/InceptionV3_confusion_matrix.png) |

The [models directory](models) also contains EfficientNetB0 weights, with a [history plot](plots/EfficientNetB0_history.png) and [matrix](plots/EfficientNetB0_confusion_matrix.png). The current notebook training loop and app selector both omit this sixth model.

## Training

![Notebook training saves HDF5 models. Streamlit loads one, resizes an RGB upload to 224 by 224, preprocesses it and ranks the scores.](docs/assets/readme/architecture.svg)

From the activated environment, install the notebook tools and open the experiment.

```bash
python -m pip install jupyterlab matplotlib seaborn scikit-learn
python -m jupyter lab Main.ipynb
```

> **Before running the training cells**, work in a separate clone if you want to preserve the supplied artifacts. The notebook writes to the existing paths in `models/` and `plots/`. The first transfer-learning run may download ImageNet weights.

- **Inputs** — The notebook resizes images to 224 × 224, rescales pixels by 1/255 and uses batches of 32. Training adds rotation, shifts, shear, zoom and horizontal flips.
- **Custom CNN** — Two convolution and max-pooling stages feed a 128-unit dense layer, dropout and an 11-way softmax.
- **Transfer learning** — A model-specific preprocessing layer feeds a frozen ImageNet backbone, global average pooling, dropout and a softmax classifier.
- **Evaluation** — Training runs for up to 20 epochs with early stopping. The test generator preserves file order so predictions align with the labels used for the classification reports and confusion matrices.

## Limitations

- **Preprocessing differs between paths.** The notebook rescales inputs before the transfer model's internal preprocessing layer. The app calls the backbone's preprocessing function before invoking the saved model, which can apply preprocessing twice. Treat the notebook scores separately from app predictions.
- **Class sizes vary sharply.** The training set has 1,096 examples of `animal fish` and only 30 of `animal fish bass`. Check per-class recall in the notebook before drawing conclusions from overall accuracy.
- **Reproducibility** — Dependencies are unpinned. Loading older HDF5 models with custom preprocessing layers can depend on the TensorFlow/Keras version.
- **Reuse** — The repository does not specify a license or establish dataset redistribution rights.

Built by [Tanuj Jain](https://github.com/TANUJ0751) · [Website](https://tanujs.in)
