# Saudi Date Varieties Classifier

Classifying 9 Saudi date (Tamr) varieties from photos using Deep
Learning: a custom CNN, Transfer Learning and Fine-Tuning with PyTorch.

## Project Overview

This project teaches a computer to look at a photo of a date fruit and
tell which of 9 Saudi varieties it is. We build and compare five models,
evaluate them on a held-out test set, choose the best one by accuracy,
speed and size, and export it to ONNX so it can run without PyTorch.

The project covers the full pipeline: data exploration,
train/validation/test split, data augmentation, a CNN built from
scratch, three pretrained models, frozen feature extraction,
fine-tuning, class-imbalance handling, evaluation metrics, confusion
matrix, testing on new photos, and deployment.

## Problem Description

Date varieties look very similar to a non-expert: they share colours,
shapes and sizes. Recognising them manually is slow and needs
experience. The goal is a model that classifies a date photo into one of
9 varieties automatically and reliably.

Challenges handled in this project:

- Visually similar varieties that can be confused with each other.

- Imbalanced classes: Sokari has 264 images while Medjool has only 135
  (imbalance ratio 1.96).

- A small dataset (1,658 images), which is why transfer learning is
  used.

- Limited hardware: all training was done on a CPU, so the number of
  epochs was kept small.

## Dataset & Model Used

### Dataset

**Source:** Date Fruit Image Dataset in Controlled Environment (Kaggle,
by wadhasnalhamdan):
https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment

- Total images: 1,658, in 9 classes: Ajwa, Galaxy, Medjool, Meneifi,
  Nabtat Ali, Rutab, Shaishe, Sokari, Sugaey.

- Split (stratified): Train 1,160 (70%), Validation 249 (15%), Test 249
  (15%).

- Photos were taken in a controlled environment (uniform background and
  lighting).

| **Variety** | **Images** | **Variety** | **Images** |
|-------------|------------|-------------|------------|
| Ajwa        | 175        | Rutab       | 146        |
| Galaxy      | 190        | Shaishe     | 171        |
| Medjool     | 135        | Sokari      | 264        |
| Meneifi     | 232        | Sugaey      | 168        |
| Nabtat Ali  | 177        |             |            |

### Models

| **Model**           | **Approach**                       | **What is trained**                           |
|---------------------|------------------------------------|-----------------------------------------------|
| Custom CNN          | Built from scratch (3 conv blocks) | All weights                                   |
| ResNet18            | Transfer learning, frozen          | New last layer only (model.fc)                |
| MobileNetV3-Small   | Transfer learning, frozen          | New last layer only (classifier\[3\])         |
| EfficientNet-B0     | Transfer learning, frozen          | New last layer only (classifier\[1\])         |
| ResNet18 fine-tuned | Fine-tuning with weighted loss     | Last layer + layer4 (about 75% of parameters) |

The pretrained models come from torchvision and were trained on
ImageNet. For each one, the last layer (1000 outputs) is replaced by a
layer with 9 outputs.

## Workflow / Architecture

1.  **Setup:** install libraries and choose the device (CPU/GPU).

2.  **Download data:** download the dataset from Kaggle with kagglehub
    and build a table of image paths and labels.

3.  **Explore:** count images per variety, check class imbalance, view
    sample photos.

4.  **Split:** 70% train, 15% validation, 15% test (stratified).

5.  **Preprocess:** resize to 256, crop to 224x224, convert to tensor,
    normalize with ImageNet mean and std.

6.  **Augment (training only):** random crop, horizontal flip, rotation
    (15 degrees), brightness jitter (0.3).

7.  **Load:** Dataset and DataLoader with batch size 32; shuffle only
    the training set.

8.  **Train:** Custom CNN, then frozen pretrained models, then
    fine-tuning ResNet18 with class weights. Loss: CrossEntropyLoss;
    optimizer: Adam. The best epoch (highest validation accuracy) is
    kept.

9.  **Evaluate:** Accuracy, Precision, Recall and Macro F1 on the test
    set, plus a confusion matrix.

10. **Compare:** accuracy, inference time per photo and model size.

11. **Test and deploy:** predict on new photos, optional live camera
    test, export the best model to ONNX and verify it gives the same
    answer as PyTorch.

### Custom CNN architecture

    Conv2d(3 -> 32)   + ReLU + MaxPool2d(2)
    Conv2d(32 -> 64)  + ReLU + MaxPool2d(2)
    Conv2d(64 -> 128) + ReLU + MaxPool2d(2)
    AdaptiveAvgPool2d(1) -> Flatten -> Dropout(0.3) -> Linear(128 -> 9)

### Training settings

- Image size: 224, batch size: 32.

- Custom CNN and frozen models: Adam, learning rate 0.001, 5 epochs.

- Fine-tuning ResNet18: Adam, learning rate 0.0001, 3 epochs, weighted
  loss (class weights computed as total images / (number of classes x
  images of the class)).

## Results & Evaluation

All numbers below are measured on the held-out test set (249 images).
Time per photo was measured on a CPU.

| **Model**                | **Accuracy** | **Precision** | **Recall** | **Macro F1** | **Time (ms)** | **Size (MB)** |
|--------------------------|--------------|---------------|------------|--------------|---------------|---------------|
| ResNet18 fine-tuned      | 0.964        | 0.971         | 0.964      | 0.966        | 45.08         | 42.65         |
| ResNet18 (frozen)        | 0.863        | 0.879         | 0.869      | 0.865        | 38.72         | 42.65         |
| EfficientNet-B0 (frozen) | 0.855        | 0.880         | 0.858      | 0.861        | 33.20         | 15.33         |
| MobileNetV3 (frozen)     | 0.779        | 0.846         | 0.774      | 0.790        | 11.92         | 5.83          |
| Custom CNN               | 0.357        | 0.269         | 0.360      | 0.291        | 17.78         | 0.36          |

### Conclusions

- **Best model:** ResNet18 fine-tuned, with 96.4% accuracy and Macro F1
  of 0.966 (240 of 249 test images correct).

- **Best for a phone app:** MobileNetV3-Small, the fastest (11.92 ms)
  and smallest pretrained model (5.83 MB), at the cost of lower accuracy
  (77.9%). EfficientNet-B0 is a middle choice (85.5%, 15.33 MB).

- **Fine-tuning vs frozen:** fine-tuning improved ResNet18 accuracy from
  86.3% to 96.4% (about 10 points) with the same model size.

- **Custom CNN:** the weakest (35.7%) because it learns from scratch on
  a small dataset with few epochs, while pretrained models start from
  ImageNet knowledge.

- **Confusion matrix:** only 9 mistakes out of 249. The largest
  confusion is Galaxy predicted as Meneifi (2 photos). Meneifi received
  6 of the 9 mistakes: the model has full recall for Meneifi but lower
  precision, so it tends to guess Meneifi when unsure.

Note: the fine-tuned model also uses class weights and a different
learning rate, so part of the improvement may come from those settings
and not from fine-tuning alone.

## Technologies Used

- **Language:** Python 3.11

- **Deep learning:** PyTorch, torchvision

- **Data and metrics:** NumPy, pandas, scikit-learn

- **Visualization:** Matplotlib, seaborn

- **Images and camera:** Pillow, OpenCV

- **Data download:** kagglehub

- **Deployment:** ONNX, ONNX Runtime

- **Tools:** Jupyter Notebook, Visual Studio Code, Git and GitHub

## How to Run the Project

1.  Clone the repository and open the folder.

2.  Create and activate a virtual environment (Python 3.11).

3.  Install the libraries from requirements.txt.

4.  Open the notebook in VS Code (or Jupyter) and select the .venv
    kernel.

5.  Log in to Kaggle once, with kagglehub.login(), so the dataset can be
    downloaded.

6.  Run the cells from top to bottom. The dataset is downloaded
    automatically (about 3 GB).

Commands for steps 1 to 3 (Windows):

    git clone YOUR_REPOSITORY_LINK
    cd YOUR_PROJECT_FOLDER
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Notes:

- Training on a CPU is slow. A GPU (for example Google Colab with a T4)
  makes it much faster.

- Running the notebook creates best_model.pt and date_classifier.onnx in
  the project folder.

- The live camera step (Step 18) is optional and works only on a
  computer with a webcam, not in Colab.

## Future Improvements

- Collect photos with different backgrounds, lighting and cameras,
  because the dataset was taken in a controlled environment and accuracy
  may drop on real-world photos.

- Fine-tune MobileNetV3 and EfficientNet-B0 as well, to get a model that
  is both small and accurate for mobile apps.

- Train for more epochs and tune the learning rate and the number of
  unfrozen layers.

- Add more images of the varieties that are often confused (Galaxy,
  Meneifi, Sokari, Sugaey).

- Quantize the ONNX model to make it even smaller and faster on phones.

- Build a simple web or mobile app that uses the ONNX model.

- Add a confidence threshold so the app says "not sure" instead of
  guessing.

## SDAIA Academy GitHub Repository Link

https://github.com/SDAIAAcademy
