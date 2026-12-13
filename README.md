# P6: fish species identification from cormorant pellets

Image classification of fish species from photographs of bone fragments found in cormorant pellets. The goal is to help researchers study cormorant diets without manual identification by specialists.

## Data

The data is in `Project P6/`:

- `Project P6 - data.xlsx`: one row per pellet. Two sheets:
  - `Männaklaid` (131 pellets, used for training, validation and cross-validation)
  - `Tondirahu` (9 pellets, held-out test set)
  
  Columns give the sample id, date and area, the photo file name, and the number of bones of each species found in the pellet. Species names are in Estonian.
- `Pellet samples/`: one JPG photo per pellet.
- `Reference collection/`: reference photos without labels. They are not used by the notebook.

## Notebook

`P6_multilabel.ipynb` runs the full pipeline. Run it from the repository root, so that `Project P6/` is found next to it.

The pipeline:

1. Loads the labels and photos, and keeps only the species present in at least 20 pellets of `Männaklaid`.
2. Splits the data by pellet, so photos of the same pellet stay in the same split.
3. Preprocesses the photos: resizing, and 4 rotations (0, 90, 180, 270 degrees) of each training photo.
4. Compares models with the same metrics:
   - majority-class baseline
   - ResNet18 (ImageNet weights, fine-tuned), trained with and without augmentation
   - ResNet18 with 5-fold cross-validation and per-species thresholds chosen on out-of-fold predictions
   - Random Forest and kNN on frozen ResNet50 features
   - decision tree, kNN and PCA + kNN on 64×64 grayscale pixels
5. Evaluates on the `Tondirahu` test set, restricted to the species present in it.
6. Builds a heat map for each photo: the image is split into regions by a quadtree, and each region is labelled by the species whose predicted probability is high (or left mixed).

## Metrics

- `accuracy`: fraction of correct presence/absence decisions over all species and pellets.
- `weighted_accuracy`: mean over species of (sensitivity + specificity) / 2.
- `f1_weighted` and `mean_f1_macro`: F1 scores computed over species.

## Requirements

Python 3 with `numpy`, `pandas`, `matplotlib`, `pillow`, `torch`, `torchvision`, `scikit-learn`, `openpyxl`. A GPU is recommended for the ResNet models.

## Outputs

The notebook writes to `runs/`:

- `model_v2.pt`: weights of the final ResNet18 model
- `test_percentages.csv`: predicted probability of each species for each test photo
- `metrics.csv`: metrics of every model on the test set

## Known limitations

- The test set has only 9 pellets, and some species have very few positives, so the metrics are noisy.
- `must mudil` has only a few pellets, so its scores are unstable.
- Photos are downscaled to 128 px for the ResNet models, which may lose fragment detail.
