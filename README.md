# SIN-classifier
A project to classify animals of Singapore captured in camera trap images and videos.

## Workflow
1) Detect animals, people and vehicles in each video frame with MegaDetector (MDv6, run through
   [Pytorch-Wildlife](https://github.com/JoejynWan/Pytorch-Wildlife)), tracked and smoothed across
   frames.
2) Classify each detected animal to a Singapore species group with the SIN-Classifier (or with
   SpeciesNet for comparison), and assign one label per video.
3) Train and evaluate the SIN-Classifier on cropped detections with
   [MegaDetector-Classifier](https://github.com/JoejynWan/MegaDetector-Classifier).

## Repository layout
| Folder | Contents |
|---|---|
| `general/` | Inference: `PytorchWildlife_Vid.py` (MegaDetector + SIN-Classifier on videos), `SpeciesNet_Vid.py`, `PytorchWildlife_Imgs.py`; settings in `general/config.yaml` |
| `classify/` | Training: `video_to_crops.py` (crops for training) and `train_model.py`; settings in `classify/config_classify.yaml` |
| `sc_utils/` | Shared helpers: SIN-Classifier and SpeciesNet inference wrappers, smoother, corrupt-video check |
| `archive/` | Old pipeline (TensorFlow MegaDetector, CameraTraps / ai4eutils). Not used and not maintained |

# Initial Setup
## Virtual environment and packages
[Anaconda](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)
or Miniforge is used to manage the Python package dependencies of this project.

The required packages and their versions are listed in `environment.yml` in the root of this
repository. Create the environment with:
```
conda env create --file environment.yml
conda activate speciesnet
```
You should now see `(speciesnet)` prepended to the command line prompt.

## Other git repositories used by this project
Two other repositories are required. Both are forks with local fixes, so clone them (on the
branches below) instead of installing the released packages:

| Repository | Branch | Imported as | Used for |
|---|---|---|---|
| [Pytorch-Wildlife](https://github.com/JoejynWan/Pytorch-Wildlife) | `both_modelname_verbose` | `PytorchWildlife` | MegaDetector detection, tracking and inference |
| [MegaDetector-Classifier](https://github.com/JoejynWan/MegaDetector-Classifier) | `classify-longtail` | `md_classifier` | Classifier training (Plain and RSG algorithms, `Custom_Crop` dataset) |

After creating the environment, install them and this repository **without dependencies**, in
this order. Their own dependency lists pin packages (e.g. protobuf, or a PyPI release of
PytorchWildlife) that would overwrite the versions in `environment.yml`:
```
pip install --no-deps -e D:\CNN_Animal_ID\Pytorch-Wildlife
pip install --no-deps -e D:\CNN_Animal_ID\MegaDetector-Classifier
pip install --no-deps ultralytics-yolov5==0.1.1
pip install --no-deps yolov5==7.0.11
echo D:\CNN_Animal_ID\SIN-classifier> "%CONDA_PREFIX%\Lib\site-packages\sin_classifier.pth"
```
`yolov5` must be installed last so that its `yolov5/utils/general.py` replaces the
`ultralytics-yolov5` copy. The `.pth` file makes `sc_utils` and `general` importable from any
folder. Change the paths to wherever the repositories are cloned.

Check the installs with:
```
python -c "import PytorchWildlife as pw; print(pw.__file__)"
python -c "import md_classifier as mc; print(mc.__file__)"
```
Both paths should point into the cloned repositories.

The earlier dependencies on Microsoft's `CameraTraps` and `ai4eutils` repositories (and the
`PW_FT_classification` package) are no longer needed; only `archive/` uses them.

# Usage
Run all scripts from the root of this repository, as the config paths are relative to it.
```
python general/PytorchWildlife_Vid.py   # MegaDetector + SIN-Classifier (general/config.yaml)
python general/SpeciesNet_Vid.py        # MegaDetector + SpeciesNet (general/config.yaml)
python classify/video_to_crops.py       # training crops (classify/config_classify.yaml)
python classify/train_model.py          # train / test (classify/config_classify.yaml)
```
