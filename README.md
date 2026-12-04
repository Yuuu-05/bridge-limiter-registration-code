# BoxReg

BoxReg aligns partial 3D scans of bridge girders with CAD models. It uses image detections to select structural regions, refines the alignment with ICP, and checks the pose by projecting CAD features back onto the image.

| Detection | Region selection | Registration |
|:---:|:---:|:---:|
| ![Detected girder features](paper_figures/1_yolo_detection_with_bbox.png) | ![Scan before and after cropping](paper_figures/2_frustum_roi_comparison.png) | ![Aligned scan and CAD model](paper_figures/4_registration_result.png) |

## Run

Install Git LFS and clone the code and [dataset](https://github.com/Yuuu-05/bridge-limiter-registration-dataset) side by side.

```sh
git lfs install
git clone https://github.com/Yuuu-05/bridge-limiter-registration-code.git
git clone https://github.com/Yuuu-05/bridge-limiter-registration-dataset.git
cd bridge-limiter-registration-code
python -m pip install -r requirements.txt
```

Set `BRIDGE_DATA_DIR` to the dataset’s `data` folder.

**PowerShell**

```powershell
$env:BRIDGE_DATA_DIR = (Resolve-Path "../bridge-limiter-registration-dataset/data").Path
```

**Linux / macOS**

```sh
export BRIDGE_DATA_DIR="$PWD/../bridge-limiter-registration-dataset/data"
```

Run `python -m src.main`. The default configuration uses the skew-T girder model and saves verification results in `outputs/`. See [configuration](src/config.py) to change the model or disable visualization.
