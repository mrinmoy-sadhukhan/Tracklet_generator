# REID_FINALE_KAGGLE: generate positive and negative pairs

# Tracklet_Generator: generate positive and negative pairs

## Dataset, formats, and required files

This pipeline uses **WILDTRACK**, a multi-camera pedestrian dataset. The supervised pair labels come from the ground-truth `personID` in its annotations. Camera views identify where each person was observed. The inspected embedded-tracklet file contains 169 identities across 7 cameras; these counts describe this prepared input, not necessarily every identity in the full raw dataset.

### Required files for the shortest route

To generate positive and negative pairs now, you need only these existing project files, plus Python and NumPy:

| File | Format | What it contains / why it is needed |
| --- | --- | --- |
| `generate_identity_split_pairs.py` | Python script (`.py`) | Splits person IDs, generates labeled pairs, checks them, and saves outputs |
| `tracklets_with_embeddings.pkl` | Python pickle (`.pkl`) containing a list of dictionaries | Final tracklets; each has `pid`, `camera`, `tracklet_id`, frame metadata and NumPy arrays for embeddings, boxes, centers and frames |

The pair generator directly uses `pid` and `camera` and stores positions into that list. It does not run a neural network or compute embeddings. It can also accept `wildtrack_gt_tracklets.pkl` with `--tracklets wildtrack_gt_tracklets.pkl` when you need metadata-only pairs, but those indices then refer to the raw list. For the embedding-based training workflow, use the default embedded-tracklet file and regenerate pairs whenever that list changes.

### Required files when rebuilding from raw WILDTRACK data

| Input or intermediate | Format and expected structure | Used by |
| --- | --- | --- |
| `annotations_positions/00000000.json`, etc. | JSON list of people per frame; each person has `personID` and `views`; view records contain `viewNum`, `xmin`, `ymin`, `xmax`, `ymax` | Notebook cell 9 reads annotations to build person/camera histories |
| `Image_subsets/C1/00000000.png`, etc., through `C7` | PNG camera images; eight-digit original frame numbers | Notebook cell 31 reads frames and crops each annotated person |
| `wildtrack_gt_tracklets.pkl` | Pickled list; each tracklet has `tracklet_id`, `pid`, `camera`, `start_frame`, `end_frame`, and `detections`; each detection has `frame`, `bbox`, and `center` | Written by cell 12 and read by cell 31 |
| `osnet_x1_0_market1501.pth` | PyTorch model checkpoint for the configured OSNet extractor | Cell 31 extracts appearance embeddings; configure the actual checkpoint path |
| `tracklets_with_embeddings.pkl` | Pickled final list with `embedding_seq`, `bbox_seq`, `center_seq`, and `frame_seq` arrays | Input to the final pair generator |

The annotation camera index is zero-based (`viewNum`); cell 31 maps camera 0 to image folder `C1`, and so on. It uses the original JSON filename number to locate the matching PNG.

The notebook's existing raw dataset root is:

```text
C:\Users\Mrinmoy\Desktop\wildtrack with all details kaggle\Wildtrack
  annotations_positions/
    00000000.json
    ...
  Image_subsets/
    C1/00000000.png
    ...
    C7/00000000.png
```

A project-local alternative is `datasets/Wildtrack/sequence1/src`, provided it contains the same annotation and image layout. Raw videos, YOLO detections, `X.npy`, `y.npy`, and `best_gru_pairnet.pth` are not required for the direct ground-truth pair-generation route.
## 1. What to run now (If your embeddings already exist)

Open the project in VS Code, open Terminal > New Terminal, and run these PowerShell commands:

```powershell
Set-Location 'C:\Users\Mrinmoy\Desktop\REID_FINALE_KAGGLE'
python generate_identity_split_pairs.py --tracklets tracklets_with_embeddings.pkl --output-dir identity_split_pairs --train-ratio 0.8 --negative-ratio 1.0 --seed 42
Get-Content .\identity_split_pairs\summary.json
```

This is the final pair-generation command. You do not need to run either notebook, preprocessing, or model training again when using the existing embeddings. Re-running replaces the four generated files in `identity_split_pairs`; use another output directory if you want a separate run.

The generator uses Python standard-library code. Loading the existing embedding pickle also requires NumPy. If Python reports `No module named numpy`, run `python -m pip install numpy` in the same environment and retry.

## 2. Meaning of the labels and output files

- Positive (`label = 1`): same ground-truth person ID, different cameras.
- Negative (`label = 0`): different ground-truth person IDs. Same-camera negatives are allowed by default.
- `--negative-ratio 1.0` requests one unique negative for every positive within each split.
- Identities are split before generating pairs, so training and test identities do not overlap. The 80/20 setting applies to identities, not pair counts.
- For different-camera negatives only, append `--negative-cross-camera-only` to the command. Counts and sampled pairs may change.

| Output | Contents |
| --- | --- |
| `identity_split_pairs/train_pairs_identity.pkl` | Training pairs, containing both labels |
| `identity_split_pairs/test_pairs_identity.pkl` | Test pairs, containing both labels |
| `identity_split_pairs/identity_split.json` | Person IDs and tracklet indices assigned to each split |
| `identity_split_pairs/summary.json` | Counts, configuration, and identity-overlap result |

Pairs contain `tracklet_a`, `tracklet_b`, `label`, and person/camera metadata. The two tracklet fields are list positions in the exact input pickle, not necessarily `tracklet_id` values. Keep that input file with the pairs and do not sort/filter it after pair generation.

## 3. Verified result on your current data

The command was executed successfully with your input and a separate scratch output directory, leaving your existing pair files unchanged.

Input: 2,485 tracklets, 169 identities, 7 cameras.

| Split | Identities | Positive | Negative | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 135 | 78,391 | 78,391 | 156,782 |
| Test | 34 | 21,591 | 21,591 | 43,182 |
| Combined | 169 | 99,982 | 99,982 | 199,964 |

The generator's label, index, split-membership, and train/test overlap checks passed. Train/test PID overlap was zero. Raw-data rebuilding and neural-network training were not executed for this README.

## 4. File and cell sequence when rebuilding from raw data

Use this sequence only if you need new tracklets or embeddings:

```text
WILDTRACK annotations + camera images
  -> trackletgenerator.ipynb: cells 9, 11, 12
  -> wildtrack_gt_tracklets.pkl
  -> trackletgenerator.ipynb: cell 31
  -> tracklets_with_embeddings.pkl
  -> generate_identity_split_pairs.py (command in section 1)
  -> identity_split_pairs/train_pairs_identity.pkl
  -> identity_split_pairs/test_pairs_identity.pkl
```

Cell numbers here count every notebook cell from the top, including Markdown cells. They are not the notebook's execution counters. Use the code descriptions below to identify them.

1. Open `trackletgenerator.ipynb` in VS Code and select your Python environment as the notebook kernel. Set the working directory to the project in a new cell:

   ```python
   import os
   os.chdir(r"C:\Users\Mrinmoy\Desktop\REID_FINALE_KAGGLE")
   print(os.getcwd())
   ```

2. Run cell 9, which starts with `import os`, `import json`, `import pickle`, and defines `ANN_DIR`, `TRACKLET_LEN = 20`, and `STRIDE = 10`. It reads annotations into `tracks`. The existing absolute annotation directory is:

   ```python
   ANN_DIR = r"C:\Users\Mrinmoy\Desktop\wildtrack with all details kaggle\Wildtrack\annotations_positions"
   ```

   Alternatively, use the project's annotation copy:

   ```python
   ANN_DIR = r"C:\Users\Mrinmoy\Desktop\REID_FINALE_KAGGLE\datasets\Wildtrack\sequence1\src\annotations_positions"
   ```

3. Run cell 11, starting `tracklets = []`. It makes windows of 20 detections with stride 10 for each person/camera. Short histories are excluded. These are windows over available detections; the code does not enforce uninterrupted frame spacing. The `print(chunk)` line can be commented out to reduce output.

4. Run cell 12, which saves `wildtrack_gt_tracklets.pkl`. Cells 2–8 are exploratory checks; cell 10 is an inspection expression and is not required.

5. Run cell 31, the large extraction cell starting with OpenCV/NumPy imports and `from torchreid.utils import FeatureExtractor`. Before running it:

   - Set `ROOT` to the dataset root containing `Image_subsets/C1` through `C7`. The existing root is `C:\Users\Mrinmoy\Desktop\wildtrack with all details kaggle\Wildtrack`. The project-local alternative is `C:\Users\Mrinmoy\Desktop\REID_FINALE_KAGGLE\datasets\Wildtrack\sequence1\src`.
   - Use an environment with `numpy`, `opencv-python`, `tqdm`, PyTorch and Torchreid providing `torchreid.utils.FeatureExtractor`. Verify the existing environment with:

     ```powershell
     python -c "import numpy, cv2, tqdm, torch; from torchreid.utils import FeatureExtractor; print('CUDA available:', torch.cuda.is_available())"
     ```

   - The cell specifies `model_path="osnet_x1_0_market1501.pth"`. That file was absent from the project root during inspection. Point `model_path` to the actual compatible checkpoint before rebuilding; do not assume the intended weights loaded successfully.
   - The cell specifies `device="cuda"`. Use `device="cpu"` if CUDA is unavailable; extraction will be slower.
   - The cell reads images named like `00000000.png`, saves crops under `tracklet_gallery`, and writes `tracklets_with_embeddings.pkl`. Tracklets with fewer than five valid crops are dropped.

6. Optionally run cells 32 and 33 to inspect the saved embedding shape and keys.
7. Return to the terminal and run the command in section 1. Generate pairs AFTER extracting embeddings so indices match the final, filtered list.

Do not use Run All for this task: later cells train models, write additional files, and perform separate experiments.

## 5. Which other files are needed?

| File | Role in this task |
| --- | --- |
| `generate_identity_split_pairs.py` | Final generator; use directly with existing embeddings |
| `trackletgenerator.ipynb` | Raw ground-truth tracklets, embeddings, older pair generation, and training experiments |
| `preprocess.py` | Separate annotation/frame/MOT export workflow; not required by the tracklet cells above |
| `reid-finale.ipynb` | Detection-based tracking, triplet mining, BEV association and visualization; not a prerequisite for these ground-truth pair files |
| `wildtrack_pairs.pkl` | Legacy mixed pair file; the new generator does not update it |
| `X.npy`, `y.npy`, model `.pth` files | Downstream features/training artifacts; unnecessary for generating labels |

If you separately want preprocessing, its command is `python preprocess.py --dataset Wildtrack` from the project root. It reads `datasets/Wildtrack/metainfo.json` and writes to `datasets/Wildtrack/sequence1/output`. It is not step one of the direct pair pipeline.

## 6. Older notebook code to avoid for the final dataset

Cells 15, 17, 19, 21 and 22 load raw tracklets, create positives/negatives, shuffle, and save `wildtrack_pairs.pkl`. This legacy route samples negatives without deduplication. It also creates pair indices before cell 31 can remove invalid tracklets. Reusing those indices with filtered embeddings can mislabel examples or cause index errors.

Cells 46 and 67 use pair-level random train/test splitting, which can put the same person in both sets. Use the two identity-split output files instead. Do not combine them and apply another random pair split.

For the GRU section, replace the old loading/splitting cells 66–67 with the following, then run cell 68 onward as appropriate (after defining the classes in cells 62–64 and model setup in cell 65):

```python
import pickle

with open("tracklets_with_embeddings.pkl", "rb") as f:
    tracklets = pickle.load(f)
with open("identity_split_pairs/train_pairs_identity.pkl", "rb") as f:
    train_pairs = pickle.load(f)
with open("identity_split_pairs/test_pairs_identity.pkl", "rb") as f:
    test_pairs = pickle.load(f)

pairs = train_pairs + test_pairs
train_ids = list(range(len(train_pairs)))
test_ids = list(range(len(train_pairs), len(pairs)))
```

The existing `TrackletPairDataset` accepts these variables. Training itself is beyond pair generation; its GPU and batching requirements still apply. After any later notebook cell sorts `tracklets` (such as cell 103), reload the original pickle before using these pair indices.

## 7. Inspect positive and negative pairs

Run this in a notebook cell with the project as its working directory:

```python
import pickle
from collections import Counter

with open("tracklets_with_embeddings.pkl", "rb") as f:
    tracklets = pickle.load(f)
with open("identity_split_pairs/train_pairs_identity.pkl", "rb") as f:
    pairs = pickle.load(f)

print("Counts by label:", Counter(p["label"] for p in pairs))
for label in (1, 0):
    p = next(p for p in pairs if p["label"] == label)
    a, b = tracklets[p["tracklet_a"]], tracklets[p["tracklet_b"]]
    print("Positive" if label == 1 else "Negative", p)
    print("Person/camera A:", a["pid"], a["camera"])
    print("Person/camera B:", b["pid"], b["camera"])
```

Both labels are stored together in each split file. These are labeled tracklet references, not copied image pairs. For crop images, use the corresponding `tracklet_gallery/pid_<pid>/tracklet_<tracklet_id>` folders if they were produced during extraction.
