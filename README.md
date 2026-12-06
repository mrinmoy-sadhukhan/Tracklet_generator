# REID_FINALE_KAGGLE: generate positive and negative pairs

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
