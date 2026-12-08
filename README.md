# Swin Transformer + uncertainty: organ classification

A small Swin Transformer, written from scratch in PyTorch, that classifies 28×28 abdominal CT slices into 11 organs (OrganAMNIST). The project then measures how well its confidence can be trusted: calibration, MC dropout, test-time augmentation (TTA), temperature scaling and deep ensembles. It does this on the training distribution (axial slices) and on two shifted test sets (coronal and sagittal slices of the same organs).

Everything runs on a laptop CPU. Training takes about 15–25 minutes and evaluation about 5 minutes.

---

## Part 1: One-time setup

You need Python and VS Code installed. Do this once.

**1. Install Python 3.12** from https://www.python.org/downloads/. On Windows, tick **"Add python.exe to PATH"** on the first installer screen.
This gives you the language the code is written in. The PATH tick lets the terminal find it.

**2. Install VS Code** from https://code.visualstudio.com, then open it, go to the Extensions panel (Ctrl+Shift+X) and install **"Python"** by Microsoft.
The extension lets VS Code run and debug Python files.

**3. Unzip `swin_classifier.zip`** somewhere sensible, e.g. `Documents\swin_classifier`.
This is the project folder. Everything below happens inside it.

**4. Open the folder in VS Code**: File → Open Folder → choose `swin_classifier`.
VS Code then treats the folder as one project and picks up the run buttons in `.vscode/`.

**5. Open a terminal inside VS Code**: Terminal → New Terminal.
A command line opens at the bottom of the window, already inside the project folder.

**6. Create a virtual environment**:
```
python -m venv .venv
```
This makes a private Python installation in a `.venv` folder, so this project's packages don't clash with anything else on your computer.
(On Mac, use `python3` instead of `python`.)

**7. Activate it**:
```
.venv\Scripts\activate
```
This switches the terminal to use the private Python. You'll see `(.venv)` at the start of the line. On Mac: `source .venv/bin/activate`.
If Windows says "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and try again.

**8. Install PyTorch (CPU version)**:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
This installs the deep-learning library. The CPU build is ~200 MB, compared with ~2 GB for the default GPU build that your laptop can't use.

**9. Install the remaining packages**:
```
pip install -r requirements.txt
```
This installs numpy, scikit-learn (for AUROC), matplotlib (for plots) and medmnist (which downloads the dataset).

**10. Point VS Code at the environment**: press Ctrl+Shift+P, type **"Python: Select Interpreter"**, and choose the one with `.venv` in it.
This makes the run buttons use the Python you just installed packages into.

---

## Part 2: Running it

Every step can be run from the terminal **or** from the Run and Debug panel (Ctrl+Shift+D → pick the configuration in the dropdown → green ▶). Make sure `(.venv)` is showing in the terminal first. If you open a new terminal later, repeat step 7.

**Step A: Quick test (~1 min)**
```
python train.py --epochs 1 --max_train 3000
```
Downloads the axial dataset (~40 MB, first time only) and trains for one short epoch. It confirms that everything is installed. Expect validation accuracy of around 0.3, because the model has barely trained.

**Step B: Train properly (~15–25 min)**
```
python train.py
```
Trains on 10,000 images for 15 epochs. Each line shows the loss going down and the accuracy going up. Whenever validation accuracy improves, the model is saved to `runs/swin_seed0.pt`. Expect about 0.88 validation accuracy by the end. Add `--max_train 34561` to use the full training set (about 3.5× slower, and more accurate).

**Step C: Evaluate (~5 min)**
```
python evaluate.py
```
Loads `runs/swin_seed0.pt` and tests it on 2,000 axial, 2,000 coronal and 2,000 sagittal images, with each uncertainty method. The first run downloads the coronal and sagittal datasets. It prints a table and saves:
- `results/metrics.csv`: the same table, which you can open in Excel.
- `results/figures.png`: the reliability diagram, risk–coverage curve and uncertainty histograms.

**Step D (optional): Deep ensemble**
```
python train.py --seed 1
python train.py --seed 2
python evaluate.py --ckpt runs/swin_seed0.pt runs/swin_seed1.pt runs/swin_seed2.pt
```
Trains two more copies of the model from different random starting points, then evaluates all three together. The ensemble's disagreement is another estimate of epistemic uncertainty, and an `ensemble` row appears in the table.

---

## Part 3: Reading the output

**Terminal table columns**

| column | meaning | good |
|---|---|---|
| acc | fraction classified correctly | high |
| ECE | expected calibration error: average gap between stated confidence and actual accuracy | low |
| NLL | negative log-likelihood: penalises confident wrong answers heavily | low |
| Brier | squared error between the probability vector and the one-hot true label | low |
| AUROC_H | can predictive entropy tell wrong predictions from right ones? 0.5 = chance, 1 = perfect | high |
| AUROC_MI | the same, using mutual information (epistemic part only) | high |
| mean H / mean MI | average uncertainty | should **rise** on coronal/sagittal |

**Rows (methods)**
- `softmax`: one deterministic forward pass; the confidence is the max softmax probability.
- `temp_scaled`: logits divided by a temperature T fitted on the validation set. T>1 softens an over-confident model and T<1 sharpens an under-confident one. Accuracy never changes.
- `mc_dropout`: dropout left on at test time, giving T different predictions from one model.
- `tta`: the image randomly shifted by ±2 px and its brightness jittered, giving T predictions. There are **no flips**, because left and right organs (kidney-L/R, lung-L/R, femur-L/R) are different classes.
- `ensemble`: one prediction from each independently trained model.

**figures.png**
- **(a) Reliability diagram**: each dot is a confidence bin. On the diagonal is perfect calibration; below it means over-confident, above it under-confident.
- **(b) Risk–coverage**: if the model is only allowed to answer the most-certain X% of cases, what is its error rate? A lower curve means the uncertainty is more useful for flagging cases for human review.
- **(c) Uncertainty histograms**: how far the coronal and sagittal distributions shift right of the axial one.

**What I got (seed 0, defaults)**

| test set | acc | ECE (softmax) | ECE (TTA) | AUROC_H (TTA) |
|---|---|---|---|---|
| axial (same distribution) | 0.78 | 0.028 | 0.063 | 0.85 |
| coronal (shifted) | 0.62 | 0.116 | 0.031 | 0.77 |
| sagittal (shifted) | 0.45 | 0.256 | 0.184 | 0.68 |

- **Accuracy and calibration both degrade under shift**, and the model stays over-confident on data it has never seen. This is the core problem your project addresses.
- **Uncertainty rises under shift**, but not by as much as the error rate. TTA reacts most (mean MI ≈ 0.11 → 0.16) and MC dropout least.
- **Temperature scaling hurt here.** The fitted T = 0.84 (<1) sharpened predictions, because the model was slightly under-confident on the validation set (88% accuracy). But the test set is harder (78%), so sharpening made test calibration worse. A temperature only transfers if validation and test look alike, which is a good point for a write-up.
- **The validation–test gap** (0.88 vs 0.78) is partly patient-level variation in OrganAMNIST's splits. Training on the full set and for longer narrows it.

---

## Part 4: Code map

```
train.py        training loop (AdamW, one-cycle LR, shift + intensity augmentation)
evaluate.py     all methods x all test sets -> table, CSV, figures
src/swin.py     the Swin Transformer, in reading order:
                  PatchEmbed -> window_partition -> WindowAttention
                  -> SwinBlock (shifted windows + mask) -> PatchMerging -> SwinClassifier
src/data.py     MedMNIST loading, normalisation, augmentation
src/uq.py       MC dropout, TTA, ensembles, temperature scaling,
                entropy / mutual information, ECE, NLL, Brier, AUROC, risk-coverage
```

**Model size**: 28×28 image → 2×2 patches → 14×14 tokens (48 channels) → 2 Swin blocks with 7×7 windows (the second shifted by 3) → patch merging → 7×7 tokens (96 channels) → 2 more blocks → average → 11 logits. That's 0.30 M parameters. The real Swin-T has 28 M.

**Things to try**
- `--dropout 0.3`: does MC dropout's mutual information become more informative?
- `--max_train 34561 --epochs 30`: the full dataset, for a better model.
- In `src/swin.py`, change `window=7` to `window=2` or `window=14` to see how window size affects accuracy (14 = global attention, i.e. a plain ViT).
- Use `size=64` in `load_split` with `img_size=64, patch=4, window=4, depths=(2,2,2)` for higher-resolution images.

## Troubleshooting
- **`ModuleNotFoundError`**: the `.venv` isn't active. Run step 7 again, or re-select the interpreter (step 10).
- **The download hangs or fails**: MedMNIST is hosted on Zenodo. Retry, or download `organamnist.npz` (and `organcmnist.npz`, `organsmnist.npz`) from https://zenodo.org/records/10519652 into a `data/` folder in the project.
- **It's too slow**: reduce `--max_train` (training) or `--max_test` / `--T` (evaluation).
