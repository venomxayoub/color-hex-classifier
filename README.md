# Hex To CSS Color Classifier

This subproject trains a small supervised model that maps random hex colors to the nearest CSS named color.

The label rule is deterministic:

```text
hex -> RGB -> nearest canonical CSS named color by RGB Euclidean distance
```

CSS includes alias names with identical RGB values, such as `aqua`/`cyan`, `fuchsia`/`magenta`, and `gray`/`grey`. Because RGB alone cannot distinguish aliases, the dataset stores all CSS keywords in metadata but trains on the unique RGB palette.

## Local Setup

From this directory:

```bash
pip install -r requirements.txt
python scripts/prepare_dataset.py
python scripts/train.py
python scripts/eval.py
python scripts/predict.py "#FF5733" "#3498DB" "#111111"
```

Default dataset:

- `900,000` train examples
- `50,000` validation examples
- `50,000` test examples
- random RGB values
- labels are nearest CSS named colors

## Kaggle Notebook

Create a Kaggle notebook with GPU enabled, then run these cells.

Clone:

```python
!git clone https://github.com/venomxayoub/color-hex-classifier.git
%cd color-hex-classifier
```

Install dependencies:

```python
!pip install -r requirements.txt
```

Generate the 1M-example dataset:

```python
!python scripts/prepare_dataset.py
```

Train:

```python
!python scripts/train.py --device cuda
```

Evaluate:

```python
!python scripts/eval.py --device cuda
```

Predict:

```python
!python scripts/predict.py "#FF5733" "#3498DB" "#111111" --device cuda
```

Or run the notebook-ready script:

```python
!python kaggle_train.py
```

Outputs are written to:

```text
artifacts/color_hex
```

On Kaggle, copy checkpoints to `/kaggle/working` if you want them saved as notebook output:

```bash
python scripts/train.py \
  --device cuda \
  --checkpoint-dir /kaggle/working/color_hex/checkpoints
```

Then evaluate:

```bash
python scripts/eval.py \
  --device cuda \
  --checkpoint /kaggle/working/color_hex/checkpoints/latest.pt
```

## Useful Options

Smaller smoke test:

```bash
python scripts/prepare_dataset.py \
  --output-dir artifacts/color_hex_smoke \
  --train-size 2000 \
  --val-size 400 \
  --test-size 400

python scripts/train.py \
  --data-dir artifacts/color_hex_smoke \
  --checkpoint-dir artifacts/color_hex_smoke/checkpoints \
  --max-steps 20
```

Longer training:

```bash
python scripts/train.py \
  --device cuda \
  --batch-size 4096 \
  --max-steps 10000
```
