# When should the model say "ask a person"?

**Question:** How much does accuracy improve if unsure cases are handed to a reviewer?

## Result

![result](figure.png)

| min_confidence | decided_by_model | accuracy_on_those |
|---|---|---|
| 0.0 | 1.0 | 0.97 |
| 0.3 | 0.9811 | 0.9819 |
| 0.5 | 0.8509 | 1.0 |
| 0.7 | 0.6552 | 1.0 |

Letting the model pass on about 15% of cases takes accuracy on the rest from 0.97 to 1.00.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Assumes the reviewer is available and better on hard cases, neither of which is tested.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
