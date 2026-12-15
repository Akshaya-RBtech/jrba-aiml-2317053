# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `encode_labels` | `" no "` and `"YES"` raise `KeyError` | Looked up `LABELS[v]` without cleaning the text | Use `LABELS[v.strip().lower()]`; unknown words such as "maybe" still raise `KeyError` | My test with `["Yes", " no ", "YES", "No"]` failed with a traceback |
| 2 | `split_and_scale` | Scaler learns from the test rows too (data leakage); training mean is not 0 | `StandardScaler().fit(X)` ran on all rows before the split | Split first, then `fit(X_train)` | Test checked `a.mean(axis=0)` is about 0 – it was not |
| 3 | `apply_threshold` | A probability equal to the threshold gives 0 instead of 1 | Used `p > threshold` | Changed to `p >= threshold` | Starter test `apply_threshold([0.5]) == [1]` failed |
| 4 | `confusion_counts` | False positives and false negatives are swapped | The `actual == 1 and predicted == 0` branch added to `fp`, the `else` branch added to `fn` | Swapped them: actual 1 / predicted 0 is `fn`, otherwise `fp` | Hand-counted the 8-item example: expected (3, 1, 2, 2) |
| 5 | `precision_recall` | `ZeroDivisionError` when there are no predicted (or actual) positives | Divided by `tp + fp` / `tp + fn` without checking for 0 | `... if (tp + fp) else 0.0` for each ratio | Test `precision_recall([1, 1, 0], [0, 0, 0])` raised a traceback |
| 6 | `f1` | `f1(1.0, 0.5)` gives 0.75 instead of 0.667 | Used the arithmetic mean `(p + r) / 2` | Harmonic mean `2 * p * r / (p + r)` | My test expected 0.667 and got 0.75 |

Note: bugs 4 and 5 interact – with swapped `fp`/`fn` the precision and recall values were also wrong, so
I fixed and tested `confusion_counts` first.
