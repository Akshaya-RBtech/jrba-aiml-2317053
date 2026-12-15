# Model Card – MFN Churn Model

## 1. What the model does
The model estimates whether a Malligai Fibernet customer will disconnect next month, so the support
team can phone likely leavers with an offer. It is a scikit-learn Pipeline (median imputer, scaler,
one-hot encoder, then a model). I recommend `logistic_balanced`.

## 2. Data
`data/customers.csv`, cleaned by `prep.py`: 600 customers, 158 churned (26.3%). Features: tenure, fee,
average speed, outages, support calls, late payments, plan and payment mode. I did **not** use
customer_id, area or area_type (MFN policy: offers must not depend on where a customer lives) or
`final_bill_raised` (data leakage: the bill is raised after the customer leaves). Split: 450 training
and 150 test rows (40 churners), random_state=42. Missing speeds are filled with the training median
inside the pipeline only.

## 3. Results (150 test rows, printed by `python train.py`)

| Model | Accuracy | Precision | Recall | F1 | Confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 | [[110, 0], [40, 0]] |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 | [[105, 5], [25, 15]] |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 | [[78, 32], [16, 24]] |
| tree | 0.747 | 0.571 | 0.200 | 0.296 | [[104, 6], [32, 8]] |
| leakage run (not usable) | 0.993 | 1.000 | 0.975 | 0.987 | [[110, 0], [1, 39]] |

5-fold CV F1 of logistic_balanced on training rows: 0.527 ± 0.055. Accuracy alone is misleading: the
baseline gets 0.733 by saying "nobody leaves". logistic_balanced finds 24 of 40 leavers (logistic
finds 15). With a missed customer costing Rs 8,388 and a call Rs 50, its estimated test cost is
Rs 137,008 against Rs 210,700 for logistic and Rs 335,520 for doing nothing.

## 4. Fairness check
Rural and urban customers churn at about the same rate (26.5% and 26.8% in the test set), but recall
is 0.500 for Rural and 0.682 for Urban: the model finds only half of the rural leavers. Both groups are
also over-predicted (36.8% and 37.8%). area_type is not a feature, so a likely cause is that other
features (plan, speed, outages, payment mode) behave differently in rural blocks and act as proxies,
and the test groups are small (about 18 rural and 22 urban churners), so the gap is uncertain. MFN
should track recall by area every month, collect more rural data, test a rural-specific threshold, and
have a person review rural accounts the model scores low.

## 5. Limitations and safe use
Only 600 customers and one split; results will change on new data. The model gives a probability, not
a certainty. Use it only to rank customers for retention calls. It must **not** be used to cut service,
raise prices, refuse a customer, or treat people differently by where they live. Re-train regularly, and
never add columns that are only known after a customer has left.
