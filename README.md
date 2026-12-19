# ECG Heartbeat Anomaly Detection (GAF + CNN)

Classifies MIT-BIH heartbeats as normal or anomalous by converting each beat
into a Gramian Angular Field (GAF) image and training a small 2D CNN.

## Evaluation protocol
- Data: MIT-BIH Arrhythmia Database (PhysioNet), 180-sample beats -> 64x64 GAF images
- Split: inter-patient (DS1 / DS2 from de Chazal et al.). Train and validation use DS1
  records, the test set uses DS2 records, so the model is tested on unseen patients.
- An automatic check fails the script if any record appears in two splits.
- Test set: 1,000 normal + 1,000 anomalous beats (balanced by sampling).
- Results are the mean over 5 random seeds, cutoff 0.5.

## Results (unseen patients)
| Metric | Mean ± std |
|---|---|
| Accuracy | 0.652 ± 0.017 |
| Macro F1 | 0.631 ± 0.026 |
| Anomaly recall | 0.429 ± 0.077 |
| Anomaly precision | 0.795 ± 0.076 |

Will improve it by applying suitable techniques.

## Notes and limitations
- An earlier version used a random per-beat split and reported about 93% accuracy.
  That number was inflated because beats from the same patients appeared in both
  training and validation. It was replaced by the inter-patient evaluation above.
- Anomaly recall is low and varies between runs. This is a prototype, not a
  diagnostic tool.
- "Anomaly" combines many beat types (e.g. V, A, L, R), which look different across patients.

## Run
pip install -r requirements.txt
python train_eval.py
