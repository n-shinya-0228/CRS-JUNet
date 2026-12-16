# E-PN.1e: home PointNet-only x lab Paper9

**Reference.** Placement, polar grid, new-class donor extractor and the two
paper configs are from lab Git `e5eb84d29ace8784192575f5a455e0b3bbef81d1`.
The user confirmed budget 24 and the per-class counts from the formal lab
startup log. The lab's runtime YAML and epoch history were not available.

| Condition | Home Basic5 | Home Paper9 |
|---|---|---|
| Target learning IDs | 2,3,4,5,6 | 2,3,4,5,6,7,8,18,19 |
| CP trigger / maximum | 0.5 / 3 per scan | same |
| Donor | balanced class then donor | uniform among nine then uniform donor |
| XY proposal | uniformly sampled disk area within range margins | observed eligible BEV background cell, distance and FOV constrained |
| Pose | random yaw, local low-Z + 0.03 m | random yaw, local low-Z; sign retains source clearance |
| Overlap/visibility | no filtering, append whole donor | reject or retain unprotected BEV cells; no depth-buffer or 3-D box collision |
| Retry limit | 10 poses per selected object | 24 candidates per scan, up to 3 poses per donor; 8 s timeout raises |
| Segmentation input | frozen PointNet16 + observation mask | same, regenerated from the complete modified cloud |

Rider donors are whole single-class instances or isolated semantic clusters
when there is no instance ID; poles/sign panels are geometry-filtered
semantic clusters every tenth frame. Source indices, original labels, scan,
sequence, instance, hash and selection method are recorded in the manifests.
No sequence 08 or test donor. The existing database is read-only.

**Home recipe.** Same 28,869,002-parameter model, fixed alpha 1, BS2, seed 0,
dropout 0.3, AdamW (WD 0.005), BF16/GradScaler, clipping 5 and EMA 0.99 as
Basic5. Epoch-end scheduler step after training and before validation:
linear warmup 0.0002 to 0.002 (5 epochs), cosine to 0.00001 (65).
Loss, auxiliary decay, class weights and denoising augmentation are inherited;
paste-region weight 0. Overall validation mIoU drives the original early stop
(patience 12, delta 0.001, min epoch 30). No E.1f settings.
The inherited startup message about CP probability 0 describes the cached
dataset path: train uses the separate raw policy, validation stays OFF.

**Audit.** See `logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_bs2_preflight/`:
`calibration.json` (train-only replay), `smoke/smoke.json` (aligned grid,
actual pasted classes, gradients, initial/encoder hashes, memory), and
`reference_comparison.md`. Smoke checkpoint weights are never reused.

**Output.** The formal directory is
`logs/SJNet3_C2_PNOnly_RawCP_Paper3_9Class_bs2/`.
Each completed training epoch adds CP statistics and per-donor usage.
Validation uses all 4,071 sequence-08 scans, EMA, and the existing height
correction. Four checkpoints: latest/raw, best_val/EMA, best_small/EMA,
best_cp9/EMA. The two additional criteria do not affect early stopping.
At normal completion `comparison.md` reports all 19 classes at overall-best
and separately small-best epochs, plus the four added-class deltas.
Use `report_pnonly_paper9.py --lab-history PATH --output NEW_PATH` if the
complete lab history becomes available. Do not interpret Basic5 vs Paper9
as a class-count-only ablation.
