# E-PN.1f: plan-matched home PointNet-only ablation

The authoritative conditions are the user's E.1f plan and clarification,
not an observed Hybrid E.1f run. Remote lab_desk HEAD was
`e5eb84d29ace8784192575f5a455e0b3bbef81d1` (E.1e). No E.1f runtime config,
command, checkpoint or results were available. The following lab paths/lines
refer to that Git revision, not a checkout of the lab branch.

| Condition | Source / decision |
|---|---|
| Linear warmup | Lab `lib/utils/pointnet_c2_recipe_e1.py:50-61`; home `lib/trainer/trainer_C2_PointNetOnly.py:68-79`. Multiplier 0.1 to 1.0; plan max 0.001 gives initial 0.0001. |
| Epoch timing | Lab `lib/trainer/trainer_PointNet_RawCopyPaste_E1.py:363-365`; home `lib/trainer/trainer_C2_PointNetOnly.py:385`. Step after training and before validation. Epoch 5 uses max LR. T_max=95, eta_min=0.00001, reached by the step AFTER epoch 99, not at its beginning. |
| Model dropout | Lab `lib/trainer/trainer_PointNet_RawCopyPaste_E1.py:135` passes drop=.3. Lab and home `lib/models/SJNet3_PointNet.py:97,211,251,518-521,553-556`. Eight encoder residual blocks and four decoder blocks, 0.3 before AND after. No new dropout or model parameter. |
| Input augmentation | Lab trainer above, lines 71-81, home `lib/utils/pnonly_rawcp.py:102-115`. Roll, probabilistic flip, then a 50% chance of dropping 10% of cells; retain labels (denoising). Home retains its existing extra RNG draw before roll to match the home E-PN.1e sequence. |
| Loss and auxiliary decay | Lab trainer lines 182-185; home `lib/trainer/trainer_C2_PointNetOnly.py:357-373,506`. Focal gamma 1 with class weights, Lovasz .50, boundary .20, paste .00. Aux2/4=.30/.15, linear factor (60-epoch)/10 from 50 to 60, zero thereafter; aux8 stays .10. No rescaling to 100 epochs. |
| Optimizer and precision | As in E-PN.1e: AdamW WD .005, BF16 autocast + GradScaler, clip 5, EMA .99, seed 0. Home update `lib/trainer/trainer_C2_PNOnly_Paper9.py:80-105`. Scratch only. |
| Data/model/CP | Same E-PN.1e 17ch and fixed alpha=1, train 19,130 / val 4,071. `lib/models/SJNet3_C2_PointNetOnly.py:38-52`; `lib/utils/raw_point_copy_paste_e1e.py:80-169`; `lib/utils/pnonly_rawcp.py:92-100`. No validation CP, train alters the raw scan before frozen PointNet regeneration. Geometry/visibility/independent RNG untouched. |
| Coverage | Observe the index actually drawn from the original donor list before rejection; count successes only from native placements. Per-class and all-class cumulative success coverage are percentages; overall uses unique objects / 15,215, not a mean of class percentages. |
| Checkpoints | Atomic latest at each completed epoch; resume discards work since that boundary. Pending best and reports can be re-exported from latest after interruption. Includes optimizer, scaler, scheduler, EMA, Python/NumPy/CPU/CUDA RNG, cumulative per-donor selections/successes and strict independent best criteria. |

Only max LR, cosine duration, training horizon and early stopping change
relative to home E-PN.1e. Coverage is observational. Do not attribute a result
to stronger dropout: the actual dropout configuration was already identical.
