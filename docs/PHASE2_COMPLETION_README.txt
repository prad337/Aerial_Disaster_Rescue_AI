PHASE 2 COMPLETION PACKAGE

Verified-only split was regenerated using only overlap_pairs rows marked geometry=verified_same_scene. A connected component remains in validation only when every image in that component was originally validation; any component containing an original training image is assigned to training. Filename-neighbour candidates that failed geometric verification are not used.

                images  persons  small_boxes
verified_split                              
train              713     2146          122
val                166      432           34

Components: 840
Mixed train/val components moved to train: 10

Files: verified_only_train.txt, verified_only_val.txt, phase2_finish_model_agreement.py

Run on the project PC from the activated .venv_win and project root: python phase2_finish_model_agreement.py
The script runs best.pt one image at a time at 1280 to avoid the previous all-images CUDA OOM. It writes per-image metrics and a summary under audit_outputs/phase2_model_agreement. Unmatched detections are candidate missing annotations, not proof.
