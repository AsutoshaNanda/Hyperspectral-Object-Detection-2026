# Pseudo-labels for the self-training runs

A pseudo-label is a box that a model predicted, used as if it were a real label. These files hold only predicted boxes on the competition test images with a confidence of 0.5 or more. They hold no competition images and no real labels.

| File | Model that made the boxes | Boxes |
|---|---|---:|
| `teacher_combo_conf05.csv.gz` | Combo | 3,448 |
| `teacher_comboall_conf05.csv.gz` | combo_all (Combo, trained again on all labelled images) | 3,696 |

The runs `selftrain_v2` and `combo_st` use the `combo_all` file. [build_selftrain_data.py](../build_selftrain_data.py) reads it. The trained models are lost, so these files are necessary to repeat the 2 runs.

To use a file, unpack it: `gunzip -k teacher_comboall_conf05.csv.gz`
