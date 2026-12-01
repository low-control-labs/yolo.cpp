# Models


Each GGUF below was made with the convert command above from the matching checkpoint.

| GGUF | Checkpoint | Notes |
|---|---|---|
| `yolo26n` | `yolo26n.pt` | COCO 80 classes |
| `yolo26n-objv1` | `yolo26n-objv1-150.pt` | custom detector, 365 classes |
| `yoloe-26n-seg` | `yoloe-26n-seg.pt` | YOLOE text prompt, no class list: needs `--classes` and `--text-model` |
| `yoloe-26n-pf` | `yoloe-26n-seg-pf.pt` | YOLOE prompt-free, 4585 names |
| `yoloe-26n-test` | `yoloe-26n-test.pt` | YOLOE with a fixed class list (20 names) already folded in |

The dataset and training run behind `yolo26n-objv1`, and the class list of `yoloe-26n-test`, are not recorded.

## Comparing with ultralytics

The image is padded to a square network input (640x640 for the detectors). ultralytics predicts single images with rectangular input by default (for example 640x480), which changes scores a little and can change labels of close calls. `yolo-cli` does not do that. To compare with ultralytics, run it with `rect=False`.
