# Development

## Files

- `convert_yolo26.py`: YOLO26 and YOLOE checkpoints to GGUF, including the batchnorm folding and the optional class folding.
- `convert_mobileclip.py`: the MobileCLIP2-B text encoder and the CLIP vocabulary to GGUF.
- `clip_text.py`: numpy tokenizer and text encoder, used by the converter to fold classes at conversion time.
- `yolo.cpp`: `main` and argument parsing. `yolo-gguf-loader.cpp` loads the GGUF, `yolo-graph-builder.cpp` builds the graph, `yolo-image.cpp` and `yolo-png-writer.cpp` handle images, `yolo-math.cpp` holds small number helpers. `clip-tokenizer.cpp` and `clip-text-encoder.cpp` are the C++ tokenizer and text encoder for YOLOE prompts.
- `26/`: the YOLO26 parts. `yolo26-detect.cpp` is the detect head and its output, `yolo26-class-folding.cpp` folds class embeddings into the class convs. `yolo26-depth.cpp` is kept for later and is not built.
- `test_yolo.py`, `eval_coco.py`, `bench_yolo.py`: test, mAP evaluation and benchmark. `data/` holds the test image, the expected output and the dataset description `coco8.json`. Dataset images are not in the repo, see below.

## Evaluate and benchmark

```sh
python yolo/eval_coco.py --yolo build/bin/yolo-cli --model yolo26n.gguf     # mAP on data/coco8.json
python yolo/bench_yolo.py --yolo build/bin/yolo-cli --gguf <dir> -t 4       # compute ms per model
```

`eval_coco.py` reads the detect output, which prints confidence as a whole percent, so detections that differ by less than 1% cannot be ranked.

### Dataset for `eval_coco.py`

The images are not in the repo. Fetch the 8-image COCO8 set (about 1 MB, the same one `yolo val` downloads) into `yolo/data/`:

```sh
cd yolo/data
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip
unzip coco8.zip && rm coco8.zip
```

This gives `yolo/data/coco8/images/{train,val}` and `labels/{train,val}`, which `data/coco8.json` points at, and which git ignores. Check the license in the unzipped `coco8/` folder before you redistribute it.

To use another dataset in the same layout (jpg images in `images/`, one `labels/<name>.txt` per image with `class cx cy w h` normalized, like ultralytics), copy `data/coco8.json`, set `path`, `images` and `names`, and pass it with `--data`. `path` is relative to the JSON file. The class names must be in label-id order, and the model must use the same class list. `eval_coco.py` does not work for models with other class lists, such as `yolo26n-objv1`.
`bench_yolo.py` needs the four GGUFs named as in the test below. It reports the compute time of the graph only, not preprocessing or decoding.

## Test

```sh
python yolo/test_yolo.py --yolo build/bin/yolo-cli --gguf <dir>
```

`<dir>` has to contain `yolo26n.gguf`, `yolo26n-objv1.gguf`, `yoloe-26n-pf.gguf`, and `yoloe-26n-test.gguf`, with exactly these names.
The test runs `data/dog.jpg` through each model and compares with `data/expected.json`. `--update` rewrites that file from the current build, so use it only after checking the new output.
