# yolo-cli

Inference of YOLO26 and YOLOE ( other versions coming soon ): object detection with a fixed class list, YOLOE detection of classes you name at run time or with no prompt at all.
Models are ultralytics `.pt` checkpoints converted to GGUF: YOLO26 detect, and YOLOE in its text-prompt and prompt-free forms (see [YOLOE](#yoloe)).

## Checkpoints

The `.pt` checkpoints come from [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0). See the [YOLO26](https://docs.ultralytics.com/models/yolo26/) and [YOLOE](https://docs.ultralytics.com/models/yoloe/) docs for the model list. Ultralytics python package downloads a checkpoint by name the first time you load it (YOLOE-26 needs ultralytics 8.4.0 or later):

```sh
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"
```

## Convert

You can get the .gguf versions from my [Hugging Face page]()

Or convert them yourself it takes a few seconds.

```sh
python yolo/convert_yolo26.py yolo26n.pt yolo26n.gguf
```

The converter needs only numpy and gguf-py. It folds batchnorm into the convolutions and stores the graph in the GGUF as one string per layer, so the C++ side needs no graph parser.
Supported layers: convolutional (plain and depthwise), deconvolutional, maxpool, shortcut, route (with groups), upsample (nearest and bilinear), attention, and the `yolo26` detect head.
Segment, pose, obb, classify, semantic and depth heads are not supported.

Run the converters as plain `python yolo/convert_yolo26.py ...`, not with `python -I`, because they import `clip_text.py` from their own folder.

### Weight types

`--type f32|f16|q8_0` (default `f32`) sets the type of the dense convolution weights, which are almost all of the file. Biases, depthwise and transposed convolutions and the YOLOE vocab and prompt-free tensors stay f32. With `q8_0`, a kernel whose input size `k*k*c` is not a multiple of 32 also stays f32. `q8_0` kernels are stored as 2D `[k*k*c, n]` and run as im2col + `mul_mat`.

```sh
python yolo/convert_yolo26.py yolo26n.pt yolo26n-f16.gguf --type f16
python yolo/convert_yolo26.py yolo26n.pt yolo26n-q8_0.gguf --type q8_0
```

There is no separate quantize tool: convert again from the `.pt` checkpoint with the type you want.

| model | f32 | f16 | q8_0 |
|---|---|---|---|
| yolo26n | 9.7 MB | 4.9 MB | 2.8 MB |
| yoloe-26n-pf | 14.1 MB | 9.4 MB | 7.3 MB |

The type only changes size and a little accuracy: on CPU the speed is about the same as f32 for detection. `test_yolo.py --type f16|q8_0 --gguf-f32 <f32 dir>` checks a quantized set against the f32 models on the same backend.

## Run

```sh
./build/yolo/yolo-cli -m yolo26n.gguf -i image.jpg -o predictions.png -th 0.25 -t 4
```

`-m`, `-t`, `-dev`, `-ngl` and `--list-devices` come from llama.cpp's shared argument parser (including the `LLAMA_ARG_*` env vars), so they behave like in `llama-cli`; `-ngl auto` and `all` both offload every layer. `--help` also lists LLM options that this tool ignores.
The options specific to `yolo-cli` are `-i` (input image), `-o` (output image), `--show` (open the output image in the default viewer: `xdg-open`, `open` or `start`), `-th` (score threshold), `-r` (run the graph N times and report the best time), `--classes` and `--text-model` (YOLOE text prompts, see below).

Backends and offloading work like in `llama-cli`. Build with `-DGGML_CUDA=ON`, `-DGGML_VULKAN=ON` etc. and the first GPU is used by default, with the CPU running any op the GPU cannot.

```sh
./build/yolo/yolo-cli --list-devices
./build/yolo/yolo-cli -m yolo26n.gguf -i image.jpg -dev Vulkan0     # pick a device
./build/yolo/yolo-cli -m yolo26n.gguf -i image.jpg -ngl 40          # weights of the last 40 layers on the GPU
./build/yolo/yolo-cli -m yolo26n.gguf -i image.jpg -dev none        # CPU only
```

Detection models print `name: conf% [x1 y1 x2 y2]` per object and write the image with boxes drawn.

The image is padded to a square network input (640x640 for the detectors). ultralytics predicts single images with rectangular input by default (for example 640x480), which changes scores a little and can change labels of close calls. `yolo-cli` does not do that. To compare with ultralytics, run it with `rect=False`.

## YOLOE

A normal detector knows a fixed list of classes. YOLOE is open-vocabulary: it turns each region of the image into an embedding and compares it with embeddings of words, so it can look for classes it was never trained to output. How well that works depends on the word. Common nameable things work well, rare, abstract or fine-grained ones less so, and it is generally less accurate than a model trained on exactly those classes.

The words are embedded with a text encoder (MobileCLIP2-B). The two modes below differ in where the words come from.

| | Text prompt | Prompt-free |
|---|---|---|
| You give | the class names to look for | nothing |
| Model | `yoloe-26n-seg.pt` (no class list), or a checkpoint that already has a list (`yoloe-26n-test`) | `yoloe-26n-seg-pf.pt` |
| Labels you get | only your names | any of 4585 built-in names |
| Needs the text encoder | only to choose or change the classes | never |
| Good for | finding specific things | seeing what is there |
| Speed | same as a normal detector | about twice as slow, the vocabulary scoring dominates |

### Text prompt

The score of a region for a class is the dot product of its embedding with the class name's embedding. Because that is linear in the text embedding, it folds into one 1x1 convolution with one output channel per class. After the fold the model is an ordinary detect head, so nothing text-related runs per image. Changing the classes means folding again, which takes a few seconds.
The result is decoded like ultralytics does for YOLOE: the one-to-many branch with class-agnostic NMS at IoU 0.7, so one object gets one label.

You can choose the classes when you run, or fix them when you convert.

Choose when you run (`yolo-cli` runs the text encoder, no Python needed):

```sh
python yolo/convert_mobileclip.py mobileclip2_b.ts bpe_simple_vocab_16e6.txt.gz mobileclip2-b.gguf   # once, 255 MB
python yolo/convert_yolo26.py yoloe-26n-seg.pt yoloe-26n-seg.gguf                                   # once
./build/yolo/yolo-cli -m yoloe-26n-seg.gguf --text-model mobileclip2-b.gguf --classes "tree" -i yolo/data/dog.jpg -th 0.05 # -th to reduce score treshold
```

Fix at conversion time (numpy encoder in `clip_text.py`, no torch). This gives a model that runs without `--text-model`, for a class list that does not change:

```sh
python yolo/convert_yolo26.py yoloe-26n-seg.pt yoloe-mine.gguf --classes "tree,wheel," \
    --text-encoder mobileclip2_b.ts --bpe-vocab bpe_simple_vocab_16e6.txt.gz
./build/yolo/yolo-cli -m yoloe-mine.gguf -i image.jpg
```

Both approaches give the same kind of model. The difference is when the classes get folded in and what you need to have around.

┌──────────┬────────────────────┬────────────────────────┐
│          │ Runtime (--classes │    Conversion time     │
│          │   with yolo-cli)   │    (--classes with     │
│          │                    │   convert_yolo26.py)   │
├──────────┼────────────────────┼────────────────────────┤
│ Where    │                    │                        │
│ the      │ in C++, each time  │ once, in Python        │
│ folding  │ you run            │                        │
│ happens  │                    │                        │
├──────────┼────────────────────┼────────────────────────┤
│          │ one generic        │ one GGUF per class     │
│ GGUF     │ yoloe-26n-seg.gguf │ list, such as          │
│          │  for any class     │ yoloe-mine.gguf        │
│          │ list               │                        │
├──────────┼────────────────────┼────────────────────────┤
│ Needed   │ --text-model       │ nothing extra, because │
│ when you │ mobileclip2-b.gguf │  the classes are baked │
│  run     │  (255 MB)          │  in                    │
├──────────┼────────────────────┼────────────────────────┤
│ Needed   │ the text-encoder   │ mobileclip2_b.ts and   │
│ to       │ GGUF, converted    │ bpe_simple_vocab_16e6. │
│ convert  │ once               │ txt.gz, plus Python    │
│          │                    │ and numpy              │
├──────────┼────────────────────┼────────────────────────┤
│          │ change the flag,   │                        │
│ Changing │ then a few seconds │ re-convert             │
│  classes │  of folding per    │                        │
│          │ run                │                        │
├──────────┼────────────────────┼────────────────────────┤
│ Best for │ trying different   │ a fixed class list you │
│          │ classes            │  deploy                │
└──────────┴────────────────────┴────────────────────────┘


`mobileclip2_b.ts` is the TorchScript text encoder ultralytics uses for YOLOE-26. `bpe_simple_vocab_16e6.txt.gz` is the vocabulary file of [OpenAI CLIP](https://github.com/openai/CLIP)(`clip/bpe_simple_vocab_16e6.txt.gz` in its repository). Neither file is in this repository.
Class names are split on commas and can be phrases (`wall clock`). Case and extra spaces do not matter. The tokenizers treat non-ASCII bytes as letters and do not lower-case them, so unusual Unicode names can differ from CLIP.
`--classes` only works with a model converted from a checkpoint without a class list, and `--text-model` has to be the GGUF made by `convert_mobileclip.py`.

### Prompt-free

The model carries a vocabulary of 4585 names as weights. For each scale a small filter picks the promising locations, only those are scored against the whole vocabulary (so the cost follows the number of proposals, not the vocabulary size), and NMS removes duplicates. The labels are fine-grained and can be odd (`family car`, `courtyard`, `waste container`).

```sh
python yolo/convert_yolo26.py yoloe-26n-seg-pf.pt yoloe-26n-pf.gguf
./build/yolo/yolo-cli -m yoloe-26n-pf.gguf -i image.jpg -th 0.25
```

Not supported: visual prompts (classes given as example image regions) and the segmentation masks of the YOLOE models.

## Models

Each GGUF below was made with the convert command above from the matching checkpoint.

| GGUF | Checkpoint | Notes |
|---|---|---|
| `yolo26n` | `yolo26n.pt` | COCO 80 classes |
| `yolo26n-objv1` | `yolo26n-objv1-150.pt` | custom detector, 365 classes |
| `yoloe-26n-seg` | `yoloe-26n-seg.pt` | YOLOE text prompt, no class list: needs `--classes` and `--text-model` |
| `yoloe-26n-pf` | `yoloe-26n-seg-pf.pt` | YOLOE prompt-free, 4585 names |
| `yoloe-26n-test` | `yoloe-26n-test.pt` | YOLOE with a fixed class list (20 names) already folded in |

The dataset and training run behind `yolo26n-objv1`, and the class list of `yoloe-26n-test`, are not recorded.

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
