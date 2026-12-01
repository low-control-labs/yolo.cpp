# yolo.cpp

Inference of YOLO26 and YOLOE ( other versions coming soon ): object detection with a fixed class list, YOLOE detection of classes you name at run time or with no prompt at all.
Models are ultralytics `.pt` checkpoints converted to GGUF: YOLO26 detect, and YOLOE in its text-prompt and prompt-free forms (see [YOLOE](#yoloe)).

[![Video](https://img.youtube.com/vi/LdhYoXquvbY/0.jpg)](https://www.youtube.com/shorts/LdhYoXquvbY)

***Android app coming soon***

## Getting started


```
git clone --recursive https://github.com/low-control-labs/yolo.cpp.git
cd yolo.cpp
cmake -B build && cmake --build build
```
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

## YOLOE quick start

Text prompt (class names given at run time):

```sh
python yolo/convert_mobileclip.py mobileclip2_b.ts bpe_simple_vocab_16e6.txt.gz mobileclip2-b.gguf   # once, 255 MB
python yolo/convert_yolo26.py yoloe-26n-seg.pt yoloe-26n-seg.gguf                                   # once
./build/yolo/yolo-cli -m yoloe-26n-seg.gguf --text-model mobileclip2-b.gguf --classes "tree" -i yolo/data/dog.jpg -th 0.05
```

Prompt-free (no class names needed):

```sh
python yolo/convert_yolo26.py yoloe-26n-seg-pf.pt yoloe-26n-pf.gguf
./build/yolo/yolo-cli -m yoloe-26n-pf.gguf -i image.jpg -th 0.25
```

More: [YOLOE](docs/YOLOE.md), [Models](docs/MODELS.md), [Development](docs/DEVELOPMENT.md).

