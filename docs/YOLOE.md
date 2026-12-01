# YOLOE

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
