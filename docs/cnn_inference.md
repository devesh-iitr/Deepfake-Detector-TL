# Day 4 • Per-face CNN baseline

Run from the project root in the Day 1 Python 3.12 environment with PyTorch 2.11.x, NumPy and OpenCV 4.x. Keep the Day 2 and Day 3 modules. The first detected face triggers a download of about 261 MiB to ~/.cache/deepfake-tl, outside the repository. The loader checks the published SHA-256 before loading. No API key is needed. Media processing stays on your computer.

~~~powershell
python -m unittest discover -s tests -p "test_cnn_classifier.py" -v
python -m experiments.day4 samples/sample.jpg --save
python -m experiments.day4 samples/clip.mp4 --video --count 8 --offline --save
~~~

Add --cpu if GPU memory is tight. Omit --offline if no checkpoint is cached. The optional JSON output in samples/day4 contains frame numbers, approximate times, detector boxes (x, y, width, height), labels and scores. Rerunning replaces the same output. Keep samples private. Do not commit checkpoints or media.

## Model and interpretation

Selim Seferbekov's DFDC EfficientNet-B7, exported by Tomas Gajarsky for Facetorch. The model card lists MIT for the checkpoint. The archive contains no weights, datasets or upstream project code.

- [Checkpoint and provenance](https://huggingface.co/tomas-gajarsky/facetorch-deepfake-efficientnet-b7/tree/4acc494f37eb63d7457166eff2acb45c5b04b9a6)
- [Label and preprocessing configuration](https://github.com/tomas-gajarsky/facetorch/blob/main/facetorch/configs/analyzer/predictor/deepfake/efficientnet_b7.yaml)
- [Model notices](https://huggingface.co/tomas-gajarsky/facetorch-deepfake-efficientnet-b7/blob/main/THIRD_PARTY_NOTICES.md)

Call CNNClassifier.predict(face.crop) on each Day 3 detection. The raw BGR array is converted once to RGB, scaled to 0–1 and resized to 380 by 380 using antialiased bilinear interpolation. ImageNet means and standard deviations are applied in RGB order. Never pass the already normalised 224px tensor. The exported graph runs one face at a time. The sigmoid of the single logit is the fake score. The real score is its complement. The project uses provisional fake scores at or above 0.70 for Fake and at or below 0.30 for Real. The middle band is Inconclusive. No detection gives no usable prediction. No identity tracking or video-level decision is made.

## Smoke test and limitations

A CPU check with PyTorch 2.11.0 used a two-frame MJPG clip made from Matplotlib's Grace Hopper sample and a padded crop of the top-left synthetic example in the [OpenRL DeepFakeFace illustration](https://huggingface.co/datasets/OpenRL/DeepFakeFace). The fake scores were 0.0090 and 0.0416 respectively. The second was a false negative.

An additional check split the illustration into 370px tiles starting at x = 12 + 378k for k from 0 through 5 and y = 12, 535 or 1056. The 19 detected boxes produced 16 Real, 2 Fake and 1 Inconclusive outputs. These are illustration crops with unknown per-face labels and compression, not a benchmark. The model missed all six top-row diffusion examples. Compare these failure cases with the second model. Use a held-out labelled dataset before choosing thresholds or reporting accuracy. Never use an individual score to establish authenticity.

## Optional labelled benchmark

Use consented or authorised single-face photographs. Put known authentic images in datasets/benchmark/real and manipulated images in datasets/benchmark/fake. Preserve the source dataset's split and document the source, sample counts and manipulation types. Keep training, validation and test identities and source videos separate. Byte-identical duplicates within the evaluation set are rejected. This does not establish identity independence.

Run python -m experiments.benchmark_day4 datasets/benchmark from the project root. Each run replaces samples/day4/benchmark.json. Archive results locally before repeating. The report includes SHA-256 identifiers for paired comparison. No labels are inferred from detector outputs.

Fake is the positive class. The confusion counts and F1 use decided single-face predictions only. Always report coverage alongside F1. The all-fake detection rate includes missed faces and abstentions in its denominator. Null means undefined. Latency includes preprocessing, device transfer and scoring of one detected crop after one warm-up, excluding detection, file loading and model setup. Reuse the same image set, crops and device for the ViT comparison. Tune only on validation data. Save the held-out test set for final evaluation.
