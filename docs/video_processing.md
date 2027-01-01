# Video sampling and face extraction

Run from the repository root with the Day 2 environment. Requires NumPy, PyTorch, OpenCV 4.x with its packaged frontal face cascade, and src/image_processor.py. No standalone weights are required.

~~~powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m experiments.day3 samples/sample.jpg
python -m experiments.day3 samples/clip.mp4 --video --count 16 --preview
~~~

Use --cpu to force CPU preprocessing. Preview is optional and writes annotated frames under samples/day3. Repeat runs with the same stem and index overwrite previews. Keep samples/ ignored and use media you have permission to process.

## Processing contract

* sample_video yields Frame(index, seconds, bgr). Indices start at zero. The sampler counts frames with grab(), then reopens the file to retrieve uniformly spaced frames. Both ends are included for at least two samples. A single sample uses the middle frame. Short clips yield each available frame at most once.
* The default limit of 3,600 frames bounds work for short videos. Two passes trade speed for independence from frame-count metadata. A decoder stopping early can look like end of file. Timestamps are estimates from nominal FPS and can drift for variable-rate video. Missing FPS returns None.
* FaceDetector.detect accepts uint8 BGR arrays. OpenCV's haarcascade_frontalface_default.xml proposes boxes (x, y, width, height) in the original frame. Crops use the longer dimension plus 15% on each side, with replicated borders where needed. No detections yield an empty list.
* FaceDetector.inputs feeds each crop to the existing Day 2 preprocess_image. The detector runs on CPU. PyTorch can transfer each resulting tensor to CUDA. A frame with no detection provides no evidence about authenticity. Face order is spatial and does not track identities across frames.
* Haar detection is a baseline. Check profile views, lighting, occlusion and small faces visually. The classifier's eventual crop and normalisation requirements may change these defaults.

## Verification

The video tests use a generated MJPG clip, missing and malformed inputs, and frame limits. Face tests exercise actual cascade loading and blank input, boundary padding and invalid inputs. The multiple-box unit test uses fixed detections to isolate crop and tensor handling. Inspect real previews separately before using classifier scores.
