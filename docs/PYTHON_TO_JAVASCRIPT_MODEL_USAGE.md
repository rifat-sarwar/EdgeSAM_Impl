# EdgeSAM: Using the Python-Created ONNX Model in JavaScript

This document describes how the EdgeSAM models produced in Python (PyTorch → ONNX) are used in JavaScript with ONNX Runtime Web. It includes the exact model contract, preprocessing steps, and code snippets for browser-based inference.

---

## 1. Overview

EdgeSAM is split into two ONNX models:

| Model   | Role | Typical file name |
|--------|------|--------------------|
| Encoder | Embeds an image into a fixed-size feature tensor | `edge_sam_3x_encoder.onnx` |
| Decoder | Predicts masks from image embeddings + point/box prompts | `edge_sam_3x_decoder.onnx` |

The same ONNX files are used by:

- **Python**: `edge_sam.onnx.SamPredictorONNX` (see `edge_sam/onnx/predictor_onnx.py`)
- **JavaScript**: ONNX Runtime Web in `web_demo/js_demo/app.js` and `mobile_edgesam/`

To use the Python-created model in JavaScript, you must match the **input/output names**, **shapes**, and **preprocessing** used in Python.

---

## 2. How the Model Is Produced (Python Side)

The ONNX models are exported from the PyTorch EdgeSAM implementation. The Python predictor defines the contract that JavaScript must follow.

### 2.1 Encoder

- **Input**: A single image, preprocessed to shape `[1, 3, 1024, 1024]` (NCHW), `float32`.
- **Preprocessing** (must match in JS):
  1. Resize image so the **longest side** is 1024 (aspect ratio preserved).
  2. Convert to CHW (channel-first).
  3. Normalize: `(pixel - PIXEL_MEAN) / PIXEL_STD` per channel.
  4. Pad to 1024×1024 (bottom-right padding with zeros).

**Python reference** (`edge_sam/onnx/predictor_onnx.py`):

```python
# Constants
img_size = 1024
pixel_mean = np.array([123.675, 116.28, 103.53])   # RGB
pixel_std  = np.array([58.395, 57.12, 57.375])

# Preprocess: resize (longest side 1024), transpose to CHW, normalize, pad
input_image = self.transform.apply_image(image)  # resize
input_image = input_image.transpose(2, 0, 1)[None, :, :, :]  # HWC -> NCHW
input_image = self.preprocess(input_image).astype(np.float32)  # normalize + pad

# Run
outputs = self.encoder.run(None, {'image': input_image})
image_embeddings = outputs[0]
```

- **ONNX input name**: `image`
- **ONNX output**: first output → `image_embeddings` (name may vary; use `session.outputNames[0]` in JS).

### 2.2 Decoder

- **Inputs**:
  - `image_embeddings`: output from the encoder.
  - `point_coords`: `[1, N, 2]` float32 (x, y in the **resized** 1024-space).
  - `point_labels`: `[1, N]` float32 (1 = positive, 0 = negative). For a box, two points with labels `[2, 3]`.

- **Outputs** (order matters; names can be read from the model in JS):
  - First output: **scores** (one per mask).
  - Second output: **low_res_masks** (e.g. `[1, num_masks, 256, 256]`).

**Python reference**:

```python
# Point coords must be in the same resized space as the encoder input
point_coords = self.transform.apply_coords(point_coords, self.original_size)

outputs = self.decoder.run(None, {
    'image_embeddings': features,
    'point_coords': point_coords.astype(np.float32),
    'point_labels': point_labels.astype(np.float32)
})
scores, low_res_masks = outputs[0], outputs[1]
```

So in JavaScript you must:

1. Scale click/box coordinates from **original image space** to the **resized** (longest-side-1024) space before passing to the decoder.

---

## 3. Model Contract Summary

Use this as the single source of truth when implementing in JavaScript.

| Component | Name / Shape | Type | Notes |
|-----------|----------------|------|--------|
| Encoder input | `image` | `[1, 3, 1024, 1024]` | NCHW, float32, normalized & padded |
| Encoder output | (first output) | e.g. `[1, 256, 64, 64]` | Use `encoderSession.outputNames[0]` |
| Decoder input | `image_embeddings` | encoder output | — |
| Decoder input | `point_coords` | `[1, N, 2]` | float32, in resized (1024) space |
| Decoder input | `point_labels` | `[1, N]` | float32, 1=positive, 0=negative; box = [2,3] |
| Decoder output 1 | (scores) | `[1, num_masks]` | Pick best mask index |
| Decoder output 2 | (low_res_masks) | `[1, num_masks, H, W]` | e.g. 256×256; upsample to image size |

**Preprocessing constants** (must match Python):

```text
IMG_SIZE     = 1024
PIXEL_MEAN   = [123.675, 116.28, 103.53]   // R, G, B
PIXEL_STD    = [58.395, 57.12, 57.375]
```

---

## 4. Using the Model in JavaScript

### 4.1 Include ONNX Runtime Web

```html
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
```

Or use the same build as in `web_demo/js_demo` (e.g. local `ort.min.js`).

### 4.2 Constants (Match Python)

```javascript
const IMG_SIZE = 1024;
const PIXEL_MEAN = [123.675, 116.28, 103.53];
const PIXEL_STD = [58.395, 57.12, 57.375];
```

### 4.3 Load the Two ONNX Sessions

```javascript
// Prefer 'wasm' for broad compatibility (no GPU required)
const encoderSession = await ort.InferenceSession.create('/weights/edge_sam_3x_encoder.onnx', {
    executionProviders: ['wasm'],
});
const decoderSession = await ort.InferenceSession.create('/weights/edge_sam_3x_decoder.onnx', {
    executionProviders: ['wasm'],
});
```

Adjust paths to where you serve the `.onnx` files (e.g. `/weights/` or `./models/`).

### 4.4 Image Preprocessing and Encoder Run

Resize so the longest side is 1024, then normalize and pad to 1024×1024, NCHW, float32:

```javascript
async function runEncoder(img) {
    const s = IMG_SIZE / Math.max(img.naturalWidth, img.naturalHeight);
    const inputWidth = Math.round(img.naturalWidth * s);
    const inputHeight = Math.round(img.naturalHeight * s);

    const offCanvas = document.createElement('canvas');
    offCanvas.width = inputWidth;
    offCanvas.height = inputHeight;
    const offCtx = offCanvas.getContext('2d');
    offCtx.drawImage(img, 0, 0, inputWidth, inputHeight);
    const imageData = offCtx.getImageData(0, 0, inputWidth, inputHeight);
    const pixels = imageData.data; // RGBA

    const inputTensor = new Float32Array(1 * 3 * IMG_SIZE * IMG_SIZE);
    for (let y = 0; y < inputHeight; y++) {
        for (let x = 0; x < inputWidth; x++) {
            const srcIdx = (y * inputWidth + x) * 4;
            const r = pixels[srcIdx];
            const g = pixels[srcIdx + 1];
            const b = pixels[srcIdx + 2];
            const dstBase = y * IMG_SIZE + x;
            inputTensor[0 * IMG_SIZE * IMG_SIZE + dstBase] = (r - PIXEL_MEAN[0]) / PIXEL_STD[0];
            inputTensor[1 * IMG_SIZE * IMG_SIZE + dstBase] = (g - PIXEL_MEAN[1]) / PIXEL_STD[1];
            inputTensor[2 * IMG_SIZE * IMG_SIZE + dstBase] = (b - PIXEL_MEAN[2]) / PIXEL_STD[2];
        }
    }

    const feeds = {
        image: new ort.Tensor('float32', inputTensor, [1, 3, IMG_SIZE, IMG_SIZE]),
    };
    const results = await encoderSession.run(feeds);
    const outputName = encoderSession.outputNames[0];
    const imageEmbeddings = results[outputName];
    return { imageEmbeddings, inputWidth, inputHeight };
}
```

Store `inputWidth` and `inputHeight`; you need them to scale coordinates and to post-process the mask.

### 4.5 Coordinate Transform (Original Image → Resized 1024 Space)

Decoder expects point/box coordinates in the **resized** image space (same as encoder input), not in original pixel coordinates:

```javascript
function transformCoords(coords, origWidth, origHeight) {
    const s = IMG_SIZE / Math.max(origWidth, origHeight);
    return coords.map(c => ({
        x: c.x * s,
        y: c.y * s,
    }));
}
```

### 4.6 Decoder: Point Prompts

```javascript
async function runDecoderPoints(decoderSession, imageEmbeddings, coordList, labelList, origWidth, origHeight) {
    const transformed = transformCoords(coordList, origWidth, origHeight);
    const n = coordList.length;

    const coordsFlat = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
        coordsFlat[i * 2] = transformed[i].x;
        coordsFlat[i * 2 + 1] = transformed[i].y;
    }
    const labelsFlat = new Float32Array(n);
    for (let i = 0; i < n; i++) labelsFlat[i] = labelList[i];

    const feeds = {
        image_embeddings: imageEmbeddings,
        point_coords: new ort.Tensor('float32', coordsFlat, [1, n, 2]),
        point_labels: new ort.Tensor('float32', labelsFlat, [1, n]),
    };
    const results = await decoderSession.run(feeds);

    const scoresName = decoderSession.outputNames[0];
    const masksName = decoderSession.outputNames[1];
    const scores = results[scoresName];
    const lowResMasks = results[masksName];

    // Best mask by score
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < scores.dims[1]; i++) {
        if (scores.data[i] > bestScore) {
            bestScore = scores.data[i];
            bestIdx = i;
        }
    }
    return { lowResMasks, bestIdx };
}
```

### 4.7 Decoder: Box Prompt

A box is represented as two points with labels `2` and `3`:

```javascript
async function runDecoderBox(decoderSession, imageEmbeddings, boxList, origWidth, origHeight) {
    const transformed = transformCoords(boxList, origWidth, origHeight);
    const x1 = Math.min(transformed[0].x, transformed[1].x);
    const y1 = Math.min(transformed[0].y, transformed[1].y);
    const x2 = Math.max(transformed[0].x, transformed[1].x);
    const y2 = Math.max(transformed[0].y, transformed[1].y);

    const coordsFlat = new Float32Array([x1, y1, x2, y2]);
    const labelsFlat = new Float32Array([2, 3]);

    const feeds = {
        image_embeddings: imageEmbeddings,
        point_coords: new ort.Tensor('float32', coordsFlat, [1, 2, 2]),
        point_labels: new ort.Tensor('float32', labelsFlat, [1, 2]),
    };
    const results = await decoderSession.run(feeds);
    const masksName = decoderSession.outputNames[1];
    const lowResMasks = results[masksName];
    return { lowResMasks, bestIdx: 0 };
}
```

### 4.8 Mask Post-Processing (Low-Res → Original Resolution)

The decoder returns low-resolution masks (e.g. 256×256). Resize to encoder input size, then crop to the actual resized image area, then resize to original image size:

```javascript
function postprocessMask(lowResMasks, maskIdx, inputWidth, inputHeight, origWidth, origHeight) {
    const dims = lowResMasks.dims;
    const maskH = dims[2];
    const maskW = dims[3];
    const maskSize = maskH * maskW;
    const data = lowResMasks.data;
    const offset = maskIdx * maskSize;

    const rawMask = new Float32Array(maskSize);
    for (let i = 0; i < maskSize; i++) rawMask[i] = data[offset + i];

    const mask1024 = bilinearResize(rawMask, maskW, maskH, IMG_SIZE, IMG_SIZE);
    const cropped = new Float32Array(inputWidth * inputHeight);
    for (let y = 0; y < inputHeight; y++) {
        for (let x = 0; x < inputWidth; x++) {
            cropped[y * inputWidth + x] = mask1024[y * IMG_SIZE + x];
        }
    }
    return bilinearResize(cropped, inputWidth, inputHeight, origWidth, origHeight);
}

function bilinearResize(src, srcW, srcH, dstW, dstH) {
    const dst = new Float32Array(dstW * dstH);
    const xRatio = srcW / dstW;
    const yRatio = srcH / dstH;
    for (let j = 0; j < dstH; j++) {
        for (let i = 0; i < dstW; i++) {
            const srcX = i * xRatio;
            const srcY = j * yRatio;
            const x0 = Math.floor(srcX);
            const y0 = Math.floor(srcY);
            const x1 = Math.min(x0 + 1, srcW - 1);
            const y1 = Math.min(y0 + 1, srcH - 1);
            const fx = srcX - x0;
            const fy = srcY - y0;
            const a = src[y0 * srcW + x0];
            const b = src[y0 * srcW + x1];
            const c = src[y1 * srcW + x0];
            const d = src[y1 * srcW + x1];
            dst[j * dstW + i] = a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy;
        }
    }
    return dst;
}
```

Use a threshold (e.g. `0.0`) on the final mask to get a binary mask if needed, consistent with Python’s `mask_threshold`.

---

## 5. End-to-End Flow in JavaScript

1. **Load** encoder and decoder ONNX sessions (Section 4.3).
2. **On image load**: run encoder with preprocessed image (Section 4.4); keep `imageEmbeddings`, `inputWidth`, `inputHeight`, and original width/height.
3. **On user click (point) or box**:  
   - Convert click/box to original-image coordinates, then to resized coordinates with `transformCoords`.  
   - Run decoder (point or box, Section 4.6 or 4.7).  
   - Post-process the chosen mask with `postprocessMask` (Section 4.8).  
   - Display or export the mask at original resolution.

This matches how the Python-created ONNX model is used in the reference implementation (`edge_sam/onnx/predictor_onnx.py`) and in the existing JS demos (`web_demo/js_demo/app.js`, `mobile_edgesam/`).

---

## 6. Inspecting the ONNX Models (Optional)

To confirm input/output names and shapes for your exact `.onnx` files:

```python
import onnxruntime as ort

def inspect_model(path):
    session = ort.InferenceSession(path)
    print("Inputs:", [i.name for i in session.get_inputs()])
    print("Outputs:", [o.name for o in session.get_outputs()])
    for i in session.get_inputs():
        print(f"  {i.name}: {i.shape}")
    for o in session.get_outputs():
        print(f"  {o.name}: {o.shape}")

inspect_model("models/edge_sam_3x_encoder.onnx")
inspect_model("models/edge_sam_3x_decoder.onnx")
```

The script `mobile_edgesam/inspect_models_ort.py` does this for the encoder and decoder used in this project.
