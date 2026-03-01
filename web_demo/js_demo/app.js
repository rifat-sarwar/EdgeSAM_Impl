/* ═══════════════════════════════════════════════════
   SnapSell JS Demo — EdgeSAM in the Browser
   Uses ONNX Runtime Web for client-side inference.
   ═══════════════════════════════════════════════════ */

// ── Constants ──────────────────────────────────────
const IMG_SIZE = 1024;
const PIXEL_MEAN = [123.675, 116.28, 103.53];
const PIXEL_STD = [58.395, 57.12, 57.375];
const MASK_THRESHOLD = 0.0;
const MASK_COLOR = [30, 144, 255, 153]; // blue, 60% opacity
const CONTOUR_COLOR = [0, 0, 255, 230];
const POSITIVE_COLOR = '#61d936';
const NEGATIVE_COLOR = '#ed220d';
const POINT_RADIUS = 6;

// ── State ──────────────────────────────────────────
let encoderSession = null;
let decoderSession = null;
let imageEmbeddings = null;

let originalImage = null;       // HTMLImageElement
let displayWidth = 0;           // displayed size on canvas
let displayHeight = 0;
let inputWidth = 0;             // resized-to-1024 dim
let inputHeight = 0;
let origWidth = 0;              // raw image dims
let origHeight = 0;
let scale = 1;                  // orig → display scale

let mode = 'point';             // 'point' | 'box'
let pointType = 'positive';     // 'positive' | 'negative'
let coordList = [];             // [{x, y}]
let labelList = [];             // [1 | 0]
let boxList = [];               // [{x, y}]

let currentMask = null;         // Float32Array, shape [origH, origW] after postprocess

// ── DOM Elements ───────────────────────────────────
const canvas = document.getElementById('mainCanvas');
const ctx = canvas.getContext('2d');
const uploadZone = document.getElementById('uploadZone');
const canvasContainer = document.getElementById('canvasContainer');
const canvasSpinner = document.getElementById('canvasSpinner');
const fileInput = document.getElementById('fileInput');
const statusOverlay = document.getElementById('statusOverlay');
const statusText = document.getElementById('statusText');
const progressFill = document.getElementById('progressFill');
const modelStatusBar = document.getElementById('modelStatusBar');
const modelStatusIcon = document.getElementById('modelStatusIcon');
const modelStatusText = document.getElementById('modelStatusText');
const inferenceInfo = document.getElementById('inferenceInfo');
const inferenceTime = document.getElementById('inferenceTime');
const btnDownload = document.getElementById('btnDownload');

// ── Initialize ─────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);

async function init() {
    setupUploadHandlers();
    setupCanvasHandlers();
    await loadModels();
}

// ══════════════════════════════════════════════════
//  MODEL LOADING
// ══════════════════════════════════════════════════

async function loadModels() {
    statusOverlay.classList.remove('hidden');
    try {
        // Use WASM backend (works everywhere)
        ort.env.wasm.numThreads = navigator.hardwareConcurrency || 4;

        statusText.textContent = 'Loading encoder model (~22 MB)...';
        progressFill.style.width = '20%';

        const encoderPath = '/weights/edge_sam_3x_encoder.onnx';
        encoderSession = await ort.InferenceSession.create(encoderPath, {
            executionProviders: ['wasm'],
        });

        statusText.textContent = 'Loading decoder model (~16 MB)...';
        progressFill.style.width = '70%';

        const decoderPath = '/weights/edge_sam_3x_decoder.onnx';
        decoderSession = await ort.InferenceSession.create(decoderPath, {
            executionProviders: ['wasm'],
        });

        progressFill.style.width = '100%';
        statusText.textContent = 'Models loaded!';

        setTimeout(() => {
            statusOverlay.classList.add('hidden');
        }, 500);

        setModelStatus('ready', '✅', 'EdgeSAM models loaded — ready to segment!');
    } catch (err) {
        console.error('Model loading failed:', err);
        statusText.textContent = 'Failed to load models. See console.';
        setModelStatus('error', '❌', 'Failed to load models: ' + err.message);
    }
}

function setModelStatus(cls, icon, text) {
    modelStatusBar.className = 'model-status ' + cls;
    modelStatusIcon.textContent = icon;
    modelStatusText.textContent = text;
}

// ══════════════════════════════════════════════════
//  IMAGE UPLOAD
// ══════════════════════════════════════════════════

function setupUploadHandlers() {
    fileInput.addEventListener('change', handleFileSelect);

    // Drag-and-drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });
    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });
    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            loadImage(e.dataTransfer.files[0]);
        }
    });
    uploadZone.addEventListener('click', (e) => {
        // Don't trigger if user clicked the button inside
        if (e.target.tagName !== 'BUTTON') {
            fileInput.click();
        }
    });
}

function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        loadImage(e.target.files[0]);
    }
}

async function loadImage(file) {
    if (!encoderSession) {
        alert('Models are still loading. Please wait.');
        return;
    }

    const img = new Image();
    img.onload = async () => {
        originalImage = img;
        origWidth = img.naturalWidth;
        origHeight = img.naturalHeight;

        // Show canvas, hide upload zone
        uploadZone.classList.add('hidden');
        canvasContainer.classList.remove('hidden');

        // Reset prompts
        coordList = [];
        labelList = [];
        boxList = [];
        currentMask = null;

        drawImageOnCanvas();

        // Run encoder
        canvasSpinner.classList.remove('hidden');
        try {
            const t0 = performance.now();
            await runEncoder(img);
            const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
            showInferenceInfo(`Encoder: ${elapsed}s`);
        } catch (err) {
            console.error('Encoder failed:', err);
            alert('Encoder inference failed. See console.');
        }
        canvasSpinner.classList.add('hidden');
    };
    img.src = URL.createObjectURL(file);
}

function drawImageOnCanvas() {
    // Fit image to canvas container
    const maxW = canvasContainer.clientWidth - 4;
    const maxH = window.innerHeight * 0.7;
    const imgAspect = origWidth / origHeight;

    if (origWidth / maxW > origHeight / maxH) {
        displayWidth = Math.min(origWidth, maxW);
        displayHeight = displayWidth / imgAspect;
    } else {
        displayHeight = Math.min(origHeight, maxH);
        displayWidth = displayHeight * imgAspect;
    }

    displayWidth = Math.round(displayWidth);
    displayHeight = Math.round(displayHeight);

    canvas.width = displayWidth;
    canvas.height = displayHeight;
    ctx.drawImage(originalImage, 0, 0, displayWidth, displayHeight);

    scale = displayWidth / origWidth;
}

// ══════════════════════════════════════════════════
//  IMAGE PREPROCESSING & ENCODER
// ══════════════════════════════════════════════════

async function runEncoder(img) {
    // 1. Resize so longest side = 1024
    const s = IMG_SIZE / Math.max(img.naturalWidth, img.naturalHeight);
    inputWidth = Math.round(img.naturalWidth * s);
    inputHeight = Math.round(img.naturalHeight * s);

    // Draw to offscreen canvas to get pixel data
    const offCanvas = document.createElement('canvas');
    offCanvas.width = inputWidth;
    offCanvas.height = inputHeight;
    const offCtx = offCanvas.getContext('2d');
    offCtx.drawImage(img, 0, 0, inputWidth, inputHeight);
    const imageData = offCtx.getImageData(0, 0, inputWidth, inputHeight);
    const pixels = imageData.data; // RGBA flat array

    // 2. Convert to CHW float32, normalize, pad to 1024x1024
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
    // Padded regions remain 0 (already initialized)

    // 3. Run encoder
    const feeds = {
        'image': new ort.Tensor('float32', inputTensor, [1, 3, IMG_SIZE, IMG_SIZE])
    };
    const results = await encoderSession.run(feeds);

    // The encoder output name — get first output
    const outputName = encoderSession.outputNames[0];
    imageEmbeddings = results[outputName];

    console.log('Encoder done. Embedding shape:', imageEmbeddings.dims);
}

// ══════════════════════════════════════════════════
//  CANVAS INTERACTION
// ══════════════════════════════════════════════════

function setupCanvasHandlers() {
    canvas.addEventListener('click', handleCanvasClick);
}

async function handleCanvasClick(e) {
    if (!imageEmbeddings) return;

    const rect = canvas.getBoundingClientRect();
    // Click coords in display space
    const dispX = e.clientX - rect.left;
    const dispY = e.clientY - rect.top;

    // Convert to original image coordinates
    const origX = dispX / scale;
    const origY = dispY / scale;

    if (mode === 'point') {
        await handlePointClick(origX, origY, dispX, dispY);
    } else {
        await handleBoxClick(origX, origY, dispX, dispY);
    }
}

async function handlePointClick(origX, origY, dispX, dispY) {
    const label = pointType === 'positive' ? 1 : 0;
    coordList.push({ x: origX, y: origY });
    labelList.push(label);

    // Draw point marker
    redrawCanvas();
    drawAllPoints();

    // Run decoder
    const t0 = performance.now();
    await runDecoderPoints();
    const elapsed = Math.round(performance.now() - t0);
    showInferenceInfo(`Decoder: ${elapsed}ms`);

    // Redraw with mask
    redrawCanvas();
    if (currentMask) drawMaskOverlay();
    drawAllPoints();

    btnDownload.disabled = false;
}

async function handleBoxClick(origX, origY, dispX, dispY) {
    if (boxList.length === 0) {
        boxList.push({ x: origX, y: origY });
        redrawCanvas();
        drawBoxPoints();
    } else if (boxList.length === 1) {
        boxList.push({ x: origX, y: origY });

        redrawCanvas();
        drawBoxPoints();
        drawBoxRect();

        // Run decoder with box
        const t0 = performance.now();
        await runDecoderBox();
        const elapsed = Math.round(performance.now() - t0);
        showInferenceInfo(`Decoder: ${elapsed}ms`);

        redrawCanvas();
        if (currentMask) drawMaskOverlay();
        drawBoxPoints();
        drawBoxRect();

        btnDownload.disabled = false;
    } else {
        // Reset box, start new
        boxList = [{ x: origX, y: origY }];
        currentMask = null;
        redrawCanvas();
        drawBoxPoints();
    }
}

// ══════════════════════════════════════════════════
//  DECODER INFERENCE
// ══════════════════════════════════════════════════

function transformCoords(coords) {
    // Scale from original image coords to the 1024-resized input space
    const s = IMG_SIZE / Math.max(origWidth, origHeight);
    return coords.map(c => ({
        x: c.x * s,
        y: c.y * s
    }));
}

async function runDecoderPoints() {
    const n = coordList.length;
    const transformed = transformCoords(coordList);

    // point_coords: [1, N, 2]
    const coordsFlat = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
        coordsFlat[i * 2] = transformed[i].x;
        coordsFlat[i * 2 + 1] = transformed[i].y;
    }

    // point_labels: [1, N]
    const labelsFlat = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        labelsFlat[i] = labelList[i];
    }

    const feeds = {
        'image_embeddings': imageEmbeddings,
        'point_coords': new ort.Tensor('float32', coordsFlat, [1, n, 2]),
        'point_labels': new ort.Tensor('float32', labelsFlat, [1, n]),
    };

    const results = await decoderSession.run(feeds);

    // outputs: scores [1, M], low_res_masks [1, M, H, W]
    const scoresName = decoderSession.outputNames[0];
    const masksName = decoderSession.outputNames[1];

    const scores = results[scoresName];
    const lowResMasks = results[masksName];

    console.log('Decoder outputs:', scoresName, scores.dims, masksName, lowResMasks.dims);

    // Pick best mask by score
    const numMasks = scores.dims[1];
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < numMasks; i++) {
        if (scores.data[i] > bestScore) {
            bestScore = scores.data[i];
            bestIdx = i;
        }
    }

    console.log(`Best mask idx: ${bestIdx}, score: ${bestScore.toFixed(3)}`);

    // Extract the best mask and postprocess
    currentMask = postprocessMask(lowResMasks, bestIdx);
}

async function runDecoderBox() {
    // For box prompt, convert to point_coords with labels [2, 3]
    const transformed = transformCoords(boxList);

    // Ensure correct box order (min/max)
    const x1 = Math.min(transformed[0].x, transformed[1].x);
    const y1 = Math.min(transformed[0].y, transformed[1].y);
    const x2 = Math.max(transformed[0].x, transformed[1].x);
    const y2 = Math.max(transformed[0].y, transformed[1].y);

    const coordsFlat = new Float32Array([x1, y1, x2, y2]);
    const labelsFlat = new Float32Array([2, 3]);

    const feeds = {
        'image_embeddings': imageEmbeddings,
        'point_coords': new ort.Tensor('float32', coordsFlat, [1, 2, 2]),
        'point_labels': new ort.Tensor('float32', labelsFlat, [1, 2]),
    };

    const results = await decoderSession.run(feeds);

    const scoresName = decoderSession.outputNames[0];
    const masksName = decoderSession.outputNames[1];

    const scores = results[scoresName];
    const lowResMasks = results[masksName];

    // For box, just take first mask
    currentMask = postprocessMask(lowResMasks, 0);
}

// ══════════════════════════════════════════════════
//  MASK POSTPROCESSING
// ══════════════════════════════════════════════════

function postprocessMask(lowResMasks, maskIdx) {
    // lowResMasks shape: [1, numMasks, maskH, maskW]
    const dims = lowResMasks.dims;
    const maskH = dims[2];
    const maskW = dims[3];
    const maskSize = maskH * maskW;
    const data = lowResMasks.data;

    // Extract the specific mask
    const offset = maskIdx * maskSize;
    const rawMask = new Float32Array(maskSize);
    for (let i = 0; i < maskSize; i++) {
        rawMask[i] = data[offset + i];
    }

    // Step 1: Resize from maskW×maskH to 1024×1024
    const mask1024 = bilinearResize(rawMask, maskW, maskH, IMG_SIZE, IMG_SIZE);

    // Step 2: Crop to inputWidth × inputHeight
    const cropped = new Float32Array(inputWidth * inputHeight);
    for (let y = 0; y < inputHeight; y++) {
        for (let x = 0; x < inputWidth; x++) {
            cropped[y * inputWidth + x] = mask1024[y * IMG_SIZE + x];
        }
    }

    // Step 3: Resize to origWidth × origHeight
    const finalMask = bilinearResize(cropped, inputWidth, inputHeight, origWidth, origHeight);

    return finalMask;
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

            dst[j * dstW + i] = a * (1 - fx) * (1 - fy)
                + b * fx * (1 - fy)
                + c * (1 - fx) * fy
                + d * fx * fy;
        }
    }
    return dst;
}

// ══════════════════════════════════════════════════
//  CANVAS DRAWING
// ══════════════════════════════════════════════════

function redrawCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (originalImage) {
        ctx.drawImage(originalImage, 0, 0, displayWidth, displayHeight);
    }
}

function drawMaskOverlay() {
    if (!currentMask) return;

    // Create overlay image data at display resolution
    const imgData = ctx.createImageData(displayWidth, displayHeight);
    const pixels = imgData.data;

    for (let dy = 0; dy < displayHeight; dy++) {
        for (let dx = 0; dx < displayWidth; dx++) {
            // Map display coord to original image coord
            const ox = Math.floor(dx / scale);
            const oy = Math.floor(dy / scale);

            if (ox < origWidth && oy < origHeight) {
                const maskVal = currentMask[oy * origWidth + ox];
                if (maskVal > MASK_THRESHOLD) {
                    const idx = (dy * displayWidth + dx) * 4;
                    pixels[idx] = MASK_COLOR[0];
                    pixels[idx + 1] = MASK_COLOR[1];
                    pixels[idx + 2] = MASK_COLOR[2];
                    pixels[idx + 3] = MASK_COLOR[3];
                }
            }
        }
    }

    ctx.putImageData(imgData, 0, 0);

    // Redraw the original image underneath using compositing
    // Actually, let's overlay the mask on top of the image
    // We need to draw image first, then mask as semi-transparent overlay
    // Let's redo: draw image, then draw mask overlay
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(originalImage, 0, 0, displayWidth, displayHeight);

    // Draw mask as semi-transparent overlay
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = displayWidth;
    maskCanvas.height = displayHeight;
    const maskCtx = maskCanvas.getContext('2d');
    const maskImgData = maskCtx.createImageData(displayWidth, displayHeight);
    const maskPixels = maskImgData.data;

    for (let dy = 0; dy < displayHeight; dy++) {
        for (let dx = 0; dx < displayWidth; dx++) {
            const ox = Math.floor(dx / scale);
            const oy = Math.floor(dy / scale);
            if (ox < origWidth && oy < origHeight) {
                const maskVal = currentMask[oy * origWidth + ox];
                if (maskVal > MASK_THRESHOLD) {
                    const idx = (dy * displayWidth + dx) * 4;
                    maskPixels[idx] = MASK_COLOR[0];
                    maskPixels[idx + 1] = MASK_COLOR[1];
                    maskPixels[idx + 2] = MASK_COLOR[2];
                    maskPixels[idx + 3] = MASK_COLOR[3];
                }
            }
        }
    }
    maskCtx.putImageData(maskImgData, 0, 0);

    // Draw contours
    drawContours(maskCtx, maskImgData);

    // Composite onto main canvas
    ctx.drawImage(maskCanvas, 0, 0);
}

function drawContours(maskCtx, maskImgData) {
    // Simple edge detection: find pixels where mask transitions 0↔1
    const w = displayWidth;
    const h = displayHeight;
    const pixels = maskImgData.data;

    // Build binary mask from alpha channel
    const binary = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
        binary[i] = pixels[i * 4 + 3] > 0 ? 1 : 0;
    }

    // Find edge pixels
    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            const idx = y * w + x;
            if (binary[idx] === 1) {
                // Check if any neighbor is 0
                if (binary[idx - 1] === 0 || binary[idx + 1] === 0 ||
                    binary[idx - w] === 0 || binary[idx + w] === 0) {
                    // Draw contour pixel
                    const pIdx = idx * 4;
                    maskImgData.data[pIdx] = CONTOUR_COLOR[0];
                    maskImgData.data[pIdx + 1] = CONTOUR_COLOR[1];
                    maskImgData.data[pIdx + 2] = CONTOUR_COLOR[2];
                    maskImgData.data[pIdx + 3] = CONTOUR_COLOR[3];
                }
            }
        }
    }

    // Also thicken contours by 1 pixel
    const edges = [];
    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            const idx = y * w + x;
            if (binary[idx] === 1) {
                if (binary[idx - 1] === 0 || binary[idx + 1] === 0 ||
                    binary[idx - w] === 0 || binary[idx + w] === 0) {
                    edges.push({ x, y });
                }
            }
        }
    }

    // Draw thicker contour
    for (const e of edges) {
        for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
                const nx = e.x + dx;
                const ny = e.y + dy;
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                    const pIdx = (ny * w + nx) * 4;
                    maskImgData.data[pIdx] = CONTOUR_COLOR[0];
                    maskImgData.data[pIdx + 1] = CONTOUR_COLOR[1];
                    maskImgData.data[pIdx + 2] = CONTOUR_COLOR[2];
                    maskImgData.data[pIdx + 3] = CONTOUR_COLOR[3];
                }
            }
        }
    }

    maskCtx.putImageData(maskImgData, 0, 0);
}

function drawAllPoints() {
    for (let i = 0; i < coordList.length; i++) {
        const dx = coordList[i].x * scale;
        const dy = coordList[i].y * scale;
        const color = labelList[i] === 1 ? POSITIVE_COLOR : NEGATIVE_COLOR;
        drawPoint(dx, dy, color);
    }
}

function drawBoxPoints() {
    for (const p of boxList) {
        const dx = p.x * scale;
        const dy = p.y * scale;
        drawPoint(dx, dy, POSITIVE_COLOR);
    }
}

function drawBoxRect() {
    if (boxList.length === 2) {
        const x1 = Math.min(boxList[0].x, boxList[1].x) * scale;
        const y1 = Math.min(boxList[0].y, boxList[1].y) * scale;
        const x2 = Math.max(boxList[0].x, boxList[1].x) * scale;
        const y2 = Math.max(boxList[0].y, boxList[1].y) * scale;

        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 3;
        ctx.setLineDash([]);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
}

function drawPoint(x, y, color) {
    ctx.beginPath();
    ctx.arc(x, y, POINT_RADIUS, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 2;
    ctx.stroke();
}

// ══════════════════════════════════════════════════
//  UI CONTROLS
// ══════════════════════════════════════════════════

function setMode(newMode) {
    mode = newMode;
    document.getElementById('btnPointMode').classList.toggle('active', mode === 'point');
    document.getElementById('btnBoxMode').classList.toggle('active', mode === 'box');
    document.getElementById('pointControls').classList.toggle('hidden', mode !== 'point');
    document.getElementById('boxControls').classList.toggle('hidden', mode !== 'box');

    // Clear prompts when switching modes
    clearPrompts();
}

function setPointType(type) {
    pointType = type;
    document.getElementById('labelPositive').classList.toggle('selected', type === 'positive');
    document.getElementById('labelNegative').classList.toggle('selected', type === 'negative');
}

function clearPrompts() {
    coordList = [];
    labelList = [];
    boxList = [];
    currentMask = null;
    btnDownload.disabled = true;
    inferenceInfo.classList.add('hidden');
    redrawCanvas();
}

function resetAll() {
    coordList = [];
    labelList = [];
    boxList = [];
    currentMask = null;
    imageEmbeddings = null;
    originalImage = null;
    btnDownload.disabled = true;
    inferenceInfo.classList.add('hidden');

    canvasContainer.classList.add('hidden');
    uploadZone.classList.remove('hidden');
    fileInput.value = '';
}

function showInferenceInfo(text) {
    inferenceInfo.classList.remove('hidden');
    inferenceTime.textContent = text;
}

function downloadMask() {
    if (!currentMask || !originalImage) return;

    // Create a canvas with just the masked product on transparent background
    const dlCanvas = document.createElement('canvas');
    dlCanvas.width = origWidth;
    dlCanvas.height = origHeight;
    const dlCtx = dlCanvas.getContext('2d');

    // Draw original image
    dlCtx.drawImage(originalImage, 0, 0, origWidth, origHeight);

    // Get pixel data and apply mask as alpha
    const imgData = dlCtx.getImageData(0, 0, origWidth, origHeight);
    const pixels = imgData.data;

    for (let y = 0; y < origHeight; y++) {
        for (let x = 0; x < origWidth; x++) {
            const idx = (y * origWidth + x) * 4;
            const maskVal = currentMask[y * origWidth + x];
            if (maskVal <= MASK_THRESHOLD) {
                // Background — make transparent
                pixels[idx + 3] = 0;
            }
        }
    }

    dlCtx.putImageData(imgData, 0, 0);

    // Download
    const link = document.createElement('a');
    link.download = 'snapsell_product.png';
    link.href = dlCanvas.toDataURL('image/png');
    link.click();
}
