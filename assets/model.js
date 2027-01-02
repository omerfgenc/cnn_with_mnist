// Inference with the exported weights from mnist_cnn_best.keras
export function prepareWeights(raw) {
  const prepared = {};
  for (const [key, layer] of Object.entries(raw)) {
    prepared[key] = {
      shape: layer.shape,
      W: new Float32Array(layer.W),
      b: new Float32Array(layer.b),
    };
  }
  return prepared;
}

function conv2dSameRelu(input, H, W_dim, Cin, layer) {
  const Cout = layer.shape[3];
  const weights = layer.W;
  const bias = layer.b;
  const out = new Float32Array(H * W_dim * Cout);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W_dim; x++) {
      const outBase = (y * W_dim + x) * Cout;
      for (let co = 0; co < Cout; co++) {
        out[outBase + co] = bias[co];
      }
      for (let ky = 0; ky < 3; ky++) {
        const iy = y + ky - 1;
        if (iy < 0 || iy >= H) continue;
        for (let kx = 0; kx < 3; kx++) {
          const ix = x + kx - 1;
          if (ix < 0 || ix >= W_dim) continue;
          const inBase = (iy * W_dim + ix) * Cin;
          const kBase = (ky * 3 + kx) * Cin * Cout;
          for (let ci = 0; ci < Cin; ci++) {
            const v = input[inBase + ci];
            if (v === 0) continue;
            const wBase = kBase + ci * Cout;
            for (let co = 0; co < Cout; co++) {
              out[outBase + co] += v * weights[wBase + co];
            }
          }
        }
      }
      for (let co = 0; co < Cout; co++) {
        if (out[outBase + co] < 0) out[outBase + co] = 0;
      }
    }
  }
  return out;
}

function maxPool2x2(input, H, W_dim, C) {
  const outH = H >> 1;
  const outW = W_dim >> 1;
  const out = new Float32Array(outH * outW * C);

  for (let y = 0; y < outH; y++) {
    const iy = y * 2;
    for (let x = 0; x < outW; x++) {
      const ix = x * 2;
      const outBase = (y * outW + x) * C;
      const i00 = (iy * W_dim + ix) * C;
      const i01 = (iy * W_dim + (ix + 1)) * C;
      const i10 = ((iy + 1) * W_dim + ix) * C;
      const i11 = ((iy + 1) * W_dim + (ix + 1)) * C;
      for (let c = 0; c < C; c++) {
        let m = input[i00 + c];
        if (input[i01 + c] > m) m = input[i01 + c];
        if (input[i10 + c] > m) m = input[i10 + c];
        if (input[i11 + c] > m) m = input[i11 + c];
        out[outBase + c] = m;
      }
    }
  }
  return out;
}

function denseLayer(vec, layer, applyRelu) {
  const [inDim, outDim] = layer.shape;
  const weights = layer.W;
  const bias = layer.b;
  const out = new Float32Array(outDim);
  for (let j = 0; j < outDim; j++) out[j] = bias[j];
  for (let i = 0; i < inDim; i++) {
    const v = vec[i];
    if (v === 0) continue;
    const wBase = i * outDim;
    for (let j = 0; j < outDim; j++) {
      out[j] += v * weights[wBase + j];
    }
  }
  if (applyRelu) {
    for (let j = 0; j < outDim; j++) {
      if (out[j] < 0) out[j] = 0;
    }
  }
  return out;
}

export function predict(input, staticWeights) {
  const c1 = conv2dSameRelu(input, 28, 28, 1, staticWeights.conv1);
  const c2 = conv2dSameRelu(c1, 28, 28, 32, staticWeights.conv2);
  const p1 = maxPool2x2(c2, 28, 28, 32);
  const c3 = conv2dSameRelu(p1, 14, 14, 32, staticWeights.conv3);
  const c4 = conv2dSameRelu(c3, 14, 14, 64, staticWeights.conv4);
  const p2 = maxPool2x2(c4, 14, 14, 64);
  const h1 = denseLayer(p2, staticWeights.dense1, true);
  const logits = denseLayer(h1, staticWeights.dense2, false);

  let maxVal = -Infinity;
  for (let i = 0; i < 10; i++) if (logits[i] > maxVal) maxVal = logits[i];
  const exps = new Float32Array(10);
  let sum = 0;
  for (let i = 0; i < 10; i++) {
    exps[i] = Math.exp(logits[i] - maxVal);
    sum += exps[i];
  }
  const probs = Array.from(exps, (e) => (e / sum) * 100);
  let bestDigit = 0;
  for (let i = 1; i < 10; i++) if (probs[i] > probs[bestDigit]) bestDigit = i;
  return { prediction: bestDigit, confidence: probs[bestDigit], probabilities: probs };
}
