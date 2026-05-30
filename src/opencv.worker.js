const OPENCV_URL = "https://docs.opencv.org/4.10.0/opencv.js";
const USE_REMOTE_OPENCV = false;
let cvReadyPromise;

function loadOpenCv() {
  if (cvReadyPromise) return cvReadyPromise;
  cvReadyPromise = new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error("OpenCV.js load timeout")), 12000);
    self.Module = {
      onRuntimeInitialized() {
        clearTimeout(timeout);
        resolve(self.cv);
      }
    };
    try {
      importScripts(OPENCV_URL);
    } catch (error) {
      reject(error);
    }
  });
  return cvReadyPromise;
}

async function hasOpenCv() {
  if (!USE_REMOTE_OPENCV) return false;
  try {
    await loadOpenCv();
    return true;
  } catch {
    return false;
  }
}

function matFromImageData(imageData) {
  return cv.matFromImageData(imageData);
}

function orderCorners(points) {
  const sorted = [...points].sort((a, b) => a.y - b.y);
  const top = sorted.slice(0, 2).sort((a, b) => a.x - b.x);
  const bottom = sorted.slice(2).sort((a, b) => a.x - b.x);
  return [top[0], top[1], bottom[1], bottom[0]];
}

function findDocumentQuad(src) {
  const gray = new cv.Mat();
  const blurred = new cv.Mat();
  const edges = new cv.Mat();
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();

  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0);
  cv.Canny(blurred, edges, 65, 180);
  cv.findContours(edges, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

  let best = null;
  const imageArea = src.cols * src.rows;
  for (let i = 0; i < contours.size(); i += 1) {
    const contour = contours.get(i);
    const peri = cv.arcLength(contour, true);
    const approx = new cv.Mat();
    cv.approxPolyDP(contour, approx, 0.02 * peri, true);
    const area = cv.contourArea(approx);

    if (approx.rows === 4 && area > imageArea * 0.08 && (!best || area > best.area)) {
      const points = [];
      for (let j = 0; j < 4; j += 1) {
        points.push({ x: approx.intPtr(j, 0)[0], y: approx.intPtr(j, 0)[1] });
      }
      best = { area, points: orderCorners(points) };
    }
    approx.delete();
    contour.delete();
  }

  gray.delete();
  blurred.delete();
  edges.delete();
  contours.delete();
  hierarchy.delete();
  return best?.points;
}

function detectStrongLines(src) {
  const gray = new cv.Mat();
  const blurred = new cv.Mat();
  const edges = new cv.Mat();
  const lines = new cv.Mat();

  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  cv.GaussianBlur(gray, blurred, new cv.Size(3, 3), 0);
  cv.Canny(blurred, edges, 55, 150);
  cv.HoughLinesP(edges, lines, 1, Math.PI / 180, 70, Math.min(src.cols, src.rows) * 0.16, 18);

  const result = [];
  for (let i = 0; i < lines.rows; i += 1) {
    const data = lines.intPtr(i, 0);
    result.push({ p1: { x: data[0], y: data[1] }, p2: { x: data[2], y: data[3] } });
  }

  gray.delete();
  blurred.delete();
  edges.delete();
  lines.delete();
  return result.slice(0, 80);
}

function warpPerspective(imageData, quad) {
  const src = matFromImageData(imageData);
  const [tl, tr, br, bl] = orderCorners(quad);
  const width = Math.round(Math.max(Math.hypot(br.x - bl.x, br.y - bl.y), Math.hypot(tr.x - tl.x, tr.y - tl.y)));
  const height = Math.round(Math.max(Math.hypot(tr.x - br.x, tr.y - br.y), Math.hypot(tl.x - bl.x, tl.y - bl.y)));
  const srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [tl.x, tl.y, tr.x, tr.y, br.x, br.y, bl.x, bl.y]);
  const dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, width, 0, width, height, 0, height]);
  const matrix = cv.getPerspectiveTransform(srcTri, dstTri);
  const dst = new cv.Mat();

  cv.warpPerspective(src, dst, matrix, new cv.Size(width, height), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
  const out = new ImageData(new Uint8ClampedArray(dst.data), dst.cols, dst.rows);

  src.delete();
  srcTri.delete();
  dstTri.delete();
  matrix.delete();
  dst.delete();
  return out;
}

function enhance(imageData, mode) {
  const src = matFromImageData(imageData);
  const dst = new cv.Mat();

  if (mode === "document") {
    const gray = new cv.Mat();
    const binary = new cv.Mat();
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    cv.adaptiveThreshold(gray, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 31, 12);
    cv.cvtColor(binary, dst, cv.COLOR_GRAY2RGBA);
    gray.delete();
    binary.delete();
  } else if (mode === "whiteboard") {
    const lab = new cv.Mat();
    const planes = new cv.MatVector();
    cv.cvtColor(src, lab, cv.COLOR_RGBA2RGB);
    cv.cvtColor(lab, lab, cv.COLOR_RGB2Lab);
    cv.split(lab, planes);
    cv.equalizeHist(planes.get(0), planes.get(0));
    cv.merge(planes, lab);
    cv.cvtColor(lab, dst, cv.COLOR_Lab2RGBA);
    lab.delete();
    planes.delete();
  } else if (mode === "business") {
    const blurred = new cv.Mat();
    cv.GaussianBlur(src, blurred, new cv.Size(0, 0), 1.1);
    cv.addWeighted(src, 1.65, blurred, -0.65, 0, dst);
    blurred.delete();
  } else {
    cv.convertScaleAbs(src, dst, 1.08, 5);
  }

  const out = new ImageData(new Uint8ClampedArray(dst.data), dst.cols, dst.rows);
  src.delete();
  dst.delete();
  return out;
}

function fallbackQuad(width, height) {
  const insetX = width * 0.12;
  const insetY = height * 0.12;
  return [
    { x: insetX, y: insetY },
    { x: width - insetX, y: insetY },
    { x: width - insetX, y: height - insetY },
    { x: insetX, y: height - insetY }
  ];
}

function localLineEquation(p1, p2) {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const length = Math.hypot(dx, dy) || 1;
  return {
    a: dy / length,
    b: -dx / length,
    c: -(dy / length) * p1.x + (dx / length) * p1.y
  };
}

function localLineIntersection(lineA, lineB) {
  const det = lineA.a * lineB.b - lineB.a * lineA.b;
  if (Math.abs(det) < 0.0001) return null;
  return {
    x: (lineA.b * lineB.c - lineB.b * lineA.c) / det,
    y: (lineA.c * lineB.a - lineB.c * lineA.a) / det
  };
}

function polygonArea(points) {
  let area = 0;
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    area += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area) / 2;
}

function lineAngle(line) {
  let angle = Math.atan2(line.p2.y - line.p1.y, line.p2.x - line.p1.x);
  if (angle < -Math.PI / 2) angle += Math.PI;
  if (angle > Math.PI / 2) angle -= Math.PI;
  return angle;
}

function yAtX(lineEq, x) {
  if (Math.abs(lineEq.b) < 0.0001) return null;
  return -(lineEq.a * x + lineEq.c) / lineEq.b;
}

function xAtY(lineEq, y) {
  if (Math.abs(lineEq.a) < 0.0001) return null;
  return -(lineEq.b * y + lineEq.c) / lineEq.a;
}

function localQuadToSegments(quad, source = "presentation") {
  return quad.map((point, index) => ({
    p1: point,
    p2: quad[(index + 1) % quad.length],
    score: 5000,
    source
  }));
}

function dilateMask(mask, width, height, radius) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = 0;
      for (let yy = Math.max(0, y - radius); yy <= Math.min(height - 1, y + radius) && !value; yy += 1) {
        for (let xx = Math.max(0, x - radius); xx <= Math.min(width - 1, x + radius); xx += 1) {
          if (mask[yy * width + xx]) {
            value = 1;
            break;
          }
        }
      }
      out[y * width + x] = value;
    }
  }
  return out;
}

function erodeMask(mask, width, height, radius) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = 1;
      for (let yy = Math.max(0, y - radius); yy <= Math.min(height - 1, y + radius) && value; yy += 1) {
        for (let xx = Math.max(0, x - radius); xx <= Math.min(width - 1, x + radius); xx += 1) {
          if (!mask[yy * width + xx]) {
            value = 0;
            break;
          }
        }
      }
      out[y * width + x] = value;
    }
  }
  return out;
}

function detectPresentationBounds(imageData) {
  const { width, height, data } = imageData;
  const scale = Math.max(2, Math.round(Math.max(width, height) / 420));
  const gridW = Math.ceil(width / scale);
  const gridH = Math.ceil(height / scale);
  let mask = new Uint8Array(gridW * gridH);

  for (let gy = 0; gy < gridH; gy += 1) {
    for (let gx = 0; gx < gridW; gx += 1) {
      const x = Math.min(width - 1, Math.round((gx + 0.5) * scale));
      const y = Math.min(height - 1, Math.round((gy + 0.5) * scale));
      const i = (y * width + x) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const max = Math.max(r, g, b);
      const min = Math.min(r, g, b);
      const sat = max - min;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const blueWhiteSlide = luma > 118 && b > 76 && (b > r * 0.68 || sat > 42);
      mask[gy * gridW + gx] = blueWhiteSlide ? 1 : 0;
    }
  }

  mask = erodeMask(dilateMask(mask, gridW, gridH, 4), gridW, gridH, 2);
  mask = dilateMask(erodeMask(mask, gridW, gridH, 1), gridW, gridH, 2);

  const visited = new Uint8Array(mask.length);
  let best = null;
  const queue = [];
  for (let y = 0; y < gridH; y += 1) {
    for (let x = 0; x < gridW; x += 1) {
      const start = y * gridW + x;
      if (!mask[start] || visited[start]) continue;
      visited[start] = 1;
      queue.length = 0;
      queue.push(start);
      let head = 0;
      let area = 0;
      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;

      while (head < queue.length) {
        const index = queue[head];
        head += 1;
        const cy = Math.floor(index / gridW);
        const cx = index - cy * gridW;
        area += 1;
        minX = Math.min(minX, cx);
        maxX = Math.max(maxX, cx);
        minY = Math.min(minY, cy);
        maxY = Math.max(maxY, cy);

        for (let oy = -1; oy <= 1; oy += 1) {
          for (let ox = -1; ox <= 1; ox += 1) {
            if (!ox && !oy) continue;
            const nx = cx + ox;
            const ny = cy + oy;
            if (nx < 0 || ny < 0 || nx >= gridW || ny >= gridH) continue;
            const ni = ny * gridW + nx;
            if (visited[ni] || !mask[ni]) continue;
            visited[ni] = 1;
            queue.push(ni);
          }
        }
      }

      const boxW = maxX - minX + 1;
      const boxH = maxY - minY + 1;
      const centerY = (minY + maxY) / 2 / gridH;
      if (boxW < gridW * 0.35 || boxH < gridH * 0.22 || centerY > 0.86) continue;
      const score = area * (1 + boxW / gridW + boxH / gridH) * (centerY < 0.7 ? 1.15 : 0.75);
      if (!best || score > best.score) best = { minX, maxX, minY, maxY, area, score };
    }
  }

  if (!best) return null;
  return {
    x: Math.max(0, best.minX * scale),
    y: Math.max(0, best.minY * scale),
    width: Math.min(width, (best.maxX + 1) * scale) - best.minX * scale,
    height: Math.min(height, (best.maxY + 1) * scale) - best.minY * scale
  };
}

function detectPresentationQuadByBrightness(imageData) {
  const { width, height, data } = imageData;
  const scale = Math.max(2, Math.round(Math.max(width, height) / 640));
  const gridW = Math.ceil(width / scale);
  const gridH = Math.ceil(height / scale);
  let mask = new Uint8Array(gridW * gridH);

  for (let gy = 0; gy < gridH; gy += 1) {
    for (let gx = 0; gx < gridW; gx += 1) {
      const x = Math.min(width - 1, Math.round((gx + 0.5) * scale));
      const y = Math.min(height - 1, Math.round((gy + 0.5) * scale));
      if (y < height * 0.08 || y > height * 0.82) continue;

      const i = (y * width + x) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const max = Math.max(r, g, b);
      const min = Math.min(r, g, b);
      const sat = max - min;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;

      // Projected slides on displays are usually a large bright blue/white island.
      // This mask finds that island before Hough lines get distracted by ceiling/table lines.
      const brightSlidePixel = luma > 105 && b > 65 && (b > r * 0.62 || sat > 35);
      mask[gy * gridW + gx] = brightSlidePixel ? 1 : 0;
    }
  }

  mask = erodeMask(dilateMask(mask, gridW, gridH, 5), gridW, gridH, 2);
  mask = dilateMask(erodeMask(mask, gridW, gridH, 1), gridW, gridH, 2);

  const visited = new Uint8Array(mask.length);
  const queue = [];
  let best = null;

  for (let y = 0; y < gridH; y += 1) {
    for (let x = 0; x < gridW; x += 1) {
      const start = y * gridW + x;
      if (!mask[start] || visited[start]) continue;

      visited[start] = 1;
      queue.length = 0;
      queue.push(start);
      let head = 0;
      let area = 0;
      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let tl = null;
      let tr = null;
      let br = null;
      let bl = null;

      while (head < queue.length) {
        const index = queue[head];
        head += 1;
        const cy = Math.floor(index / gridW);
        const cx = index - cy * gridW;
        const px = cx * scale;
        const py = cy * scale;
        const sum = px + py;
        const diff = px - py;
        area += 1;
        minX = Math.min(minX, cx);
        maxX = Math.max(maxX, cx);
        minY = Math.min(minY, cy);
        maxY = Math.max(maxY, cy);
        if (!tl || sum < tl.metric) tl = { point: { x: px, y: py }, metric: sum };
        if (!tr || diff > tr.metric) tr = { point: { x: px, y: py }, metric: diff };
        if (!br || sum > br.metric) br = { point: { x: px, y: py }, metric: sum };
        if (!bl || diff < bl.metric) bl = { point: { x: px, y: py }, metric: diff };

        for (let oy = -1; oy <= 1; oy += 1) {
          for (let ox = -1; ox <= 1; ox += 1) {
            if (!ox && !oy) continue;
            const nx = cx + ox;
            const ny = cy + oy;
            if (nx < 0 || ny < 0 || nx >= gridW || ny >= gridH) continue;
            const ni = ny * gridW + nx;
            if (visited[ni] || !mask[ni]) continue;
            visited[ni] = 1;
            queue.push(ni);
          }
        }
      }

      const boxW = (maxX - minX + 1) * scale;
      const boxH = (maxY - minY + 1) * scale;
      const centerY = ((minY + maxY) / 2) / gridH;
      const areaPx = area * scale * scale;
      if (boxW < width * 0.45 || boxH < height * 0.28 || centerY > 0.82 || areaPx < width * height * 0.18) continue;

      const score = areaPx * (1 + boxW / width + boxH / height);
      if (!best || score > best.score) {
        best = {
          score,
          quad: orderCorners([tl.point, tr.point, br.point, bl.point])
        };
      }
    }
  }

  if (!best) return null;
  const quad = best.quad.map((point) => ({
    x: Math.max(0, Math.min(width - 1, point.x)),
    y: Math.max(0, Math.min(height - 1, point.y))
  }));
  return polygonArea(quad) > width * height * 0.18 ? quad : null;
}

function findPresentationQuadFromLines(imageData, lines, bounds) {
  if (!bounds || lines.length < 4) return null;
  const { width, height } = imageData;
  const cx = bounds.x + bounds.width / 2;
  const cy = bounds.y + bounds.height / 2;
  const minLong = Math.max(width * 0.38, bounds.width * 0.42);
  const topRange = { min: bounds.y - height * 0.08, max: bounds.y + bounds.height * 0.22 };
  const bottomRange = { min: bounds.y + bounds.height * 0.72, max: bounds.y + bounds.height + height * 0.1 };
  const leftRange = { min: bounds.x - width * 0.08, max: bounds.x + bounds.width * 0.2 };
  const rightRange = { min: bounds.x + bounds.width * 0.78, max: bounds.x + bounds.width + width * 0.08 };
  const target = {
    top: bounds.y + bounds.height * 0.08,
    bottom: bounds.y + bounds.height * 0.95,
    left: bounds.x + bounds.width * 0.02,
    right: bounds.x + bounds.width * 0.99
  };
  const candidates = { top: [], bottom: [], left: [], right: [] };

  for (const line of lines) {
    const length = Math.hypot(line.p2.x - line.p1.x, line.p2.y - line.p1.y);
    if (length < Math.min(width, height) * 0.25) continue;
    const eq = localLineEquation(line.p1, line.p2);
    const angle = lineAngle(line);
    const absAngle = Math.abs(angle);

    if (absAngle <= 0.32 && length >= minLong) {
      const y = yAtX(eq, cx);
      if (y == null) continue;
      const base = length + (line.score ?? 0) * 0.025;
      if (y >= topRange.min && y <= topRange.max) {
        candidates.top.push({ line, eq, score: base + Math.max(0, bounds.height * 0.3 - Math.abs(y - target.top)) * 3.4, y });
      }
      if (y >= bottomRange.min && y <= bottomRange.max) {
        candidates.bottom.push({ line, eq, score: base + Math.max(0, bounds.height * 0.3 - Math.abs(y - target.bottom)) * 3.4, y });
      }
    }

    if (Math.abs(Math.PI / 2 - absAngle) <= 0.35 && length >= bounds.height * 0.42) {
      const x = xAtY(eq, cy);
      if (x == null) continue;
      const base = length + (line.score ?? 0) * 0.025;
      if (x >= leftRange.min && x <= leftRange.max) {
        candidates.left.push({ line, eq, score: base + Math.max(0, bounds.width * 0.22 - Math.abs(x - target.left)) * 3.2, x });
      }
      if (x >= rightRange.min && x <= rightRange.max) {
        candidates.right.push({ line, eq, score: base + Math.max(0, bounds.width * 0.22 - Math.abs(x - target.right)) * 3.2, x });
      }
    }
  }

  const top = candidates.top.sort((a, b) => b.score - a.score)[0];
  const right = candidates.right.sort((a, b) => b.score - a.score)[0];
  const bottom = candidates.bottom.sort((a, b) => b.score - a.score)[0];
  const left = candidates.left.sort((a, b) => b.score - a.score)[0];
  if (!top || !right || !bottom || !left) return null;

  const quad = [
    localLineIntersection(left.eq, top.eq),
    localLineIntersection(top.eq, right.eq),
    localLineIntersection(right.eq, bottom.eq),
    localLineIntersection(bottom.eq, left.eq)
  ];
  if (!quad.every(Boolean)) return null;
  const inFrame = quad.every((point) => point.x > -width * 0.12 && point.y > -height * 0.12 && point.x < width * 1.12 && point.y < height * 1.12);
  const area = polygonArea(quad);
  if (!inFrame || area < width * height * 0.18) return null;
  return orderCorners(quad);
}

function buildGradientEdges(imageData, options = {}) {
  const { width, height, data } = imageData;
  const minMagnitude = options.minMagnitude ?? 36;
  const keepRatio = options.keepRatio ?? 0.38;
  const maxPoints = options.maxPoints ?? 18000;
  const gray = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    gray[p] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
  }

  const candidates = [];
  const sampleStep = Math.max(1, Math.round(Math.max(width, height) / 900));
  for (let y = 1; y < height - 1; y += sampleStep) {
    for (let x = 1; x < width - 1; x += sampleStep) {
      const i = y * width + x;
      const gx =
        -gray[i - width - 1] -
        2 * gray[i - 1] -
        gray[i + width - 1] +
        gray[i - width + 1] +
        2 * gray[i + 1] +
        gray[i + width + 1];
      const gy =
        -gray[i - width - 1] -
        2 * gray[i - width] -
        gray[i - width + 1] +
        gray[i + width - 1] +
        2 * gray[i + width] +
        gray[i + width + 1];
      const mag = Math.hypot(gx, gy);
      if (mag > minMagnitude) {
        let normal = Math.atan2(gy, gx);
        if (normal < 0) normal += Math.PI;
        if (normal >= Math.PI) normal -= Math.PI;
        candidates.push({ x, y, mag, normal });
      }
    }
  }

  if (candidates.length < 64 || keepRatio >= 1) return candidates.slice(0, maxPoints);
  candidates.sort((a, b) => b.mag - a.mag);
  const percentileCut = candidates[Math.min(candidates.length - 1, Math.floor(candidates.length * keepRatio))]?.mag ?? minMagnitude;
  return candidates.filter((point) => point.mag >= percentileCut).slice(0, maxPoints);
}

function angleDiff(a, b) {
  const diff = Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
  return Math.min(diff, Math.PI - diff);
}

function segmentFromHoughPeak(edgePoints, peak, width, height, options = {}) {
  const { theta, rho } = peak;
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  const dir = { x: -sin, y: cos };
  const nearDistance = options.nearDistance ?? Math.max(3.5, Math.min(width, height) * 0.0032);
  const maxGap = options.maxGap ?? Math.max(18, Math.min(width, height) * 0.028);
  const minLength = options.minLength ?? Math.max(80, Math.min(width, height) * 0.16);
  const maxAngleDiff = options.maxAngleDiff ?? 0.36;
  const minSupport = options.minSupport ?? 16;
  const support = [];

  for (const point of edgePoints) {
    const d = Math.abs(point.x * cos + point.y * sin - rho);
    if (d > nearDistance) continue;
    if (angleDiff(point.normal, theta) > maxAngleDiff) continue;
    support.push({
      t: point.x * dir.x + point.y * dir.y,
      mag: point.mag,
      x: point.x,
      y: point.y
    });
  }

  if (support.length < 18) return null;
  support.sort((a, b) => a.t - b.t);

  let best = null;
  let start = 0;
  let weight = support[0].mag;
  for (let i = 1; i <= support.length; i += 1) {
    const gap = i < support.length ? support[i].t - support[i - 1].t : Infinity;
    if (gap <= maxGap) {
      weight += support[i].mag;
      continue;
    }

    const end = i - 1;
    const length = support[end].t - support[start].t;
    const count = end - start + 1;
    const score = length * 1.8 + count * 9 + weight * 0.018;
    if (length >= minLength && count >= minSupport && (!best || score > best.score)) {
      best = { start, end, length, count, weight, score };
    }
    start = i;
    if (i < support.length) weight = support[i].mag;
  }

  if (!best) return null;
  const origin = { x: cos * rho, y: sin * rho };
  const t1 = support[best.start].t;
  const t2 = support[best.end].t;
  return {
    p1: { x: origin.x + dir.x * t1, y: origin.y + dir.y * t1 },
    p2: { x: origin.x + dir.x * t2, y: origin.y + dir.y * t2 },
    score: best.score,
    support: best.count,
    length: best.length
  };
}

function lineEquationFromSegment(line) {
  const dx = line.p2.x - line.p1.x;
  const dy = line.p2.y - line.p1.y;
  const len = Math.hypot(dx, dy) || 1;
  return { a: dy / len, b: -dx / len, c: -(dy / len) * line.p1.x + (dx / len) * line.p1.y };
}

function lineDistance(lineEq, point) {
  return Math.abs(lineEq.a * point.x + lineEq.b * point.y + lineEq.c);
}

function isDuplicateLine(candidate, accepted) {
  const cEq = lineEquationFromSegment(candidate);
  const cAngle = Math.atan2(candidate.p2.y - candidate.p1.y, candidate.p2.x - candidate.p1.x);
  for (const line of accepted) {
    const lEq = lineEquationFromSegment(line);
    const lAngle = Math.atan2(line.p2.y - line.p1.y, line.p2.x - line.p1.x);
    const diff = angleDiff(cAngle, lAngle);
    const dist = Math.max(lineDistance(lEq, candidate.p1), lineDistance(lEq, candidate.p2), lineDistance(cEq, line.p1), lineDistance(cEq, line.p2));
    if (diff < 0.07 && dist < 18) return true;
  }
  return false;
}

function detectStrongLinesFallback(imageData) {
  const { width, height } = imageData;
  const edgePoints = buildGradientEdges(imageData);
  if (edgePoints.length < 80) return [];

  const thetaStep = Math.PI / 90;
  const thetaCount = 90;
  const rhoBin = Math.max(3, Math.round(Math.max(width, height) / 420));
  const rhoMax = Math.hypot(width, height);
  const rhoCount = Math.ceil((rhoMax * 2) / rhoBin) + 1;
  const accumulator = new Float32Array(thetaCount * rhoCount);
  const trig = Array.from({ length: thetaCount }, (_, i) => {
    const theta = i * thetaStep;
    return { theta, cos: Math.cos(theta), sin: Math.sin(theta) };
  });

  for (const point of edgePoints) {
    const center = Math.round(point.normal / thetaStep);
    for (let offset = -2; offset <= 2; offset += 1) {
      let thetaIndex = center + offset;
      if (thetaIndex < 0) thetaIndex += thetaCount;
      if (thetaIndex >= thetaCount) thetaIndex -= thetaCount;
      const { cos, sin } = trig[thetaIndex];
      const rho = point.x * cos + point.y * sin;
      const rhoIndex = Math.round((rho + rhoMax) / rhoBin);
      if (rhoIndex >= 0 && rhoIndex < rhoCount) {
        accumulator[thetaIndex * rhoCount + rhoIndex] += point.mag;
      }
    }
  }

  let maxVote = 0;
  for (const vote of accumulator) maxVote = Math.max(maxVote, vote);
  const minVote = Math.max(maxVote * 0.2, 1400);
  const peaks = [];
  for (let thetaIndex = 0; thetaIndex < thetaCount; thetaIndex += 1) {
    for (let rhoIndex = 0; rhoIndex < rhoCount; rhoIndex += 1) {
      const vote = accumulator[thetaIndex * rhoCount + rhoIndex];
      if (vote < minVote) continue;
      peaks.push({
        thetaIndex,
        rhoIndex,
        theta: trig[thetaIndex].theta,
        rho: rhoIndex * rhoBin - rhoMax,
        vote
      });
    }
  }
  peaks.sort((a, b) => b.vote - a.vote);

  const selectedPeaks = [];
  for (const peak of peaks) {
    const duplicate = selectedPeaks.some((picked) => {
      const thetaDistance = Math.min(Math.abs(picked.thetaIndex - peak.thetaIndex), thetaCount - Math.abs(picked.thetaIndex - peak.thetaIndex));
      const rhoDistance = Math.abs(picked.rhoIndex - peak.rhoIndex) * rhoBin;
      return thetaDistance <= 3 && rhoDistance <= Math.max(18, rhoBin * 5);
    });
    if (!duplicate) selectedPeaks.push(peak);
    if (selectedPeaks.length >= 40) break;
  }

  const segments = [];
  for (const peak of selectedPeaks) {
    const segment = segmentFromHoughPeak(edgePoints, peak, width, height);
    if (!segment || isDuplicateLine(segment, segments)) continue;
    segments.push(segment);
    if (segments.length >= 24) break;
  }

  const lenientSegments = detectLenientLongLines(imageData, segments);

  return [...segments, ...lenientSegments]
    .filter((line, index, all) => !all.slice(0, index).some((accepted) => isDuplicateLine(line, [accepted])))
    .sort((a, b) => b.score - a.score)
    .slice(0, 24)
    .map(({ p1, p2, score, support, length }) => ({ p1, p2, score, support, length }));
}

function detectLenientLongLines(imageData, alreadyAccepted = []) {
  const { width, height } = imageData;
  const edgePoints = buildGradientEdges(imageData, {
    minMagnitude: 12,
    keepRatio: 1,
    maxPoints: 42000
  });
  if (edgePoints.length < 120) return [];

  const thetaStep = Math.PI / 120;
  const thetaCount = 120;
  const rhoBin = Math.max(5, Math.round(Math.max(width, height) / 300));
  const rhoMax = Math.hypot(width, height);
  const rhoCount = Math.ceil((rhoMax * 2) / rhoBin) + 1;
  const accumulator = new Float32Array(thetaCount * rhoCount);
  const trig = Array.from({ length: thetaCount }, (_, i) => {
    const theta = i * thetaStep;
    return { theta, cos: Math.cos(theta), sin: Math.sin(theta) };
  });

  for (const point of edgePoints) {
    const center = Math.round(point.normal / thetaStep);
    for (let offset = -3; offset <= 3; offset += 1) {
      let thetaIndex = center + offset;
      if (thetaIndex < 0) thetaIndex += thetaCount;
      if (thetaIndex >= thetaCount) thetaIndex -= thetaCount;
      const { cos, sin } = trig[thetaIndex];
      const rho = point.x * cos + point.y * sin;
      const rhoIndex = Math.round((rho + rhoMax) / rhoBin);
      if (rhoIndex >= 0 && rhoIndex < rhoCount) {
        accumulator[thetaIndex * rhoCount + rhoIndex] += Math.max(1, point.mag);
      }
    }
  }

  let maxVote = 0;
  for (const vote of accumulator) maxVote = Math.max(maxVote, vote);
  const minVote = Math.max(maxVote * 0.08, 420);
  const peaks = [];
  for (let thetaIndex = 0; thetaIndex < thetaCount; thetaIndex += 1) {
    for (let rhoIndex = 0; rhoIndex < rhoCount; rhoIndex += 1) {
      const vote = accumulator[thetaIndex * rhoCount + rhoIndex];
      if (vote < minVote) continue;
      peaks.push({
        thetaIndex,
        rhoIndex,
        theta: trig[thetaIndex].theta,
        rho: rhoIndex * rhoBin - rhoMax,
        vote
      });
    }
  }
  peaks.sort((a, b) => b.vote - a.vote);

  const minLongLength = width * 0.5;
  const selected = [];
  const selectedPeaks = [];
  for (const peak of peaks) {
    const duplicatePeak = selectedPeaks.some((picked) => {
      const thetaDistance = Math.min(Math.abs(picked.thetaIndex - peak.thetaIndex), thetaCount - Math.abs(picked.thetaIndex - peak.thetaIndex));
      const rhoDistance = Math.abs(picked.rhoIndex - peak.rhoIndex) * rhoBin;
      return thetaDistance <= 4 && rhoDistance <= Math.max(24, rhoBin * 5);
    });
    if (duplicatePeak) continue;
    selectedPeaks.push(peak);

    const segment = segmentFromHoughPeak(edgePoints, peak, width, height, {
      nearDistance: Math.max(8, Math.min(width, height) * 0.012),
      maxGap: Math.max(58, width * 0.08),
      minLength: minLongLength,
      maxAngleDiff: 0.72,
      minSupport: 24
    });
    if (!segment) continue;
    segment.score += 2600 + segment.length * 2.5;
    segment.lenient = true;
    if (isDuplicateLine(segment, [...alreadyAccepted, ...selected])) continue;
    selected.push(segment);
    if (selected.length >= 10) break;
  }
  return selected;
}

function fallbackAnalyze(imageData) {
  const { width, height, data } = imageData;
  const detectedLines = detectStrongLinesFallback(imageData);
  const brightnessQuad = detectPresentationQuadByBrightness(imageData);
  const presentationBounds = detectPresentationBounds(imageData);
  const presentationQuad = findPresentationQuadFromLines(imageData, detectedLines, presentationBounds);
  let total = 0;
  const step = 4 * 8;
  for (let i = 0; i < data.length; i += step) {
    total += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  const samples = Math.max(1, Math.floor(data.length / step));
  const threshold = Math.min(235, total / samples + 18);
  const points = [];

  for (let y = 0; y < height; y += 3) {
    for (let x = 0; x < width; x += 3) {
      const index = (y * width + x) * 4;
      const luma = 0.299 * data[index] + 0.587 * data[index + 1] + 0.114 * data[index + 2];
      if (luma >= threshold) points.push({ x, y });
    }
  }

  if (points.length < 20) {
    const quad = fallbackQuad(width, height);
    const finalQuad = brightnessQuad ?? presentationQuad ?? quad;
    const finalLines = brightnessQuad
      ? [...localQuadToSegments(brightnessQuad, "brightness-display"), ...detectedLines]
      : presentationQuad
        ? [...localQuadToSegments(presentationQuad), ...detectedLines]
        : detectedLines.length
          ? detectedLines
          : localQuadToSegments(quad, "fallback");
    return { quad: finalQuad, lines: finalLines };
  }

  let tl = points[0];
  let tr = points[0];
  let br = points[0];
  let bl = points[0];
  for (const point of points) {
    if (point.x + point.y < tl.x + tl.y) tl = point;
    if (point.x - point.y > tr.x - tr.y) tr = point;
    if (point.x + point.y > br.x + br.y) br = point;
    if (point.x - point.y < bl.x - bl.y) bl = point;
  }

  const lumaExtremaQuad = orderCorners([tl, tr, br, bl]);
  const quad = brightnessQuad ?? presentationQuad ?? lumaExtremaQuad;
  const lines = brightnessQuad
    ? [...localQuadToSegments(brightnessQuad, "brightness-display"), ...detectedLines]
    : presentationQuad
      ? [...localQuadToSegments(presentationQuad), ...detectedLines]
      : detectedLines.length
        ? detectedLines
        : localQuadToSegments(lumaExtremaQuad, "brightness");
  return { quad, lines };
}

function fallbackWarp(imageData, quad) {
  const [tl, tr, br, bl] = orderCorners(quad);
  const width = Math.max(16, Math.round(Math.max(Math.hypot(br.x - bl.x, br.y - bl.y), Math.hypot(tr.x - tl.x, tr.y - tl.y))));
  const height = Math.max(16, Math.round(Math.max(Math.hypot(tr.x - br.x, tr.y - br.y), Math.hypot(tl.x - bl.x, tl.y - bl.y))));
  const output = new ImageData(width, height);
  const input = imageData.data;
  const out = output.data;

  for (let y = 0; y < height; y += 1) {
    const v = height === 1 ? 0 : y / (height - 1);
    for (let x = 0; x < width; x += 1) {
      const u = width === 1 ? 0 : x / (width - 1);
      const sx =
        (1 - u) * (1 - v) * tl.x +
        u * (1 - v) * tr.x +
        u * v * br.x +
        (1 - u) * v * bl.x;
      const sy =
        (1 - u) * (1 - v) * tl.y +
        u * (1 - v) * tr.y +
        u * v * br.y +
        (1 - u) * v * bl.y;
      const ix = Math.max(0, Math.min(imageData.width - 1, Math.round(sx)));
      const iy = Math.max(0, Math.min(imageData.height - 1, Math.round(sy)));
      const srcIndex = (iy * imageData.width + ix) * 4;
      const dstIndex = (y * width + x) * 4;
      out[dstIndex] = input[srcIndex];
      out[dstIndex + 1] = input[srcIndex + 1];
      out[dstIndex + 2] = input[srcIndex + 2];
      out[dstIndex + 3] = 255;
    }
  }

  return output;
}

function fallbackEnhance(imageData, mode) {
  const output = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
  const data = output.data;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;

    if (mode === "document") {
      const value = luma > 150 ? 255 : 0;
      data[i] = value;
      data[i + 1] = value;
      data[i + 2] = value;
    } else if (mode === "whiteboard") {
      data[i] = Math.min(255, r * 1.12 + 10);
      data[i + 1] = Math.min(255, g * 1.12 + 10);
      data[i + 2] = Math.min(255, b * 1.12 + 10);
    } else if (mode === "business") {
      data[i] = Math.max(0, Math.min(255, (r - 128) * 1.22 + 128));
      data[i + 1] = Math.max(0, Math.min(255, (g - 128) * 1.22 + 128));
      data[i + 2] = Math.max(0, Math.min(255, (b - 128) * 1.22 + 128));
    } else {
      data[i] = Math.max(0, Math.min(255, r * 1.06 + 4));
      data[i + 1] = Math.max(0, Math.min(255, g * 1.06 + 4));
      data[i + 2] = Math.max(0, Math.min(255, b * 1.06 + 4));
    }
  }

  return output;
}

self.onmessage = async (event) => {
  const { id, type, imageData, quad, mode } = event.data;
  try {
    const openCvReady = await hasOpenCv();
    if (!openCvReady) {
      if (type === "analyze") {
        const analysis = fallbackAnalyze(imageData);
        self.postMessage({ id, ok: true, quad: analysis.quad, lines: analysis.lines });
      }
      if (type === "warp") {
        const warped = fallbackWarp(imageData, quad);
        self.postMessage({ id, ok: true, imageData: warped }, [warped.data.buffer]);
      }
      if (type === "enhance") {
        const enhanced = fallbackEnhance(imageData, mode);
        self.postMessage({ id, ok: true, imageData: enhanced }, [enhanced.data.buffer]);
      }
      return;
    }
    if (type === "analyze") {
      const src = matFromImageData(imageData);
      const detectedQuad = findDocumentQuad(src);
      const lines = detectStrongLines(src);
      src.delete();
      self.postMessage({ id, ok: true, quad: detectedQuad, lines });
    }
    if (type === "warp") {
      const warped = warpPerspective(imageData, quad);
      self.postMessage({ id, ok: true, imageData: warped }, [warped.data.buffer]);
    }
    if (type === "enhance") {
      const enhanced = enhance(imageData, mode);
      self.postMessage({ id, ok: true, imageData: enhanced }, [enhanced.data.buffer]);
    }
  } catch (error) {
    self.postMessage({ id, ok: false, error: error.message });
  }
};
