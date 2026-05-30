export const SNAP_DISTANCE = 15;

export function cloneQuad(points) {
  return points.map((point) => ({ x: point.x, y: point.y }));
}

export function defaultQuad(width, height) {
  const insetX = width * 0.12;
  const insetY = height * 0.12;
  return [
    { x: insetX, y: insetY },
    { x: width - insetX, y: insetY },
    { x: width - insetX, y: height - insetY },
    { x: insetX, y: height - insetY }
  ];
}

export function orderCorners(points) {
  const sorted = [...points].sort((a, b) => a.y - b.y);
  const top = sorted.slice(0, 2).sort((a, b) => a.x - b.x);
  const bottom = sorted.slice(2).sort((a, b) => a.x - b.x);
  return [top[0], top[1], bottom[1], bottom[0]];
}

export function edgeIndices(edgeIndex) {
  return [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0]
  ][edgeIndex];
}

export function getEdges(points) {
  return [0, 1, 2, 3].map((edgeIndex) => {
    const [a, b] = edgeIndices(edgeIndex);
    return { edgeIndex, a: points[a], b: points[b] };
  });
}

export function quadToLines(points) {
  return getEdges(points).map((edge) => ({
    p1: { x: edge.a.x, y: edge.a.y },
    p2: { x: edge.b.x, y: edge.b.y },
    source: "quad"
  }));
}

export function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function pointToSegmentDistance(point, a, b) {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const lengthSq = vx * vx + vy * vy;
  if (!lengthSq) return distance(point, a);
  const t = Math.max(0, Math.min(1, ((point.x - a.x) * vx + (point.y - a.y) * vy) / lengthSq));
  return distance(point, { x: a.x + t * vx, y: a.y + t * vy });
}

export function pointToInfiniteLineDistance(point, line) {
  const { p1, p2 } = line;
  const numerator = Math.abs((p2.y - p1.y) * point.x - (p2.x - p1.x) * point.y + p2.x * p1.y - p2.y * p1.x);
  const denominator = Math.hypot(p2.y - p1.y, p2.x - p1.x) || 1;
  return numerator / denominator;
}

export function projectPointToLine(point, line) {
  const { p1, p2 } = line;
  const vx = p2.x - p1.x;
  const vy = p2.y - p1.y;
  const lengthSq = vx * vx + vy * vy || 1;
  const t = ((point.x - p1.x) * vx + (point.y - p1.y) * vy) / lengthSq;
  return { x: p1.x + t * vx, y: p1.y + t * vy };
}

export function lineFromPoints(a, b) {
  return { p1: { x: a.x, y: a.y }, p2: { x: b.x, y: b.y } };
}

export function translateLine(line, dx, dy) {
  return {
    p1: { x: line.p1.x + dx, y: line.p1.y + dy },
    p2: { x: line.p2.x + dx, y: line.p2.y + dy }
  };
}

export function lineIntersection(lineA, lineB) {
  const { p1: a, p2: b } = lineA;
  const { p1: c, p2: d } = lineB;
  const x1 = a.x;
  const y1 = a.y;
  const x2 = b.x;
  const y2 = b.y;
  const x3 = c.x;
  const y3 = c.y;
  const x4 = d.x;
  const y4 = d.y;
  const denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
  if (Math.abs(denom) < 0.0001) return null;
  return {
    x: ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom,
    y: ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
  };
}

export function lineEquationFromPoints(a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.hypot(dx, dy) || 1;
  const raw = {
    a: dy / length,
    b: -dx / length,
    c: -(dy / length) * a.x + (dx / length) * a.y
  };
  return raw.a < 0 || (Math.abs(raw.a) < 0.0001 && raw.b < 0)
    ? { a: -raw.a, b: -raw.b, c: -raw.c }
    : raw;
}

export function lineEquationToSegment(line, width = 1000, height = 1000) {
  const points = [];
  if (Math.abs(line.b) > 0.0001) {
    points.push({ x: 0, y: -line.c / line.b });
    points.push({ x: width, y: -(line.a * width + line.c) / line.b });
  }
  if (Math.abs(line.a) > 0.0001) {
    points.push({ x: -line.c / line.a, y: 0 });
    points.push({ x: -(line.b * height + line.c) / line.a, y: height });
  }
  return { p1: points[0] ?? { x: 0, y: 0 }, p2: points[1] ?? { x: width, y: height } };
}

export function translateLineEquation(line, dx, dy) {
  return { a: line.a, b: line.b, c: line.c - line.a * dx - line.b * dy };
}

export function lineEquationIntersection(lineA, lineB) {
  const det = lineA.a * lineB.b - lineB.a * lineA.b;
  if (Math.abs(det) < 0.0001) return null;
  return {
    x: (lineA.b * lineB.c - lineB.b * lineA.c) / det,
    y: (lineA.c * lineB.a - lineB.c * lineA.a) / det
  };
}

export function quadToLineEquations(quad) {
  return [0, 1, 2, 3].map((edgeIndex) => {
    const [a, b] = edgeIndices(edgeIndex);
    return lineEquationFromPoints(quad[a], quad[b]);
  });
}

export function quadFromLineEquations(lines) {
  const points = [
    lineEquationIntersection(lines[3], lines[0]),
    lineEquationIntersection(lines[0], lines[1]),
    lineEquationIntersection(lines[1], lines[2]),
    lineEquationIntersection(lines[2], lines[3])
  ];
  return points.every(Boolean) ? points : null;
}

export function lineEquationDistanceToPoint(line, point) {
  return Math.abs(line.a * point.x + line.b * point.y + line.c);
}

export function angleBetweenLineEquations(lineA, lineB) {
  const dot = lineA.a * lineB.a + lineA.b * lineB.b;
  return Math.acos(Math.min(1, Math.abs(dot)));
}

function lineSegmentLength(line) {
  return distance(line.p1, line.p2);
}

function lineUnitDirection(line) {
  const length = lineSegmentLength(line) || 1;
  return {
    x: (line.p2.x - line.p1.x) / length,
    y: (line.p2.y - line.p1.y) / length
  };
}

function projectOnDirection(point, origin, direction) {
  return (point.x - origin.x) * direction.x + (point.y - origin.y) * direction.y;
}

function segmentProjectionOverlap(edgeA, edgeB, candidateLine) {
  const direction = lineUnitDirection(candidateLine);
  const edgeStart = projectOnDirection(edgeA, candidateLine.p1, direction);
  const edgeEnd = projectOnDirection(edgeB, candidateLine.p1, direction);
  const candidateStart = 0;
  const candidateEnd = lineSegmentLength(candidateLine);
  const edgeMin = Math.min(edgeStart, edgeEnd);
  const edgeMax = Math.max(edgeStart, edgeEnd);
  const overlap = Math.max(0, Math.min(edgeMax, candidateEnd) - Math.max(edgeMin, candidateStart));
  const edgeLength = Math.max(1, Math.abs(edgeEnd - edgeStart));
  return overlap / edgeLength;
}

function lineEquationSignedDistance(line, point) {
  return line.a * point.x + line.b * point.y + line.c;
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export function dragEdgeByLineModel(startQuad, edgeIndex, dx, dy) {
  const lines = quadToLineEquations(startQuad);
  lines[edgeIndex] = translateLineEquation(lines[edgeIndex], dx, dy);
  return quadFromLineEquations(lines) ?? cloneQuad(startQuad);
}

export function snapEdgeByLineModel(startQuad, currentQuad, edgeIndex, strongLines, maxDistance = SNAP_DISTANCE) {
  const [aIndex, bIndex] = edgeIndices(edgeIndex);
  const a = currentQuad[aIndex];
  const b = currentQuad[bIndex];
  const currentLine = lineEquationFromPoints(a, b);
  let best = null;

  for (const strongLine of strongLines) {
    const candidate = lineEquationFromPoints(strongLine.p1, strongLine.p2);
    const angleDelta = angleBetweenLineEquations(currentLine, candidate);
    const centerDistance = lineEquationDistanceToPoint(candidate, midpoint(a, b));
    const endpointDistance = Math.max(lineEquationDistanceToPoint(candidate, a), lineEquationDistanceToPoint(candidate, b));
    const overlapRatio = segmentProjectionOverlap(a, b, strongLine);
    const anglePenalty = angleDelta * maxDistance * 1.6;
    const overlapPenalty = (1 - Math.min(1, overlapRatio)) * maxDistance * 0.75;
    const distance = Math.min(endpointDistance, centerDistance + anglePenalty + overlapPenalty);
    const nearEnough = centerDistance <= maxDistance * 1.8 || endpointDistance <= maxDistance * 1.35;
    const directionCompatible = angleDelta <= 0.72 || (overlapRatio >= 0.45 && centerDistance <= maxDistance * 2.2);

    if (nearEnough && directionCompatible && (!best || distance < best.distance)) {
      best = { line: candidate, distance, source: strongLine };
    }
  }

  if (!best) return { quad: currentQuad, snapped: false };
  const lines = quadToLineEquations(startQuad);
  lines[edgeIndex] = best.line;
  return { quad: quadFromLineEquations(lines) ?? currentQuad, snapped: true, line: best.line };
}

export function moveEdgePreservingAdjacentLines(startQuad, edgeIndex, dx, dy) {
  const next = cloneQuad(startQuad);
  const [aIndex, bIndex] = edgeIndices(edgeIndex);
  const prevIndex = (edgeIndex + 3) % 4;
  const nextIndex = (edgeIndex + 1) % 4;
  const movedLine = translateLine(lineFromPoints(startQuad[aIndex], startQuad[bIndex]), dx, dy);
  const prevEdge = edgeIndices(prevIndex);
  const nextEdge = edgeIndices(nextIndex);
  const prevLine = lineFromPoints(startQuad[prevEdge[0]], startQuad[prevEdge[1]]);
  const nextLine = lineFromPoints(startQuad[nextEdge[0]], startQuad[nextEdge[1]]);
  const movedA = lineIntersection(movedLine, prevLine);
  const movedB = lineIntersection(movedLine, nextLine);

  if (!movedA || !movedB) {
    next[aIndex] = { x: startQuad[aIndex].x + dx, y: startQuad[aIndex].y + dy };
    next[bIndex] = { x: startQuad[bIndex].x + dx, y: startQuad[bIndex].y + dy };
    return next;
  }

  next[aIndex] = movedA;
  next[bIndex] = movedB;
  return next;
}

export function setEdgeOnLinePreservingAdjacentLines(startQuad, edgeIndex, line) {
  const next = cloneQuad(startQuad);
  const [aIndex, bIndex] = edgeIndices(edgeIndex);
  const prevIndex = (edgeIndex + 3) % 4;
  const nextIndex = (edgeIndex + 1) % 4;
  const prevEdge = edgeIndices(prevIndex);
  const nextEdge = edgeIndices(nextIndex);
  const prevLine = lineFromPoints(startQuad[prevEdge[0]], startQuad[prevEdge[1]]);
  const nextLine = lineFromPoints(startQuad[nextEdge[0]], startQuad[nextEdge[1]]);
  const movedA = lineIntersection(line, prevLine);
  const movedB = lineIntersection(line, nextLine);

  if (!movedA || !movedB) return null;
  next[aIndex] = movedA;
  next[bIndex] = movedB;
  return next;
}

export function nearestHandle(point, quad, radius = 34) {
  let cornerWinner = null;
  quad.forEach((handle, index) => {
    const d = distance(point, handle);
    if (d <= radius && (!cornerWinner || d < cornerWinner.distance)) {
      cornerWinner = { type: "corner", index, distance: d };
    }
  });
  if (cornerWinner) return cornerWinner;

  let winner = null;
  getEdges(quad).forEach((edge) => {
    const d = pointToSegmentDistance(point, edge.a, edge.b);
    if (d <= radius && (!winner || d < winner.distance)) {
      winner = { type: "edge", index: edge.edgeIndex, distance: d };
    }
  });
  return winner;
}

export function snapPointToLines(point, lines, maxDistance = SNAP_DISTANCE) {
  let best = null;
  for (const line of lines) {
    const d = pointToSegmentDistance(point, line.p1, line.p2);
    if (d <= maxDistance && (!best || d < best.distance)) {
      best = { line, distance: d };
    }
  }
  if (!best) return { point, snapped: false };
  return { point: projectPointToLine(point, best.line), snapped: true, line: best.line };
}

export function snapEdgeToLines(quad, edgeIndex, lines, maxDistance = SNAP_DISTANCE) {
  const [aIndex, bIndex] = edgeIndices(edgeIndex);
  const a = quad[aIndex];
  const b = quad[bIndex];
  let best = null;

  for (const line of lines) {
    const da = pointToInfiniteLineDistance(a, line);
    const db = pointToInfiniteLineDistance(b, line);
    const maxEndpointDistance = Math.max(da, db);
    const edgeAngle = Math.atan2(b.y - a.y, b.x - a.x);
    const lineAngle = Math.atan2(line.p2.y - line.p1.y, line.p2.x - line.p1.x);
    const angleDelta = Math.abs(Math.atan2(Math.sin(edgeAngle - lineAngle), Math.cos(edgeAngle - lineAngle)));
    const parallelDelta = Math.min(angleDelta, Math.PI - angleDelta);

    if (maxEndpointDistance <= maxDistance && parallelDelta <= 0.28 && (!best || maxEndpointDistance < best.distance)) {
      best = { line, distance: maxEndpointDistance };
    }
  }

  if (!best) return { quad, snapped: false };
  const next = cloneQuad(quad);
  next[aIndex] = projectPointToLine(a, best.line);
  next[bIndex] = projectPointToLine(b, best.line);
  return { quad: next, snapped: true, line: best.line };
}

export function findSnapLineForEdge(quad, edgeIndex, lines, maxDistance = SNAP_DISTANCE) {
  const [aIndex, bIndex] = edgeIndices(edgeIndex);
  const a = quad[aIndex];
  const b = quad[bIndex];
  const edgeAngle = Math.atan2(b.y - a.y, b.x - a.x);
  let best = null;

  for (const line of lines) {
    const da = pointToInfiniteLineDistance(a, line);
    const db = pointToInfiniteLineDistance(b, line);
    const maxEndpointDistance = Math.max(da, db);
    const lineAngle = Math.atan2(line.p2.y - line.p1.y, line.p2.x - line.p1.x);
    const angleDelta = Math.abs(Math.atan2(Math.sin(edgeAngle - lineAngle), Math.cos(edgeAngle - lineAngle)));
    const parallelDelta = Math.min(angleDelta, Math.PI - angleDelta);

    if (maxEndpointDistance <= maxDistance && parallelDelta <= 0.28 && (!best || maxEndpointDistance < best.distance)) {
      best = { line, distance: maxEndpointDistance };
    }
  }

  return best;
}

export function fitQuadToBounds(quad, width, height) {
  return quad.map((point) => ({
    x: Math.max(0, Math.min(width, point.x)),
    y: Math.max(0, Math.min(height, point.y))
  }));
}
