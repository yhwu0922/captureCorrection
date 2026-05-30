# Capture Correction

Office Lens style Web App prototype for mobile browsers and PWA use. It uses React, Tailwind CSS, Canvas pointer interactions, and OpenCV.js inside a Web Worker.

## Architecture

1. The main thread owns UI state, Canvas rendering, pointer drag events, sharing, and download.
2. `src/opencv.worker.js` runs CPU-heavy vision work off the UI thread. It includes a local JavaScript fallback so crop and enhancement still work when a remote OpenCV.js CDN is blocked.
3. `src/geometry.js` contains the interaction math: corner ordering, edge hit testing, point-to-line distance, projection, and magnetic snapping.
4. PWA basics live in `manifest.webmanifest` and `public/sw.js`.

## Edge Detection And Deskew

After upload or camera capture:

1. Convert RGBA to grayscale.
2. Apply Gaussian blur to reduce texture noise.
3. Run Canny edge detection.
4. Use `findContours(..., RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` to find outside shapes.
5. Approximate each contour with `approxPolyDP`.
6. Pick the largest four-point polygon above a minimum area threshold as the document.
7. Order corners as top-left, top-right, bottom-right, bottom-left.
8. Compute the perspective transform with `getPerspectiveTransform`.
9. Warp into a front-facing rectangle with `warpPerspective`.

## Magnetic Snapping

The worker keeps strong straight-line segments for snapping. In the OpenCV path this can come from `HoughLinesP`; in the local fallback it now uses a gradient-weighted Hough pipeline:

1. Convert the image to luma and compute Sobel gradients.
2. Keep high-magnitude edge points and their gradient-normal direction.
3. Vote in Hough space, limited to nearby gradient-normal bins so random texture receives fewer votes.
4. Select non-overlapping Hough peaks.
5. Revisit the original edge points and extract continuous supported line segments, rejecting short or broken candidates.
6. Rank line segments by length, support count, and edge strength.

During user interaction:

1. Pointer down checks whether the user touched a corner handle or an edge.
2. Dragging a corner moves only that point.
3. Dragging an edge translates only that edge's implicit line equation; the other three edge lines remain fixed.
4. Every move scores nearby detected line segments by distance, projection overlap, and angle compatibility.
5. If accepted, the dragged edge line is replaced with the detected strong line segment's slope and position.
6. The crop quad is rebuilt from the four edge-line intersections.
7. While snapped, the edge or point is drawn bright green with Canvas shadow blur. Pointer up fades the halo out.

## Enhancement Modes

- Document: adaptive thresholding for high contrast black text on white paper.
- Whiteboard: Lab luminance equalization to suppress uneven light while preserving color.
- Business Card: unsharp mask with Gaussian blur and weighted add for small text.
- Photo: mild contrast and brightness correction.

## Sharing And Saving

The processed image is exported as a JPEG `Blob`.

- Share uses `navigator.share` with a real `File` when `navigator.canShare({ files })` is available.
- Save creates a download anchor with `image/jpeg`, which mobile browsers route to Downloads/Documents. On Android, a correctly typed downloaded image is typically picked up by the system media indexer.

## Run

```bash
npm install
npm run dev
```

## OpenCV.js Note

`src/opencv.worker.js` currently has `USE_REMOTE_OPENCV = false` because remote `importScripts()` can block the worker in restricted browsers. For production, put `opencv.js` under `public/vendor/opencv.js`, switch `OPENCV_URL` to that local path, then enable `USE_REMOTE_OPENCV`.
