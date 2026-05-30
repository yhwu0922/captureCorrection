import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Camera, Download, FileImage, Images, Share2, Wand2 } from "lucide-react";
import "./main.css";
import {
  cloneQuad,
  defaultQuad,
  dragEdgeByLineModel,
  fitQuadToBounds,
  nearestHandle,
  orderCorners,
  snapEdgeByLineModel,
  snapPointToLines,
} from "./geometry";

const FILTERS = [
  { id: "document", label: "文件" },
  { id: "whiteboard", label: "白板" },
  { id: "business", label: "名片" },
  { id: "photo", label: "相片" }
];

function createCvClient() {
  const worker = new Worker(new URL("./opencv.worker.js", import.meta.url));
  let nextId = 1;
  const pending = new Map();

  worker.onerror = (event) => {
    for (const [, task] of pending) {
      task.reject(new Error(event.message || "OpenCV Worker 發生錯誤"));
    }
    pending.clear();
  };

  worker.onmessage = (event) => {
    const { id, ok, error, ...payload } = event.data;
    const task = pending.get(id);
    if (!task) return;
    pending.delete(id);
    ok ? task.resolve(payload) : task.reject(new Error(error));
  };

  return {
    post(type, payload) {
      const id = nextId;
      nextId += 1;
      return new Promise((resolve, reject) => {
        const timeout = window.setTimeout(() => {
          pending.delete(id);
          reject(new Error("OpenCV 載入或運算逾時，請確認網路可載入 OpenCV.js"));
        }, 45000);
        pending.set(id, {
          resolve: (value) => {
            window.clearTimeout(timeout);
            resolve(value);
          },
          reject: (error) => {
            window.clearTimeout(timeout);
            reject(error);
          }
        });
        const transfer = payload?.imageData ? [payload.imageData.data.buffer] : [];
        worker.postMessage({ id, type, ...payload }, transfer);
      });
    },
    destroy() {
      worker.terminate();
    }
  };
}

function imageDataToBitmap(imageData) {
  const canvas = new OffscreenCanvas(imageData.width, imageData.height);
  const ctx = canvas.getContext("2d");
  ctx.putImageData(imageData, 0, 0);
  return canvas.transferToImageBitmap();
}

async function fileToImageData(file, maxSide = 1800) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const width = Math.round(bitmap.width * scale);
  const height = Math.round(bitmap.height * scale);
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

async function urlToImageData(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`測試圖片載入失敗：HTTP ${response.status}`);
  }
  const blob = await response.blob();
  return fileToImageData(blob);
}

function createSampleImageData() {
  const width = 1100;
  const height = 760;
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#24282f";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#f8f6ed";
  ctx.beginPath();
  ctx.moveTo(210, 95);
  ctx.lineTo(900, 150);
  ctx.lineTo(850, 650);
  ctx.lineTo(150, 585);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 8;
  ctx.stroke();
  ctx.fillStyle = "#20242a";
  for (let i = 0; i < 9; i += 1) {
    ctx.fillRect(285, 215 + i * 42, i % 3 === 0 ? 430 : 520, 14);
  }
  ctx.fillStyle = "#1d4ed8";
  ctx.fillRect(300, 535, 190, 18);
  ctx.fillStyle = "#dc2626";
  ctx.fillRect(530, 535, 150, 18);
  return ctx.getImageData(0, 0, width, height);
}

function imageDataToBlob(imageData, type = "image/jpeg", quality = 0.94) {
  const canvas = document.createElement("canvas");
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  canvas.getContext("2d").putImageData(imageData, 0, 0);
  return new Promise((resolve) => canvas.toBlob(resolve, type, quality));
}

function getCanvasContentRect(canvas) {
  const rect = canvas.getBoundingClientRect();
  const bitmapRatio = canvas.width / canvas.height;
  const boxRatio = rect.width / rect.height;
  let width = rect.width;
  let height = rect.height;
  let left = rect.left;
  let top = rect.top;

  if (boxRatio > bitmapRatio) {
    width = rect.height * bitmapRatio;
    left = rect.left + (rect.width - width) / 2;
  } else {
    height = rect.width / bitmapRatio;
    top = rect.top + (rect.height - height) / 2;
  }

  return { left, top, width, height };
}

function cssPixelsToImagePixels(canvas, cssPixels) {
  const rect = getCanvasContentRect(canvas);
  return cssPixels * Math.max(canvas.width / rect.width, canvas.height / rect.height);
}

function drawScene(canvas, bitmap, quad, lines, snapState) {
  if (!canvas || !bitmap) return;
  const ctx = canvas.getContext("2d");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const imagePx = cssPixelsToImagePixels(canvas, 1);
  const normalLineWidth = Math.max(3 * imagePx, canvas.width / 900);
  const snapLineWidth = Math.max(6 * imagePx, normalLineWidth);
  const handleRadius = Math.max(12 * imagePx, 15);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, 0, 0);

  ctx.save();
  for (const line of lines) {
    const confidence = Math.min(1, Math.max(0.35, (line.score ?? 180) / 900));
    ctx.lineWidth = Math.max(1.2 * imagePx, 1.5);
    ctx.strokeStyle = `rgba(125,211,252,${0.18 + confidence * 0.22})`;
    ctx.shadowColor = `rgba(14,165,233,${0.18 * confidence})`;
    ctx.shadowBlur = 4 * imagePx * confidence;
    ctx.beginPath();
    ctx.moveTo(line.p1.x, line.p1.y);
    ctx.lineTo(line.p2.x, line.p2.y);
    ctx.stroke();
  }
  ctx.restore();

  const edgeList = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0]
  ];
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  edgeList.forEach(([a, b], edgeIndex) => {
    const snapOpacity = snapState.kind === "edge" && snapState.index === edgeIndex ? snapState.opacity : 0;
    const snapped = snapOpacity > 0;
    ctx.strokeStyle = snapped ? `rgba(57,255,136,${snapOpacity})` : "#f5d36b";
    ctx.lineWidth = snapped ? snapLineWidth : normalLineWidth;
    if (snapped) {
      ctx.shadowColor = `rgba(57,255,136,${snapOpacity})`;
      ctx.shadowBlur = 18 * imagePx * snapOpacity;
    } else {
      ctx.shadowBlur = 0;
    }
    ctx.beginPath();
    ctx.moveTo(quad[a].x, quad[a].y);
    ctx.lineTo(quad[b].x, quad[b].y);
    ctx.stroke();
  });
  ctx.restore();

  ctx.save();
  quad.forEach((point, index) => {
    const edgeHot = snapState.kind === "edge" && edgeList[snapState.index]?.includes(index) ? snapState.opacity : 0;
    const pointHot = snapState.kind === "point" && snapState.index === index ? snapState.opacity : 0;
    const hotOpacity = Math.max(edgeHot, pointHot);
    const isHot = hotOpacity > 0;
    ctx.fillStyle = isHot ? `rgba(57,255,136,${hotOpacity})` : "#101418";
    ctx.strokeStyle = isHot ? `rgba(57,255,136,${hotOpacity})` : "#f5d36b";
    ctx.shadowColor = isHot ? `rgba(57,255,136,${hotOpacity})` : "rgba(0,0,0,0.4)";
    ctx.shadowBlur = isHot ? 18 * imagePx * hotOpacity : 5 * imagePx;
    ctx.lineWidth = Math.max(3 * imagePx, 4);
    ctx.beginPath();
    ctx.arc(point.x, point.y, handleRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
  ctx.restore();
}

function App() {
  const cv = useMemo(() => createCvClient(), []);
  const canvasRef = useRef(null);
  const dragRef = useRef(null);
  const quadRef = useRef(null);
  const snapFadeRef = useRef(null);
  const autoLoadRef = useRef(false);
  const [sourceData, setSourceData] = useState(null);
  const [sourceBitmap, setSourceBitmap] = useState(null);
  const [resultBitmap, setResultBitmap] = useState(null);
  const [resultData, setResultData] = useState(null);
  const [quad, setQuad] = useState(null);
  const [lines, setLines] = useState([]);
  const [mode, setMode] = useState("document");
  const [busy, setBusy] = useState("等待影像");
  const [error, setError] = useState("");
  const [sourceName, setSourceName] = useState("");
  const [snapState, setSnapState] = useState({ kind: null, index: null, opacity: 0 });

  useEffect(() => () => cv.destroy(), [cv]);

  useEffect(() => {
    if (import.meta.env.PROD && "serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    } else if ("serviceWorker" in navigator) {
      navigator.serviceWorker.getRegistrations().then((registrations) => {
        registrations.forEach((registration) => registration.unregister());
      });
    }
  }, []);

  useEffect(() => {
    quadRef.current = quad;
    window.__captureCorrectionDebug = {
      quad,
      lines,
      snapState,
      sourceSize: sourceData ? { width: sourceData.width, height: sourceData.height } : null
    };
    drawScene(canvasRef.current, sourceBitmap, quad ?? [], lines, snapState);
  }, [sourceBitmap, quad, lines, snapState, sourceData]);

  const analyzeImageData = useCallback(
    async (imageData) => {
      try {
        setError("");
        setBusy("載入影像");
        setResultBitmap(null);
        setResultData(null);
        const bitmap = await imageDataToBitmap(imageData);
        const fallbackQuad = defaultQuad(imageData.width, imageData.height);
        setSourceData(imageData);
        setSourceBitmap(bitmap);
        setQuad(fallbackQuad);
        setLines([]);
        setBusy("OpenCV 邊緣偵測中");
        const analysisInput = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
        const { quad: detected, lines: houghLines } = await cv.post("analyze", { imageData: analysisInput });
        const nextQuad = detected ? orderCorners(detected) : fallbackQuad;
        setLines(houghLines ?? []);
        setQuad(nextQuad);
        setBusy(`偵測完成：${houghLines?.length ?? 0} 條強直線，可拖曳四角或四邊微調`);
      } catch (err) {
        setBusy("影像載入失敗");
        setError(err.message || "無法分析影像");
      }
    },
    [cv]
  );

  const analyzeFile = useCallback(
    async (file) => {
      if (!file) return;
      setSourceName(file.name || "上傳圖片");
      await analyzeImageData(await fileToImageData(file));
    },
    [analyzeImageData]
  );

  const loadDisplayTarget = useCallback(async () => {
    setSourceName("724739.jpg 顯示器測試");
    setBusy("載入顯示器測試圖");
    await analyzeImageData(await urlToImageData("/test-assets/724739.jpg"));
  }, [analyzeImageData]);

  useEffect(() => {
    if (autoLoadRef.current) return;
    const params = new URLSearchParams(window.location.search);
    if (params.get("displayTarget") !== "1") return;
    autoLoadRef.current = true;
    loadDisplayTarget().catch((err) => {
      setBusy("測試圖載入失敗");
      setError(err.message || "無法載入顯示器測試圖");
    });
  }, [loadDisplayTarget]);

  const loadSample = useCallback(async () => {
    setSourceName("內建範例");
    await analyzeImageData(createSampleImageData());
  }, [analyzeImageData]);

  const canvasPoint = useCallback((event) => {
    const canvas = canvasRef.current;
    const rect = getCanvasContentRect(canvas);
    return {
      x: Math.max(0, Math.min(canvas.width, ((event.clientX - rect.left) / rect.width) * canvas.width)),
      y: Math.max(0, Math.min(canvas.height, ((event.clientY - rect.top) / rect.height) * canvas.height))
    };
  }, []);

  const onPointerDown = useCallback(
    (event) => {
      const currentQuad = quadRef.current;
      if (!currentQuad) return;
      const point = canvasPoint(event);
      const target = nearestHandle(point, currentQuad, cssPixelsToImagePixels(canvasRef.current, 44));
      if (!target) return;
      event.preventDefault();
      if (snapFadeRef.current) cancelAnimationFrame(snapFadeRef.current);
      event.currentTarget.setPointerCapture(event.pointerId);
      dragRef.current = { target, startPoint: point, startQuad: cloneQuad(currentQuad) };
      setSnapState({ kind: null, index: null, opacity: 0 });
    },
    [canvasPoint, quad]
  );

  const onPointerMove = useCallback(
    (event) => {
      const currentQuad = quadRef.current;
      if (!dragRef.current || !currentQuad || !sourceData) return;
      event.preventDefault();
      const point = canvasPoint(event);
      const { target, startPoint, startQuad } = dragRef.current;
      const dx = point.x - startPoint.x;
      const dy = point.y - startPoint.y;
      let next = cloneQuad(currentQuad);

      if (target.type === "corner") {
        const snapped = snapPointToLines(point, lines, cssPixelsToImagePixels(canvasRef.current, 15));
        next = cloneQuad(startQuad);
        next[target.index] = snapped.point;
        setSnapState(snapped.snapped ? { kind: "point", index: target.index, opacity: 1 } : { kind: null, index: null, opacity: 0 });
      } else {
        const movedQuad = dragEdgeByLineModel(startQuad, target.index, dx, dy);
        const snapped = snapEdgeByLineModel(startQuad, movedQuad, target.index, lines, cssPixelsToImagePixels(canvasRef.current, 15));
        next = snapped.quad;
        setSnapState(snapped.snapped ? { kind: "edge", index: target.index, opacity: 1 } : { kind: null, index: null, opacity: 0 });
      }

      const bounded = fitQuadToBounds(next, sourceData.width, sourceData.height);
      quadRef.current = bounded;
      setQuad(bounded);
    },
    [canvasPoint, lines, sourceData]
  );

  const endDrag = useCallback(() => {
    dragRef.current = null;
    const start = performance.now();
    const animate = (now) => {
      const opacity = Math.max(0, 1 - (now - start) / 480);
      setSnapState((current) => {
        if (!current.kind) return current;
        return { ...current, opacity };
      });
      if (opacity > 0) {
        snapFadeRef.current = requestAnimationFrame(animate);
      } else {
        setSnapState({ kind: null, index: null, opacity: 0 });
      }
    };
    snapFadeRef.current = requestAnimationFrame(animate);
  }, []);

  const processImage = useCallback(async () => {
    if (!sourceData || !quad) return;
    try {
      setError("");
      setBusy("透視校正中");
      const warpInput = new ImageData(new Uint8ClampedArray(sourceData.data), sourceData.width, sourceData.height);
      const { imageData: warped } = await cv.post("warp", { imageData: warpInput, quad });
      setBusy("濾鏡優化中");
      const { imageData: enhanced } = await cv.post("enhance", { imageData: warped, mode });
      setResultData(enhanced);
      setResultBitmap(await imageDataToBitmap(enhanced));
      setBusy("完成");
    } catch (err) {
      setBusy("處理失敗");
      setError(err.message || "無法裁切優化");
    }
  }, [cv, mode, quad, sourceData]);

  const download = useCallback(async () => {
    if (!resultData) return;
    const blob = await imageDataToBlob(resultData);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `capture-${Date.now()}.jpg`;
    a.click();
    URL.revokeObjectURL(url);
  }, [resultData]);

  const share = useCallback(async () => {
    if (!resultData) return;
    const blob = await imageDataToBlob(resultData);
    const file = new File([blob], "capture.jpg", { type: "image/jpeg" });
    if (navigator.canShare?.({ files: [file] })) {
      await navigator.share({ files: [file], title: "Capture Correction" });
    } else {
      await download();
    }
  }, [download, resultData]);

  return (
    <main className="min-h-screen bg-[#101418] text-slate-50">
      <section className="mx-auto flex min-h-screen w-full max-w-6xl flex-col gap-4 px-4 py-4 sm:px-6">
        <header className="flex items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold tracking-normal">Capture Correction</h1>
            <p className="text-sm text-slate-300">{busy}</p>
            {error ? <p className="max-w-[72ch] text-sm text-rose-300">{error}</p> : null}
          </div>
          <div className="flex items-center gap-2">
            <button className="inline-flex h-11 items-center gap-2 rounded-md border border-white/10 bg-white/10 px-4 text-sm font-semibold text-slate-50" onClick={loadSample}>
              <Images size={18} />
              範例
            </button>
            <button className="inline-flex h-11 items-center gap-2 rounded-md border border-sky-300/30 bg-sky-300/10 px-4 text-sm font-semibold text-sky-50" onClick={loadDisplayTarget}>
              <FileImage size={18} />
              顯示器測試
            </button>
            <label className="inline-flex h-11 items-center gap-2 rounded-md bg-emerald-400 px-4 text-sm font-semibold text-slate-950 shadow-lg shadow-emerald-950/25">
              <Camera size={18} />
              拍照/上傳
              <input className="sr-only" type="file" accept="image/*" capture="environment" onChange={(event) => analyzeFile(event.target.files?.[0])} />
            </label>
          </div>
        </header>

        <div className="grid flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="canvas-shell min-h-[52vh] overflow-hidden rounded-lg border border-white/10 bg-black/35">
            {sourceBitmap && quad ? (
              <canvas
                ref={canvasRef}
                className="block h-full max-h-[78vh] w-full object-contain"
                data-quad={JSON.stringify(quad)}
                data-lines={lines.length}
                data-snap-kind={snapState.kind ?? ""}
                data-snap-index={snapState.index ?? ""}
                data-snap-opacity={snapState.opacity}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={endDrag}
                onPointerCancel={endDrag}
              />
            ) : (
              <div className="flex h-full min-h-[52vh] items-center justify-center px-6 text-center text-slate-300">
                <div>
                  <FileImage className="mx-auto mb-4 text-slate-400" size={44} />
                  <p>選擇一張文件、白板、名片或照片開始。</p>
                </div>
              </div>
            )}
          </div>

          <aside className="glass-panel rounded-lg p-4">
            <div className="mb-4 rounded-md border border-white/10 bg-white/[0.06] p-3 text-xs text-slate-300">
              <div className="flex justify-between gap-3">
                <span>目前影像</span>
                <span className="max-w-[13rem] truncate text-right text-slate-100">{sourceName || "尚未載入"}</span>
              </div>
              <div className="mt-2 flex justify-between">
                <span>強直線</span>
                <span className="text-slate-100">{lines.length}</span>
              </div>
              <div className="mt-2">
                <span>四角座標</span>
                <div className="mt-1 grid grid-cols-2 gap-1 font-mono text-[11px] leading-4 text-slate-100">
                  {(quad ?? []).map((point, index) => (
                    <span key={index}>
                      P{index + 1}: {Math.round(point.x)}, {Math.round(point.y)}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-4 gap-2 lg:grid-cols-2">
              {FILTERS.map((filter) => (
                <button
                  key={filter.id}
                  className={`h-10 rounded-md border text-sm ${mode === filter.id ? "border-emerald-300 bg-emerald-300 text-slate-950" : "border-white/10 bg-white/10 text-slate-100"}`}
                  onClick={() => setMode(filter.id)}
                >
                  {filter.label}
                </button>
              ))}
            </div>

            <button
              className="mt-4 inline-flex h-11 w-full items-center justify-center gap-2 rounded-md bg-slate-100 font-semibold text-slate-950 disabled:cursor-not-allowed disabled:opacity-45"
              disabled={!sourceData || !quad}
              onClick={processImage}
            >
              <Wand2 size={18} />
              裁切並優化
            </button>

            <div className="mt-4 overflow-hidden rounded-lg border border-white/10 bg-black/25">
              {resultBitmap ? (
                <canvas
                  className="block w-full"
                  width={resultBitmap.width}
                  height={resultBitmap.height}
                  ref={(node) => {
                    if (!node) return;
                    const ctx = node.getContext("2d");
                    ctx.clearRect(0, 0, node.width, node.height);
                    ctx.drawImage(resultBitmap, 0, 0);
                  }}
                />
              ) : (
                <div className="flex aspect-[3/4] items-center justify-center px-4 text-center text-sm text-slate-400">處理結果會出現在這裡</div>
              )}
            </div>

            <div className="mt-4 grid grid-cols-2 gap-2">
              <button
                className="inline-flex h-11 items-center justify-center gap-2 rounded-md border border-white/10 bg-white/10 disabled:cursor-not-allowed disabled:opacity-45"
                disabled={!resultData}
                onClick={share}
              >
                <Share2 size={18} />
                分享
              </button>
              <button
                className="inline-flex h-11 items-center justify-center gap-2 rounded-md border border-white/10 bg-white/10 disabled:cursor-not-allowed disabled:opacity-45"
                disabled={!resultData}
                onClick={download}
              >
                <Download size={18} />
                儲存
              </button>
            </div>
          </aside>
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
