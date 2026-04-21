import { useState, useRef, useCallback, useEffect } from "react";

const W = 440, H = 440;
const PAD = 34;
const LR = 0.12;
const EPOCH_DELAY = 50;

function rand(a, b) { return Math.random() * (b - a) + a; }
function sigmoid(x) {
  const c = Math.max(-30, Math.min(30, x));
  return 1 / (1 + Math.exp(-c));
}

function toCanvas(px, py) {
  return [PAD + px / 10 * (W - 2 * PAD), H - PAD - py / 10 * (H - 2 * PAD)];
}
function fromCanvas(cx, cy) {
  return [
    ((cx - PAD) / (W - 2 * PAD)) * 10,
    ((H - PAD - cy) / (H - 2 * PAD)) * 10,
  ];
}

const PRESETS = {
  linear: {
    label: "Linearly Separable",
    data: () => [
      ...[...Array(10)].map(() => ({ x: rand(1, 4), y: rand(5, 9), c: 0 })),
      ...[...Array(10)].map(() => ({ x: rand(5, 9), y: rand(1, 5), c: 1 })),
    ],
  },
  cluster: {
    label: "Two Clusters",
    data: () => [
      ...[...Array(10)].map(() => ({ x: rand(1, 4), y: rand(1, 4), c: 0 })),
      ...[...Array(10)].map(() => ({ x: rand(6, 9), y: rand(6, 9), c: 1 })),
    ],
  },
  mixed: {
    label: "Overlapping",
    data: () => [
      ...[...Array(8)].map(() => ({ x: rand(2, 6), y: rand(4, 8), c: 0 })),
      ...[...Array(8)].map(() => ({ x: rand(4, 8), y: rand(2, 6), c: 1 })),
    ],
  },
};

function SigmoidCurve({ points, w1, w2, bias }) {
  const SW = 280, SH = 140;
  const PADX = 30, PADY = 18;
  const zMin = -6, zMax = 6;
  const toX = (z) => PADX + (z - zMin) / (zMax - zMin) * (SW - 2 * PADX);
  const toY = (p) => SH - PADY - p * (SH - 2 * PADY);

  let d = "";
  for (let i = 0; i <= 100; i++) {
    const z = zMin + (i / 100) * (zMax - zMin);
    d += (i === 0 ? "M" : "L") + toX(z).toFixed(1) + "," + toY(sigmoid(z)).toFixed(1) + " ";
  }

  return (
    <svg viewBox={`0 0 ${SW} ${SH}`} style={{ width: "100%", display: "block", background: "#0b1225", borderRadius: 6 }}>
      <line x1={toX(0)} y1={PADY} x2={toX(0)} y2={SH - PADY} stroke="#1f2937" strokeWidth="1" strokeDasharray="2 3" />
      <line x1={PADX} y1={toY(0.5)} x2={SW - PADX} y2={toY(0.5)} stroke="#1f2937" strokeWidth="1" strokeDasharray="2 3" />
      <text x={toX(0)} y={SH - 5} textAnchor="middle" fill="#64748b" fontSize="8" fontFamily="'JetBrains Mono',monospace">z=0</text>
      <text x={PADX - 4} y={toY(0.5) + 3} textAnchor="end" fill="#64748b" fontSize="8" fontFamily="'JetBrains Mono',monospace">0.5</text>
      <text x={PADX - 4} y={toY(1) + 4} textAnchor="end" fill="#64748b" fontSize="8" fontFamily="'JetBrains Mono',monospace">1</text>
      <text x={PADX - 4} y={toY(0) + 3} textAnchor="end" fill="#64748b" fontSize="8" fontFamily="'JetBrains Mono',monospace">0</text>
      <path d={d} fill="none" stroke="#fbbf24" strokeWidth="1.5" />
      {points.map((p, i) => {
        const z = Math.max(zMin, Math.min(zMax, w1 * p.x + w2 * p.y + bias));
        const prob = sigmoid(z);
        const col = p.c === 0 ? "#38bdf8" : "#fb923c";
        return <circle key={i} cx={toX(z)} cy={toY(prob)} r={2.8} fill={col} opacity={0.85} />;
      })}
      <text x={SW - 6} y={12} textAnchor="end" fill="#94a3b8" fontSize="9" fontFamily="'JetBrains Mono',monospace">σ(z) = 1/(1+e⁻ᶻ)</text>
    </svg>
  );
}

function LossContour({ points, w1, w2, bias, history }) {
  const CW = 260, CH = 260;
  const PADC = 24;
  const wMin = -3, wMax = 3;
  const GRID = 32;
  const toX = (w) => PADC + (w - wMin) / (wMax - wMin) * (CW - 2 * PADC);
  const toY = (w) => CH - PADC - (w - wMin) / (wMax - wMin) * (CH - 2 * PADC);

  const cells = [];
  if (points.length > 0) {
    for (let i = 0; i < GRID; i++) {
      for (let j = 0; j < GRID; j++) {
        const wa = wMin + (i + 0.5) / GRID * (wMax - wMin);
        const wb = wMin + (j + 0.5) / GRID * (wMax - wMin);
        let loss = 0;
        for (const pt of points) {
          const z = wa * pt.x + wb * pt.y + bias;
          const p = sigmoid(z);
          loss += -(pt.c * Math.log(p + 1e-9) + (1 - pt.c) * Math.log(1 - p + 1e-9));
        }
        loss /= points.length;
        const t = Math.min(1, loss / 1.8);
        const r = Math.round(40 + t * 200);
        const g = Math.round(60 + t * 20);
        const b = Math.round(160 - t * 90);
        const [cx, cy] = [toX(wa), toY(wb)];
        const cw = (CW - 2 * PADC) / GRID + 0.8;
        const ch = (CH - 2 * PADC) / GRID + 0.8;
        cells.push(<rect key={`${i}-${j}`} x={cx - cw / 2} y={cy - ch / 2} width={cw} height={ch} fill={`rgba(${r},${g},${b},0.55)`} />);
      }
    }
  }

  const trajectory = history.length > 1
    ? history.map((h, i) => `${i === 0 ? "M" : "L"}${toX(h.w1).toFixed(1)},${toY(h.w2).toFixed(1)}`).join(" ")
    : "";

  return (
    <svg viewBox={`0 0 ${CW} ${CH}`} style={{ width: "100%", display: "block", background: "#0b1225", borderRadius: 6 }}>
      {cells}
      <line x1={PADC} y1={toY(0)} x2={CW - PADC} y2={toY(0)} stroke="#334155" strokeWidth="0.5" />
      <line x1={toX(0)} y1={PADC} x2={toX(0)} y2={CH - PADC} stroke="#334155" strokeWidth="0.5" />
      {trajectory && <path d={trajectory} fill="none" stroke="#34d399" strokeWidth="1.2" opacity="0.9" />}
      <circle cx={toX(Math.max(wMin, Math.min(wMax, w1)))} cy={toY(Math.max(wMin, Math.min(wMax, w2)))} r={4.5} fill="#34d399" stroke="#0b1225" strokeWidth="1.5" />
      <text x={CW - 6} y={toY(0) - 3} textAnchor="end" fill="#64748b" fontSize="8" fontFamily="'JetBrains Mono',monospace">w₁</text>
      <text x={toX(0) + 4} y={14} fill="#64748b" fontSize="8" fontFamily="'JetBrains Mono',monospace">w₂</text>
      <text x={CW / 2} y={CH - 5} textAnchor="middle" fill="#94a3b8" fontSize="9" fontFamily="'JetBrains Mono',monospace">–log-likelihood over (w₁, w₂)</text>
    </svg>
  );
}

function btn(active, color) {
  return {
    background: active ? color : "#1e293b",
    color: active ? "#0b1225" : "#e2e8f0",
    border: `1px solid ${active ? color : "#334155"}`,
    borderRadius: 4,
    padding: "5px 12px",
    fontSize: 11,
    fontFamily: "'JetBrains Mono',monospace",
    cursor: "pointer",
    fontWeight: active ? 600 : 400,
  };
}

export default function App() {
  const [points, setPoints] = useState([]);
  const [activeClass, setActiveClass] = useState(0);
  const [w1, setW1] = useState(() => rand(-0.5, 0.5));
  const [w2, setW2] = useState(() => rand(-0.5, 0.5));
  const [bias, setBias] = useState(() => rand(-0.5, 0.5));
  const [training, setTraining] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [nll, setNll] = useState(null);
  const [accuracy, setAccuracy] = useState(null);
  const [wHistory, setWHistory] = useState([]);
  const [lossHistory, setLossHistory] = useState([]);
  const trainRef = useRef(false);
  const weightsRef = useRef({ w1, w2, bias });
  useEffect(() => { weightsRef.current = { w1, w2, bias }; }, [w1, w2, bias]);

  const handleCanvasClick = useCallback((e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = W / rect.width;
    const scaleY = H / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    const [px, py] = fromCanvas(cx, cy);
    if (px < 0 || px > 10 || py < 0 || py > 10) return;
    setPoints((p) => [...p, { x: px, y: py, c: activeClass }]);
  }, [activeClass]);

  const resetWeights = () => {
    setW1(rand(-0.5, 0.5));
    setW2(rand(-0.5, 0.5));
    setBias(rand(-0.5, 0.5));
    setEpoch(0); setNll(null); setAccuracy(null);
    setWHistory([]); setLossHistory([]);
  };

  const reset = () => {
    trainRef.current = false;
    setTraining(false);
    setPoints([]);
    resetWeights();
  };

  const loadPreset = (key) => {
    trainRef.current = false;
    setTraining(false);
    setPoints(PRESETS[key].data());
    resetWeights();
  };

  const trainStep = useCallback(() => {
    if (!trainRef.current) return;
    setPoints((pts) => {
      if (pts.length < 2) { trainRef.current = false; setTraining(false); return pts; }
      let { w1: cw1, w2: cw2, bias: cb } = weightsRef.current;
      let loss = 0;
      let correct = 0;
      let dw1 = 0, dw2 = 0, db = 0;
      for (const p of pts) {
        const z = cw1 * p.x + cw2 * p.y + cb;
        const pred = sigmoid(z);
        const err = pred - p.c;
        dw1 += err * p.x;
        dw2 += err * p.y;
        db += err;
        loss += -(p.c * Math.log(pred + 1e-9) + (1 - p.c) * Math.log(1 - pred + 1e-9));
        if ((pred >= 0.5 ? 1 : 0) === p.c) correct++;
      }
      const n = pts.length;
      cw1 -= LR * dw1 / n;
      cw2 -= LR * dw2 / n;
      cb -= LR * db / n;
      setW1(cw1); setW2(cw2); setBias(cb);
      const avg = loss / n;
      setNll(avg);
      setAccuracy(correct / n);
      setEpoch((e) => e + 1);
      setWHistory((h) => {
        const next = [...h, { w1: cw1, w2: cw2 }];
        return next.length > 300 ? next.slice(-300) : next;
      });
      setLossHistory((h) => {
        const next = [...h, avg];
        return next.length > 140 ? next.slice(-140) : next;
      });
      return pts;
    });
    setTimeout(trainStep, EPOCH_DELAY);
  }, []);

  const toggleTrain = () => {
    if (training) { trainRef.current = false; setTraining(false); }
    else { trainRef.current = true; setTraining(true); setTimeout(trainStep, EPOCH_DELAY); }
  };

  const linePoints = (() => {
    if (Math.abs(w2) < 1e-8 && Math.abs(w1) < 1e-8) return null;
    const pts = [];
    if (Math.abs(w2) > 1e-8) {
      for (let xi = -1; xi <= 11; xi += 0.5) {
        const yi = -(w1 * xi + bias) / w2;
        pts.push(toCanvas(xi, yi));
      }
    } else {
      const xb = -bias / w1;
      pts.push(toCanvas(xb, -1));
      pts.push(toCanvas(xb, 11));
    }
    return pts;
  })();

  const GRID = 30;
  const bgCells = [];
  for (let i = 0; i < GRID; i++) {
    for (let j = 0; j < GRID; j++) {
      const px = (i + 0.5) / GRID * 10;
      const py = (j + 0.5) / GRID * 10;
      const z = w1 * px + w2 * py + bias;
      const prob = sigmoid(z);
      const [cx, cy] = toCanvas(px, py);
      const cw = (W - 2 * PAD) / GRID;
      const ch = (H - 2 * PAD) / GRID;
      const color = prob >= 0.5
        ? `rgba(251,146,60,${0.08 + (prob - 0.5) * 0.42})`
        : `rgba(56,189,248,${0.08 + (0.5 - prob) * 0.42})`;
      bgCells.push(
        <rect key={`${i}-${j}`} x={cx - cw / 2} y={cy - ch / 2} width={cw} height={ch} fill={color} />
      );
    }
  }

  const lossChart = lossHistory.length > 1 ? (() => {
    const maxL = Math.max(...lossHistory, 0.01);
    const cw = 260, ch = 50;
    const step = cw / (lossHistory.length - 1);
    const d = lossHistory.map((v, i) => {
      const x = i * step;
      const y = ch - (v / maxL) * (ch - 4) - 2;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return (
      <svg viewBox={`0 0 ${cw} ${ch}`} style={{ width: "100%", height: 50, display: "block" }}>
        <path d={d} fill="none" stroke="#f472b6" strokeWidth="1.5" />
      </svg>
    );
  })() : null;

  const font = "'JetBrains Mono', 'Fira Code', 'SF Mono', monospace";
  const panel = { background: "#11162a", borderRadius: 8, padding: 12, border: "1px solid #1e293b" };

  return (
    <div style={{ minHeight: "100vh", background: "#0c0f1a", color: "#e2e8f0", fontFamily: font, padding: 18 }}>
      <div style={{ maxWidth: 1180, margin: "0 auto" }}>
        <header style={{ marginBottom: 16 }}>
          <h1 style={{ fontSize: 22, fontWeight: 500, letterSpacing: "0.5px" }}>Logistic Regression · 2D</h1>
          <p style={{ color: "#94a3b8", fontSize: 12, marginTop: 4, lineHeight: 1.5 }}>
            Binary classifier: p(y=1 | x) = σ(w₁x₁ + w₂x₂ + b). Click the plane to add points, pick a class, then train by minimizing average –log-likelihood (BCE).
          </p>
        </header>
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) 320px", gap: 18 }}>
          <div style={panel}>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              style={{ width: "100%", display: "block", cursor: "crosshair" }}
              onClick={handleCanvasClick}
            >
              <rect x={0} y={0} width={W} height={H} fill="#0b1225" />
              {bgCells}
              {[...Array(11)].map((_, i) => {
                const [x1, y1] = toCanvas(i, 0);
                const [x2, y2] = toCanvas(i, 10);
                return <line key={`gx${i}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#1e293b" strokeWidth="0.5" />;
              })}
              {[...Array(11)].map((_, i) => {
                const [x1, y1] = toCanvas(0, i);
                const [x2, y2] = toCanvas(10, i);
                return <line key={`gy${i}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#1e293b" strokeWidth="0.5" />;
              })}
              {linePoints && (
                <polyline
                  points={linePoints.map(([x, y]) => `${x},${y}`).join(" ")}
                  fill="none"
                  stroke="#fde047"
                  strokeWidth="1.7"
                  strokeDasharray="6 4"
                />
              )}
              {points.map((p, i) => {
                const [cx, cy] = toCanvas(p.x, p.y);
                const col = p.c === 0 ? "#38bdf8" : "#fb923c";
                return (
                  <g key={i}>
                    <circle cx={cx} cy={cy} r={7} fill={col} opacity={0.25} />
                    <circle cx={cx} cy={cy} r={4} fill={col} stroke="#0b1225" strokeWidth="1" />
                  </g>
                );
              })}
            </svg>
            <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap", alignItems: "center" }}>
              <button onClick={() => setActiveClass(0)} style={btn(activeClass === 0, "#38bdf8")}>Class 0</button>
              <button onClick={() => setActiveClass(1)} style={btn(activeClass === 1, "#fb923c")}>Class 1</button>
              <button onClick={toggleTrain} style={btn(training, "#34d399")}>{training ? "Stop" : "Train"}</button>
              <button onClick={reset} style={btn(false, "#64748b")}>Reset</button>
              <select
                onChange={(e) => { if (e.target.value) loadPreset(e.target.value); }}
                defaultValue=""
                style={{ background: "#1e293b", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 4, padding: "5px 10px", fontFamily: font, fontSize: 11 }}
              >
                <option value="">Presets…</option>
                {Object.entries(PRESETS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
              </select>
              <span style={{ color: "#64748b", fontSize: 10, marginLeft: "auto" }}>{points.length} pts</span>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={panel}>
              <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 6 }}>sigmoid · z → p</div>
              <SigmoidCurve points={points} w1={w1} w2={w2} bias={bias} />
            </div>
            <div style={panel}>
              <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 6 }}>weight space · trajectory</div>
              <LossContour points={points} w1={w1} w2={w2} bias={bias} history={wHistory} />
            </div>
            <div style={panel}>
              <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 8 }}>metrics</div>
              <div style={{ fontSize: 11, lineHeight: 1.75 }}>
                <div>epoch: <span style={{ color: "#e2e8f0" }}>{epoch}</span></div>
                <div>–log-likelihood: <span style={{ color: "#f472b6" }}>{nll == null ? "–" : nll.toFixed(4)}</span></div>
                <div>accuracy: <span style={{ color: "#34d399" }}>{accuracy == null ? "–" : (accuracy * 100).toFixed(1) + "%"}</span></div>
                <div style={{ marginTop: 4 }}>w₁: <span style={{ color: "#67e8f9" }}>{w1.toFixed(3)}</span></div>
                <div>w₂: <span style={{ color: "#67e8f9" }}>{w2.toFixed(3)}</span></div>
                <div>b: <span style={{ color: "#fbbf24" }}>{bias.toFixed(3)}</span></div>
              </div>
              {lossChart && <div style={{ marginTop: 8 }}>{lossChart}</div>}
            </div>
          </div>
        </div>
        <footer style={{ marginTop: 18, color: "#475569", fontSize: 10, textAlign: "center" }}>
          batch gradient descent · binary cross-entropy · lr = {LR}
        </footer>
      </div>
    </div>
  );
}
