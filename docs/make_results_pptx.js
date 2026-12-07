// Results slides as .pptx with native (editable) bar charts: variants A, B, C, D.
// Run: NODE_PATH=<dir with pptxgenjs> node docs/make_results_pptx.js  -> docs/results_slide_{a,b,c,d}.pptx
// Numbers match docs/make_results_plot.py (sources listed there).
const pptxgen = require("pptxgenjs");

const models = ["Baseline", "DAC LoRA", "EnCodec LoRA", "DAC two-stage", "Projector-only DAC",
  "Projector-only DAC + heads *", "ABX pilot (caption-only)", "ABX pilot (caption + ABX)"];
const M = {
  type: { title: "Artifact-type accuracy (%)", sub: "% of descriptions naming\nthe correct processing type", unit: 10,
    vals: [9, 45, 39, 32, 39, 25, 34, 36], c: "E0AC88", hi: "A64B1F", best: "max", fmt: "0", max: 50,
    note: "Artifact-type accuracy: the share of descriptions that name the processing actually applied (TM and UN never appear in training)." },
  mae: { title: "Severity rating MAE ↓", sub: "|model rating − listeners' mean|\nin MUSHRA points (0–100)\none listener 12.1 · guess the mean 25.9", unit: 5,
    vals: [26.2, 25.1, 25.3, 27.4, 25.1, 24.0, 25.1, 24.5], c: "8898B5", hi: null, fmt: "0.0", max: 30,
    note: "Severity rating MAE: how many MUSHRA points (0–100) the model's 1–5 severity rating, mapped onto that scale, is off from the listeners' average (lower is better)." },
  sevrank: { title: "Severity ranking accuracy", sub: "how often the 1–5 rating orders\nclips as listeners do\nchance 0.5 · one listener 0.93", unit: 0.25,
    vals: [.397, .636, .619, .736, .547, .535, .721, .705], c: "8898B5", hi: "1B2A52", best: "max", fmt: "0.000", max: 1,
    note: "Severity ranking accuracy: how often the model's 1–5 severity rating puts two degraded versions of the same clip in the same order as the listeners (chance 0.5)." },
  bert: { title: "BERTScore F1", sub: "description vs. a reference\ncaption built from metadata", unit: 0.1,
    vals: [.358, .403, .391, .372, .378, .169, .374, .371], c: "90BAB2", hi: "2A6356", best: "max", fmt: "0.000", max: 0.5,
    note: "BERTScore F1: how close in meaning the description is to a reference sentence built from the pair's processing type and listener-rated severity." },
  // eval/odaq/objective/clap_share.csv: share of the 140 processed pairs (identical controls excluded) with CLAP delta > 0
  clap: { title: "CLAP match rate (%)", sub: "% of pairs where the description fits the\ndegraded clip better than the reference\nchance 50",
    vals: [69.3, 62.1, 73.6, 73.6, 58.6, 64.3, 74.3, 73.6], c: "B3A3CC", hi: "4E3A7A", best: "max", fmt: "0.0", max: 100, unit: 25,
    note: "CLAP match rate: CLAP scores how well a sentence fits a sound; this is the share of pairs where the description fits the degraded clip better than the clean reference (chance 50%)." },
};
const FOOT = "* Projector-only DAC + heads gives no usable 1–5 rating on about half the pairs, so its severity score covers only those it rated.";

function build(tag, keys) {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };
  const s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText("Results", { x: 0.5, y: 0.25, w: 6, h: 0.8, fontSize: 40, bold: true, color: "E8692C", margin: 0, isTextBox: true });

  const n = keys.length, left = 0.4, right = 0.4, gap = 0.25, labelW = 2.2;
  const panelW = (13.333 - left - right - labelW - gap * (n - 1)) / n;
  const chartY = 2.1, chartH = 3.45;
  keys.forEach((k, i) => {
    const m = M[k];
    const first = i === 0;
    const px = left + labelW + i * (panelW + gap);           // where this panel's bars start
    const cx = first ? left : px, cw = first ? labelW + panelW : panelW;
    s.addText(m.title, { x: px - 0.1, y: 0.85, w: panelW + 0.2, h: 0.62, valign: "bottom", fontSize: n === 4 ? 13.5 : 17, bold: true, color: "1B2433",
      align: "center", margin: 0, isTextBox: true });
    s.addText(m.sub, { x: px - 0.1, y: 1.5, w: panelW + 0.2, h: 0.55, fontSize: 10, color: "555555",
      align: "center", valign: "top", margin: 0, isTextBox: true });
    const best = m.best === "max" ? Math.max(...m.vals) : Math.min(...m.vals);
    const colors = m.vals.map(v => (m.hi && v === best ? m.hi : m.c)).reverse();
    s.addChart(pres.charts.BAR, [{ name: m.title, labels: models.slice().reverse(), values: m.vals.slice().reverse() }], {
      x: cx, y: chartY, w: cw, h: chartH, barDir: "bar", barGapWidthPct: 70,
      chartColors: colors, showLegend: false, showTitle: false,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: m.fmt, dataLabelFontSize: 10,
      dataLabelColor: "222222", dataLabelFontFace: "Arial",
      valAxisMinVal: 0, valAxisMaxVal: m.max, valAxisMajorUnit: m.unit, valAxisLabelFontSize: 9, valAxisLabelColor: "555555",
      valAxisLabelFontFace: "Arial", valAxisLabelFormatCode: m.unit < 1 ? (m.unit === 0.25 ? "0.00" : "0.0") : "0",
      valGridLine: { style: "none" }, catGridLine: { style: "none" },
      catAxisHidden: !first, catAxisLabelFontSize: 11, catAxisLabelColor: "222222", catAxisLabelFontFace: "Arial",
      catAxisLineColor: "888888", valAxisLineColor: "888888",
      objectName: `${k} chart`,
    });
  });

  const notes = keys.map(k => ({ text: M[k].note, options: { bullet: true, breakLine: true } }));
  if (keys.includes("mae") || keys.includes("sevrank")) notes.push({ text: FOOT, options: { fontSize: 10, color: "555555" } });
  else notes[notes.length - 1].options.breakLine = false;
  s.addText(notes, { x: 0.5, y: 5.7, w: 12.3, h: 1.6, fontSize: 12, color: "222222", valign: "top",
    paraSpaceAfter: 3, margin: 0, isTextBox: true });
  return pres.writeFile({ fileName: `docs/results_slide_${tag}.pptx` });
}

(async () => {
  await build("a", ["type", "mae", "clap"]);
  await build("b", ["type", "sevrank", "bert", "clap"]);
  await build("c", ["type", "mae", "bert", "clap"]);
  await build("d", ["type", "sevrank", "clap"]);
  console.log("done");
})();
