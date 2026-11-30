// Builds slides/glacial_lakes_talk_v2.pptx from the result files.
// Run from the repository root:  node slides/build_deck_v2.js
// Numbers on charts are read from results/*.csv; nothing is typed by hand except the
// pixel-table CV scores (results/ml_results_summary.txt, CVSUM block).

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const IMG = path.join(__dirname, "img");
const OUT = path.join(__dirname, "glacial_lakes_talk_v2.pptx");

// ------------------------------------------------------------------ data
function readCsv(file) {
  const [head, ...rows] = fs.readFileSync(path.join(ROOT, "results", file), "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return rows.map(r => { const v = r.split(","); const o = {}; cols.forEach((c, i) => { o[c] = isNaN(+v[i]) ? v[i] : +v[i]; }); return o; });
}
const comp = readCsv("comparison.csv").filter(r => r.version === "agreed");
const compOrig = readCsv("comparison.csv").filter(r => r.version === "original");
const eda = readCsv("eda_lake_medians_by_area.csv");
const get = (rows, area, model) => rows.find(r => r.area === area && r.model === model);
const r2 = x => Math.round(x * 1000) / 1000;

const AREAS = ["shigar", "chitral", "gilgit_west"];
const AREA_LABEL = { shigar: "Shigar", chitral: "Chitral", gilgit_west: "West Gilgit" };
const MODELS = ["unet", "svm", "lgbm", "rf", "xgb", "logreg"];
const MODEL_LABEL = { unet: "U-Net", svm: "SVM", lgbm: "LightGBM", rf: "Random Forest", xgb: "XGBoost", logreg: "Logistic reg." };
const PIXEL_CV = { svm: 0.902, xgb: 0.898, logreg: 0.897, lgbm: 0.894, rf: 0.886 };   // ml_results_summary.txt

// ------------------------------------------------------------------ design system
const INK = "1C2A33", DARK = "16242C", MUTED = "5E6B74", RULE = "D5DBDF", PALE = "EEF1F3";
const TEAL = "2A8C82", OCHRE = "B07A3B", SLATE = "7D8C96", GREY = "AEB7BD";
const AREA_COLOR = { shigar: SLATE, chitral: TEAL, gilgit_west: OCHRE };
const HEAD = "Franklin Gothic Demi", BODY = "Franklin Gothic Book";
const THEME = {
  name: "Glacial Lakes", headFontFace: HEAD, bodyFontFace: BODY,
  colors: { dk1: INK, lt1: "FFFFFF", dk2: DARK, lt2: PALE, accent1: TEAL, accent2: OCHRE, accent3: SLATE,
            accent4: "1F3A4D", accent5: GREY, accent6: RULE, hlink: TEAL, folHlink: SLATE },
};
const W = 13.333, H = 7.5, MX = 0.65;           // slide size and side margin (inches)

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Do glacial-lake classifiers trained in the Karakoram still work in a Hindu Kush basin?";
pres.author = "Muhammad Yousuf, Ibad Ur Rehman, Arsalan Ahmed";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.42, w: W - 2 * MX, h: 1.05, fontFace: HEAD,
        fontSize: 32, color: INK, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - MX - 0.6, y: H - 0.5, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 10, color: GREY, align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: DARK }, objects: [] });

// ------------------------------------------------------------------ helpers
// pptxgenjs applies `bullet` per paragraph, so a list's bullet is copied onto every item
const text = (slide, t, o = {}) => {
  if (Array.isArray(t) && o.bullet) { t = t.map(r => ({ text: r.text, options: { bullet: o.bullet, ...r.options } })); const { bullet, ...rest } = o; o = rest; }
  return slide.addText(t, { isTextBox: true, fontFace: BODY, fontSize: 16, color: INK, margin: 0, valign: "top", ...o });
};
const content = (title, section) => { const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section }); s.addText(title, { placeholder: "title" }); return s; };
const axisFont = { catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY, dataLabelFontFace: BODY, legendFontFace: BODY,
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  legendFontSize: 12, legendColor: INK, dataLabelFontSize: 10, dataLabelColor: INK };
const quietAxes = () => ({ valGridLine: { color: "E3E7EA", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, catAxisLineColor: "C7CED3", valAxisLineShow: false });
function caption(slide, t, x, y, w) { text(slide, t, { x, y, w, h: 0.35, fontSize: 11, color: MUTED }); }

// Titles are short and plain, the way a speaker would say them; hedges and details go into the speaker notes.

// ================================================================== 1. title
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  text(s, "Glacial Lake Detection Across Mountain Ranges", { x: MX, y: 1.45, w: 6.1, h: 1.9, fontFace: HEAD, fontSize: 38, color: "FFFFFF", lineSpacingMultiple: 0.95 });
  text(s, "Do classifiers trained in the Karakoram still work in a Hindu Kush basin?", { x: MX, y: 3.45, w: 5.9, h: 0.9, fontSize: 18, color: "C9D3D8" });
  text(s, [
    { text: "Muhammad Yousuf (23K-0690)", options: { breakLine: true } },
    { text: "Ibad Ur Rehman (23K-0517)", options: { breakLine: true } },
    { text: "Arsalan Ahmed (23K-0536)", options: { breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "Data Science, FAST-NUCES", options: { breakLine: true } },
    { text: "Instructor: Dr. Rabia Tabassum", options: {} },
  ], { x: MX, y: 4.75, w: 6, h: 2.1, fontSize: 14, color: "AFC0C8" });
  const tiles = [["shigar_243_1544_c0.png", "Shigar"], ["chitral_96_1548_c0.png", "Chitral"], ["gilgit_west_137_1554_c0.png", "West Gilgit"]];
  const tw = 1.75, gap = 0.2, x0 = W - MX - 3 * tw - 2 * gap, ty = 2.3;
  tiles.forEach(([f, name], i) => {
    const x = x0 + i * (tw + gap);
    s.addImage({ path: path.join(IMG, f), x, y: ty, w: tw, h: tw, altText: `Sentinel-2 true-colour tile, ${name}` });
    text(s, name, { x, y: ty + tw + 0.12, w: tw, h: 0.3, fontSize: 12, color: "AFC0C8" });
  });
  s.addNotes("Introduce the team. The three pictures are real Sentinel-2 tiles from our three test basins: a milky glacier lake in Shigar, a dark lake next to snow in Chitral, and clear valley lakes in west Gilgit.");
}

// ================================================================== 2. outline
{
  const s = content("Outline", "Opening");
  const items = ["Motivation", "Data and study areas", "Models and how we test them", "Results", "Conclusions"];
  items.forEach((t, i) => {
    text(s, String(i + 1), { x: MX, y: 1.75 + i * 0.82, w: 0.5, h: 0.6, fontFace: HEAD, fontSize: 24, color: TEAL });
    text(s, t, { x: MX + 0.6, y: 1.8 + i * 0.82, w: 6, h: 0.6, fontSize: 22 });
  });
  s.addImage({ path: path.join(IMG, "gilgit_west_137_1554_c0.png"), x: 8.3, y: 1.75, w: 4.35, h: 4.35, altText: "Sentinel-2 true-colour tile, west Gilgit" });
  caption(s, "West Gilgit, Sentinel-2, Sept 2020", 8.3, 6.2, 4.35);
  s.addNotes("About 15 minutes: two minutes of motivation, three on data, three on method, six on results, one to close.");
}

// ================================================================== 3. why
pres.addSection({ title: "Motivation" });
{
  const s = content("Why map glacial lakes?", "Motivation");
  s.addImage({ path: path.join(IMG, "shigar_243_1544_c0.png"), x: MX, y: 1.6, w: 4.6, h: 4.6, altText: "Sentinel-2 true-colour tile with a glacier lake, Shigar" });
  caption(s, "A glacier lake in Shigar (2.56 km wide)", MX, 6.3, 4.6);
  text(s, [
    { text: "Glacial lakes can burst and flood the villages below them (GLOFs).", options: { breakLine: true } },
    { text: "The HKH-PK-2020 inventory maps 8,808 lakes in northern Pakistan, drawn by hand from 2020 images.", options: { breakLine: true } },
    { text: "Mapping them every year needs a model that also works in valleys it was not trained on.", options: {} },
  ], { x: 6.0, y: 1.85, w: 6.6, h: 3.6, fontSize: 19, paraSpaceAfter: 20, bullet: { indent: 18 } });
  s.addNotes("GLOF = glacial lake outburst flood. Redrawing an inventory by hand is slow, so it is rarely updated. That is where machine learning could help.");
}

// ================================================================== 4. gap
{
  const s = content("Random splits vs. held-out basins", "Motivation");
  const n = 8, cell = 0.36, gy = 1.85;
  const rnd = (i, j) => ((i * 7 + j * 13 + i * j * 3) % 10) < 3;
  function grid(x, testFn) {
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      s.addShape(pres.shapes.RECTANGLE, { x: x + j * cell, y: gy + i * cell, w: cell - 0.04, h: cell - 0.04,
        fill: { color: testFn(i, j) ? OCHRE : "C9D6D4" }, line: { type: "none" } });
    }
  }
  const gx1 = 1.2, gx2 = 7.4;
  grid(gx1, rnd);
  grid(gx2, (i, j) => j >= 5);
  text(s, "What most studies do", { x: gx1, y: gy + n * cell + 0.25, w: 4.5, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, "Test pixels sit right next to training pixels.", { x: gx1, y: gy + n * cell + 0.68, w: 4.6, h: 0.5, fontSize: 15, color: MUTED });
  text(s, "What we do", { x: gx2, y: gy + n * cell + 0.25, w: 4.8, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, "Whole valleys are kept out until the final test.", { x: gx2, y: gy + n * cell + 0.68, w: 4.8, h: 0.5, fontSize: 15, color: MUTED });
  s.addShape(pres.shapes.RECTANGLE, { x: 11.0, y: 1.9, w: 0.22, h: 0.22, fill: { color: "C9D6D4" }, line: { type: "none" } });
  text(s, "training", { x: 11.32, y: 1.89, w: 1.4, h: 0.3, fontSize: 13, color: MUTED });
  s.addShape(pres.shapes.RECTANGLE, { x: 11.0, y: 2.3, w: 0.22, h: 0.22, fill: { color: OCHRE }, line: { type: "none" } });
  text(s, "test", { x: 11.32, y: 2.29, w: 1.4, h: 0.3, fontSize: 13, color: MUTED });
  s.addNotes("Studies in Pakistan (for example Passu-Batura) split pixels at random, 70/30, inside one area. Neighbouring pixels are almost copies, so a model can pass by memorising the place. We keep whole basins out of training, tuning and the choice of cut-offs.");
}

// ================================================================== 5. study areas
pres.addSection({ title: "Data" });
{
  const s = content("Study areas", "Data");
  s.addImage({ path: path.join(ROOT, "paper", "figures", "basins_overview.jpg"), x: MX, y: 1.55, w: 7.6, h: 7.6 * 358 / 750,
               altText: "Map of the study basins and the labelled lakes" });
  caption(s, "Blue dots: labelled lakes. Basemap: Google Maps.", MX, 1.55 + 7.6 * 358 / 750 + 0.1, 7.6);
  const rows = [
    ["Hunza", "training", "E8453C"],
    ["East Gilgit", "training (east part of the orange basin)", "F2A93B"],
    ["Shigar", "test A, same range", "3DAA4B"],
    ["Chitral", "test B, Hindu Kush", "8E4BAE"],
    ["West Gilgit", "test C, Hindu Raj (west part of the orange basin)", "F2A93B"],
  ];
  rows.forEach(([name, desc, col], i) => {
    const y = 1.65 + i * 0.82;
    s.addShape(pres.shapes.OVAL, { x: 8.75, y: y + 0.08, w: 0.2, h: 0.2, fill: { color: col }, line: { type: "none" } });
    text(s, [{ text: name, options: { fontFace: HEAD, fontSize: 17, breakLine: true } }, { text: desc, options: { fontSize: 13, color: MUTED } }],
         { x: 9.15, y, w: 3.6, h: 0.75 });
  });
  s.addNotes("Each area is a set of whole river basins (HydroSHEDS). Gilgit was split: its eastern part is training, its western part (next to Chitral) is only for testing. We score only land within 2 km of a mapped glacier, and remove a 5.1 km strip next to the training land.");
}

// ================================================================== 6. data
{
  const s = content("14 features per 10 m pixel", "Data");
  const cols = [
    ["Sentinel-2 (9)", ["Bands B2, B3, B4, B8, B11, B12", "NDWI, MNDWI, NDVI"]],
    ["Terrain (3)", ["Elevation", "Slope", "Hillshade"]],
    ["Sentinel-1 radar (2)", ["VV", "VH"]],
  ];
  const cw = 2.55;
  cols.forEach(([name, items], i) => {
    const x = MX + i * (cw + 0.3);
    text(s, name, { x, y: 1.85, w: cw, h: 0.45, fontFace: HEAD, fontSize: 20 });
    text(s, items.map((t, k) => ({ text: t, options: { breakLine: k < items.length - 1 } })), { x, y: 2.5, w: cw, h: 1.9, fontSize: 18, color: INK, paraSpaceAfter: 8 });
  });
  s.addShape(pres.shapes.LINE, { x: MX, y: 4.75, w: 8.2, h: 0, line: { color: RULE, width: 0.75 } });
  text(s, [
    { text: "Labels   ", options: { fontFace: HEAD } }, { text: "HKH-PK-2020 lake outlines, September 2020", options: { breakLine: true } },
    { text: "Images   ", options: { fontFace: HEAD } }, { text: "cloud-free median of August to October 2020, Google Earth Engine", options: {} },
  ], { x: MX, y: 5.0, w: 8.3, h: 1.0, fontSize: 17, paraSpaceAfter: 10 });
  s.addImage({ path: path.join(IMG, "chitral_96_1548_c0.png"), x: 9.15, y: 1.85, w: 3.55, h: 3.55, altText: "Sentinel-2 true-colour tile, Chitral" });
  caption(s, "Chitral: a lake (top left) next to snow", 9.15, 5.5, 3.55);
  s.addNotes("Hillshade uses the actual sun position of the images, so low values mark real shadow, the most common look-alike of water. The pixel models learn from a balanced table of 32,384 pixels (19,384 in the training areas); the U-Net learns from 256 x 256-pixel tiles.");
}

// ================================================================== 7. EDA
{
  const s = content("Lakes differ between basins", "Data");
  const order = ["hunza", "gilgit_east", "shigar", "chitral", "gilgit_west"];
  const lab = { hunza: "Hunza (train)", gilgit_east: "East Gilgit (train)", shigar: "Shigar", chitral: "Chitral", gilgit_west: "West Gilgit" };
  s.addChart(pres.charts.BAR, [{ name: "Median MNDWI of lake pixels", labels: order.map(a => lab[a]), values: order.map(a => r2(eda.find(r => r.area === a).MNDWI)) }], {
    x: MX, y: 1.5, w: 8.6, h: 5.0, barDir: "col", chartColors: [SLATE, SLATE, SLATE, TEAL, SLATE], barGapWidthPct: 70,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.7,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "Median MNDWI of lake pixels",
    titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  text(s, "Chitral's lakes are clear water.", { x: 9.75, y: 2.4, w: 2.95, h: 0.8, fontFace: HEAD, fontSize: 19 });
  text(s, "Shigar's look like Hunza's: small, murky ponds on glaciers.", { x: 9.75, y: 3.3, w: 2.95, h: 1.2, fontSize: 16, color: MUTED });
  s.addNotes("MNDWI is a water index from green and short-wave infrared light; higher means clearer open water. So on paper Chitral should be the hard test. Missing values were rare (0.36 % in Shigar, 0.02 % in Chitral).");
}

// ================================================================== 8. models and test
pres.addSection({ title: "Method" });
{
  const s = content("Seven models, one test", "Method");
  text(s, "Pixel models", { x: MX, y: 1.65, w: 5.2, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, [
    { text: "Logistic regression, MNDWI threshold", options: { breakLine: true } },
    { text: "Random Forest, XGBoost, LightGBM, SVM", options: { breakLine: true } },
    { text: "tuned with Optuna on 20 km blocks", options: { color: MUTED } },
  ], { x: MX, y: 2.12, w: 5.2, h: 1.4, fontSize: 16, paraSpaceAfter: 6 });
  text(s, "Image model", { x: MX, y: 3.85, w: 5.2, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, [
    { text: "U-Net (ResNet-18 encoder)", options: { breakLine: true } },
    { text: "looks at whole 256 × 256 tiles", options: { color: MUTED } },
  ], { x: MX, y: 4.32, w: 5.2, h: 1.0, fontSize: 16, paraSpaceAfter: 6 });
  const steps = [
    ["Train", "Hunza and east Gilgit"],
    ["Pick cut-offs", "on 600 training tiles"],
    ["Check labels", "before seeing any test score"],
    ["Predict", "Shigar, Chitral, west Gilgit"],
    ["Score", "same code, same pixels for all"],
  ];
  const sx = 6.6, sy = 1.7;
  steps.forEach(([h, d], i) => {
    const y = sy + i * 0.92;
    s.addText(String(i + 1), { shape: pres.shapes.OVAL, x: sx, y, w: 0.5, h: 0.5, fill: { color: i === 4 ? TEAL : "FFFFFF" },
      line: { color: TEAL, width: 1.25 }, align: "center", valign: "middle", margin: 0, fontFace: HEAD, fontSize: 15, color: i === 4 ? "FFFFFF" : TEAL });
    if (i < steps.length - 1) s.addShape(pres.shapes.LINE, { x: sx + 0.25, y: y + 0.52, w: 0, h: 0.38, line: { color: RULE, width: 1 } });
    text(s, [{ text: h + "   ", options: { fontFace: HEAD, fontSize: 16 } }, { text: d, options: { fontSize: 15, color: MUTED } }], { x: sx + 0.75, y: y + 0.1, w: 5.4, h: 0.4 });
  });
  s.addNotes("Cut-offs are chosen out-of-fold on 600 training tiles, never on a test area. The rule for removing wrong labels was agreed before any tile score was seen. Every model is scored by the same code on the same pixels, with intervals from a bootstrap over 20 km blocks.");
}

// ================================================================== 9. balanced vs real
pres.addSection({ title: "Results" });
{
  const s = content("A balanced table hides the differences", "Results");
  const ms = ["svm", "xgb", "logreg", "lgbm", "rf"];
  s.addChart(pres.charts.BAR, [
    { name: "Balanced pixel table", labels: ms.map(m => MODEL_LABEL[m]), values: ms.map(m => PIXEL_CV[m]) },
    { name: "Real tiles, Chitral", labels: ms.map(m => MODEL_LABEL[m]), values: ms.map(m => r2(get(comp, "chitral", m).f1)) },
  ], {
    x: MX, y: 1.5, w: 12.0, h: 4.7, barDir: "col", barGrouping: "clustered", chartColors: [GREY, INK], barGapWidthPct: 80,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "r", showTitle: false, ...axisFont, ...quietAxes(),
  });
  text(s, "F1 score. XGBoost was the best tree model on the table and the weakest on real tiles.", { x: MX, y: 6.35, w: 11, h: 0.45, fontSize: 15, color: MUTED });
  s.addNotes("In a 50/50 table every model separates lake from non-lake pixels well. Real land is over 99.7 % not lake, so every small false alarm counts. That is why we evaluate on whole tiles and report false-alarm area next to F1.");
}

// ================================================================== 10. main results
{
  const s = content("U-Net is best in every test basin", "Results");
  s.addChart(pres.charts.BAR, AREAS.map(a => ({ name: AREA_LABEL[a], labels: MODELS.map(m => MODEL_LABEL[m]), values: MODELS.map(m => r2(get(comp, a, m).f1)) })), {
    x: MX, y: 1.5, w: 9.0, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: AREAS.map(a => AREA_COLOR[a]), barGapWidthPct: 45,
    showValue: false, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t",
    showTitle: true, title: "F1 score on the test tiles", titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED,
    ...axisFont, ...quietAxes(),
  });
  const u = AREAS.map(a => get(comp, a, "unet"));
  text(s, "U-Net", { x: 10.0, y: 2.1, w: 2.7, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, AREAS.map((a, i) => ({ text: `${AREA_LABEL[a]}   F1 ${u[i].f1.toFixed(2)}`, options: { breakLine: i < 2 } })),
       { x: 10.0, y: 2.55, w: 2.7, h: 1.2, fontSize: 15, color: INK, paraSpaceAfter: 4 });
  text(s, "SVM is second everywhere.", { x: 10.0, y: 4.0, w: 2.7, h: 0.5, fontSize: 15, color: MUTED });
  s.addNotes(`U-Net lakes found: ${u.map((r, i) => AREA_LABEL[AREAS[i]] + " " + Math.round(r.lakes_found * 100) + " %").join(", ")}. The U-Net and SVM intervals overlap and we declared no test between them, so we do not call the U-Net significantly better than the SVM. The MNDWI threshold scores 0: snow is brighter in that index than the lakes.`);
}

// ================================================================== 11. transfer
{
  const s = content("Shigar vs. Chitral: no drop", "Results");
  s.addChart(pres.charts.LINE, MODELS.map(m => ({ name: MODEL_LABEL[m], labels: ["Shigar (same range)", "Chitral (new range)"],
      values: [r2(get(comp, "shigar", m).f1), r2(get(comp, "chitral", m).f1)] })), {
    x: 1.2, y: 1.5, w: 9.2, h: 4.75, chartColors: [TEAL, INK, SLATE, OCHRE, GREY, "8FA8A3"], lineSize: 2.25, lineDataSymbol: "circle",
    lineDataSymbolSize: 8, valAxisMinVal: 0.3, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "r",
    showTitle: true, title: "F1 score", titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  text(s, "Only Random Forest stays flat. Every other model scores higher in Chitral.", { x: 1.2, y: 6.4, w: 10.5, h: 0.45, fontSize: 15, color: MUTED });
  const gapU = get(comp, "shigar", "unet").f1 - get(comp, "chitral", "unet").f1;
  s.addNotes(`U-Net gap (Shigar minus Chitral) ${gapU.toFixed(3)}, 95 % interval -0.280 to +0.011, so it includes zero. This is one basin per condition, so it does not prove that models transfer to the Hindu Kush in general.`);
}

// ================================================================== 12. lake size
{
  const s = content("Small lakes are the weak spot", "Results");
  const sizes = [["tiny", "Tiny\n< 5,400 m²"], ["small", "Small\n5,400–20,000"], ["medium", "Medium\n20,000–100,000"], ["large", "Large\n≥ 100,000 m²"]];
  s.addChart(pres.charts.BAR, AREAS.map(a => ({ name: AREA_LABEL[a], labels: sizes.map(x => x[1]),
      values: sizes.map(([k]) => Math.round(get(comp, a, "unet")["found_" + k] * 100)) })), {
    x: MX, y: 1.5, w: 8.6, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: AREAS.map(a => AREA_COLOR[a]), barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisLabelFormatCode: "0",
    showLegend: true, legendPos: "t", showTitle: true, title: "Lakes found by the U-Net, %", titleFontFace: BODY,
    titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  const tiny = a => { const r = get(comp, a, "unet"); return Math.round(100 * r.n_tiny / r.n_lakes); };
  text(s, "How many lakes are tiny?", { x: 9.75, y: 2.1, w: 2.95, h: 0.4, fontFace: HEAD, fontSize: 17 });
  text(s, AREAS.map((a, i) => ({ text: `${AREA_LABEL[a]}   ${tiny(a)} %`, options: { breakLine: i < 2 } })),
       { x: 9.75, y: 2.6, w: 2.95, h: 1.3, fontSize: 16, paraSpaceAfter: 4 });
  text(s, "Shigar is almost all tiny lakes, so it is the hardest basin.", { x: 9.75, y: 4.15, w: 2.95, h: 1.0, fontSize: 15, color: MUTED });
  s.addNotes("In every size class the U-Net does at least as well in Chitral as in Shigar, so size explains only part of the difference (about a third, in a check done after the scores were seen). The rest fits Chitral's clearer water.");
}

// ================================================================== 13. examples
{
  const s = content("What the models actually draw", "Results");
  const rowsImg = [["shigar_243_1544", "Shigar"], ["gilgit_west_137_1554", "West Gilgit"]];
  const heads = ["Image", "Labels", "U-Net", "XGBoost", "LightGBM"];
  const pw = 1.85, pg = 0.12, px0 = MX, py0 = 1.9;
  heads.forEach((h, k) => text(s, h, { x: px0 + k * (pw + pg), y: py0 - 0.35, w: pw, h: 0.3, fontSize: 13, color: MUTED }));
  rowsImg.forEach(([tile, label], r) => {
    const y = py0 + r * (pw + 0.5);
    for (let k = 0; k < 5; k++) s.addImage({ path: path.join(IMG, `${tile}_c${k}.png`), x: px0 + k * (pw + pg), y, w: pw, h: pw, altText: `${label}, ${heads[k]}` });
    text(s, label, { x: px0, y: y + pw + 0.08, w: 3, h: 0.3, fontSize: 12, color: MUTED });
  });
  const lx = 10.6;
  [["FFFFFF", "correct"], ["E8833A", "false alarm"], ["3B7DD8", "missed"]].forEach(([c, t], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 2.0 + i * 0.45, w: 0.25, h: 0.25, fill: { color: c }, line: { color: "3A4750", width: 0.75 } });
    text(s, t, { x: lx + 0.4, y: 1.98 + i * 0.45, w: 2.5, h: 0.3, fontSize: 14, color: INK });
  });
  text(s, "Shigar: the tree models miss half of the big lake.", { x: lx, y: 3.6, w: 2.1, h: 1.2, fontSize: 15, color: MUTED });
  s.addNotes("Read across a row: the satellite image, the reference labels, then three models. The tiles were picked by a fixed rule (the most and the median number of lake pixels), not by hand. XGBoost also scatters many single-pixel false alarms.");
}

// ================================================================== 14. label audit
{
  const s = content("One label was a snowfield", "Results");
  const u0 = get(compOrig, "chitral", "unet"), u1 = get(comp, "chitral", "unet");
  text(s, [
    { text: "A 0.6 km² \"lake\" in Chitral was a steep snow slope (37°).", options: { breakLine: true } },
    { text: "It held 18 % of Chitral's lake pixels.", options: { breakLine: true } },
    { text: "We removed 8 such outlines and report every score both ways.", options: {} },
  ], { x: MX, y: 1.8, w: 5.8, h: 3.4, fontSize: 18, paraSpaceAfter: 16, bullet: { indent: 18 } });
  s.addChart(pres.charts.BAR, [{ name: "U-Net F1 in Chitral", labels: ["With the wrong label", "Without it"], values: [r2(u0.f1), r2(u1.f1)] }], {
    x: 7.1, y: 1.65, w: 5.6, h: 4.3, barDir: "bar", chartColors: [GREY, TEAL], barGapWidthPct: 60, showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 14, valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "U-Net F1 in Chitral", titleFontFace: BODY,
    titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  s.addNotes("Polygon 564: about 500 m from bottom to top and almost no water signal. The removal rule (no water visible, outline breaks what any lake must be) was agreed before any tile score was seen. Training labels were kept. The ranking of the models is the same with both label versions.");
}

// ================================================================== 15. conclusions
pres.addSection({ title: "Close" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  text(s, "Conclusions", { x: MX, y: 0.75, w: 8, h: 0.7, fontFace: HEAD, fontSize: 30, color: "FFFFFF" });
  const pts = [
    "Models trained in the Karakoram did not do worse in Chitral.",
    "The U-Net was best in all three test basins.",
    "Small lakes are still hard to find.",
    "Test on real land, not on a balanced table.",
    "Check the labels: one wrong outline moved a score by 0.07.",
  ];
  pts.forEach((p, i) => {
    text(s, String(i + 1), { x: MX, y: 1.8 + i * 0.82, w: 0.5, h: 0.6, fontFace: HEAD, fontSize: 22, color: "7FC3BA" });
    text(s, p, { x: MX + 0.6, y: 1.84 + i * 0.82, w: 7.2, h: 0.6, fontSize: 20, color: "FFFFFF" });
  });
  text(s, "Next", { x: 9.2, y: 1.85, w: 3.5, h: 0.4, fontFace: HEAD, fontSize: 17, color: "FFFFFF" });
  text(s, [
    { text: "More basins per range", options: { breakLine: true } },
    { text: "Sharper images for tiny lakes", options: { breakLine: true } },
    { text: "Lake change 2019 to 2025", options: {} },
  ], { x: 9.2, y: 2.35, w: 3.5, h: 1.6, fontSize: 15, color: "C9D3D8", paraSpaceAfter: 8 });
  s.addNotes("Limits to mention if asked: one basin per condition, labels from one inventory and only outlines of at least 5,400 m2 were checked, and the U-Net used one seed and three cross-validation groups on free hardware.");
}

// ================================================================== 16. thank you
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  text(s, "Thank you", { x: MX, y: 2.3, w: 7, h: 1.1, fontFace: HEAD, fontSize: 48, color: "FFFFFF" });
  text(s, "Questions?", { x: MX, y: 3.45, w: 7, h: 0.6, fontSize: 24, color: "C9D3D8" });
  text(s, [
    { text: "Code: github.com/Arsalan692/glacial-lake-detector", options: { breakLine: true } },
    { text: "Labels: HKH-PK-2020, doi.org/10.5281/zenodo.15476013", options: {} },
  ], { x: MX, y: 5.5, w: 8, h: 0.8, fontSize: 14, color: "AFC0C8", paraSpaceAfter: 6 });
  s.addImage({ path: path.join(IMG, "chitral_96_1548_c0.png"), x: W - MX - 3.6, y: 1.95, w: 3.6, h: 3.6, altText: "Sentinel-2 true-colour tile, Chitral" });
  s.addNotes("Likely questions: why not accuracy (over 99.7 % of pixels are not lake); why two label versions; why the MNDWI threshold scores 0; why Chitral is not harder; why XGBoost looks good in cross-validation and weak on tiles.");
}

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
