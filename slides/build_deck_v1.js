// Builds slides/glacial_lakes_talk_v1.pptx from the result files.
// Run from the repository root:  node slides/build_deck_v1.js
// Numbers on charts are read from results/*.csv; nothing is typed by hand except the
// pixel-table CV scores (results/ml_results_summary.txt, CVSUM block).

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const IMG = path.join(__dirname, "img");
const OUT = path.join(__dirname, "glacial_lakes_talk_v1.pptx");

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
        fontSize: 28, color: INK, valign: "top", align: "left", margin: 0 }, text: "" } },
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

// ================================================================== 1. title
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
  text(s, "Do glacial-lake classifiers trained in the Karakoram still work in a Hindu Kush basin?",
       { x: MX, y: 1.3, w: 5.9, h: 2.75, fontFace: HEAD, fontSize: 34, color: "FFFFFF", lineSpacingMultiple: 0.95 });
  text(s, "A basin-level test of five tuned classifiers, an index threshold and a U-Net on Sentinel-1/2 data",
       { x: MX, y: 4.2, w: 5.9, h: 0.8, fontSize: 17, color: "C9D3D8" });
  text(s, [
    { text: "Muhammad Yousuf  ·  Ibad Ur Rehman  ·  Arsalan Ahmed", options: { breakLine: true } },
    { text: "Supervised by Dr. Rabia Tabassum  ·  Data Science, FAST-NUCES" },
  ], { x: MX, y: 5.75, w: 7, h: 0.7, fontSize: 13, color: "AFC0C8", paraSpaceAfter: 4 });
  // three real tiles, one per test basin
  const tiles = [["shigar_243_1544_c0.png", "Shigar"], ["chitral_96_1548_c0.png", "Chitral"], ["gilgit_west_137_1554_c0.png", "West Gilgit"]];
  const tw = 1.75, gap = 0.2, x0 = W - MX - 3 * tw - 2 * gap, ty = 2.2;
  tiles.forEach(([f, name], i) => {
    const x = x0 + i * (tw + gap);
    s.addImage({ path: path.join(IMG, f), x, y: ty, w: tw, h: tw, altText: `Sentinel-2 true-colour tile, ${name}` });
    text(s, name, { x, y: ty + tw + 0.12, w: tw, h: 0.3, fontSize: 12, color: "AFC0C8" });
  });
  text(s, "Sentinel-2 true colour, Aug–Oct 2020, 2.56 km tiles", { x: x0, y: ty + tw + 0.45, w: 3 * tw + 2 * gap, h: 0.3, fontSize: 10, color: "7F939D" });
  s.addNotes("Introduce the team and the question in one sentence. The three images are real tiles from our three test basins: a milky glacier lake in Shigar, a dark lake next to snow in Chitral, and clear valley lakes in west Gilgit.");
}

// ================================================================== 2. why
pres.addSection({ title: "Problem" });
{
  const s = content("Northern Pakistan has thousands of glacial lakes, and they are still mapped largely by hand", "Problem");
  text(s, "8,808", { x: MX, y: 2.0, w: 4.2, h: 1.3, fontFace: HEAD, fontSize: 80, color: TEAL });
  text(s, "lake outlines in the HKH-PK-2020 inventory, drawn on PlanetScope images of September 2020", { x: MX, y: 3.35, w: 3.9, h: 0.9, fontSize: 15, color: MUTED });
  text(s, [
    { text: "When the moraine or ice that holds a lake fails, the lake can empty within hours as a glacial lake outburst flood (GLOF).", options: { breakLine: true } },
    { text: "Inventories are redrawn rarely because checking them by hand is slow and costly.", options: { breakLine: true } },
    { text: "Machine learning could map lakes every season, but only if a model trained in one valley also works in the next.", options: {} },
  ], { x: 5.6, y: 2.05, w: 6.9, h: 3.2, fontSize: 18, color: INK, paraSpaceAfter: 18, bullet: { indent: 18 } });
  s.addNotes("GLOF = glacial lake outburst flood. The inventory we use (HKH-PK-2020) has 8,808 lakes. The practical problem is keeping inventories up to date.");
}

// ================================================================== 3. gap
{
  const s = content("Most studies test on random pixels from the same valley; we test on valleys the models never saw", "Problem");
  // two 8x8 grids drawn with native shapes
  const n = 8, cell = 0.36, gy = 2.25;
  const rnd = (i, j) => ((i * 7 + j * 13 + i * j * 3) % 10) < 3;     // fixed pseudo-random pattern
  function grid(x, testFn) {
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      s.addShape(pres.shapes.RECTANGLE, { x: x + j * cell, y: gy + i * cell, w: cell - 0.04, h: cell - 0.04,
        fill: { color: testFn(i, j) ? OCHRE : "C9D6D4" }, line: { type: "none" } });
    }
  }
  const gx1 = 1.2, gx2 = 7.4;
  grid(gx1, rnd);
  grid(gx2, (i, j) => j >= 5);
  text(s, "Random pixel split", { x: gx1, y: gy + n * cell + 0.2, w: 4.5, h: 0.4, fontFace: HEAD, fontSize: 17 });
  text(s, "Test pixels sit next to training pixels, so a model can pass by memorising the place.", { x: gx1, y: gy + n * cell + 0.6, w: 4.6, h: 0.8, fontSize: 14, color: MUTED });
  text(s, "Held-out basins (our design)", { x: gx2, y: gy + n * cell + 0.2, w: 4.8, h: 0.4, fontFace: HEAD, fontSize: 17 });
  text(s, "Whole valleys are kept out of training, tuning and the choice of cut-offs.", { x: gx2, y: gy + n * cell + 0.6, w: 4.8, h: 0.8, fontSize: 14, color: MUTED });
  // legend
  s.addShape(pres.shapes.RECTANGLE, { x: 11.0, y: 2.3, w: 0.22, h: 0.22, fill: { color: "C9D6D4" }, line: { type: "none" } });
  text(s, "training", { x: 11.32, y: 2.29, w: 1.4, h: 0.3, fontSize: 13, color: MUTED });
  s.addShape(pres.shapes.RECTANGLE, { x: 11.0, y: 2.7, w: 0.22, h: 0.22, fill: { color: OCHRE }, line: { type: "none" } });
  text(s, "test", { x: 11.32, y: 2.69, w: 1.4, h: 0.3, fontSize: 13, color: MUTED });
  s.addNotes("Earlier Pakistani studies (for example Passu-Batura) used random 70/30 pixel splits inside one area. Neighbouring pixels are almost copies of each other, so that measures memory, not transfer.");
}

// ================================================================== 4. study areas
pres.addSection({ title: "Data" });
{
  const s = content("We train in Hunza and east Gilgit and test on three held-out basins", "Data");
  s.addImage({ path: path.join(ROOT, "paper", "figures", "basins_overview.jpg"), x: MX, y: 1.75, w: 7.6, h: 7.6 * 358 / 750,
               altText: "Map of the study basins and the labelled lakes" });
  caption(s, "HydroSHEDS basins; blue dots: all labelled lakes. Basemap: Google Maps.", MX, 1.75 + 7.6 * 358 / 750 + 0.1, 7.6);
  const rows = [   // colours as drawn on the map
    ["Hunza", "Training (red)", "E8453C"],
    ["East Gilgit", "Training: eastern part of the orange basin", "F2A93B"],
    ["Shigar", "Test A: same range, unseen valley (green)", "3DAA4B"],
    ["Chitral", "Test B: Hindu Kush, new range (purple)", "8E4BAE"],
    ["West Gilgit", "Test C: Hindu Raj, western part of the orange basin", "F2A93B"],
  ];
  rows.forEach(([name, desc, col], i) => {
    const y = 1.8 + i * 0.83;
    s.addShape(pres.shapes.OVAL, { x: 8.75, y: y + 0.08, w: 0.2, h: 0.2, fill: { color: col }, line: { type: "none" } });
    text(s, [{ text: name, options: { fontFace: HEAD, fontSize: 17, breakLine: true } }, { text: desc, options: { fontSize: 13, color: MUTED } }],
         { x: 9.15, y, w: 3.6, h: 0.75 });
  });
  text(s, "All scoring is inside 2 km of a mapped glacier; a 5.1 km strip next to the training land is removed.", { x: 8.75, y: 6.05, w: 4.0, h: 0.8, fontSize: 12, color: MUTED });
  s.addNotes("Areas are whole river basins from HydroSHEDS, so the borders follow valleys. West Gilgit was split off the Gilgit basin because it borders Chitral; it is only used for testing.");
}

// ================================================================== 5. data
{
  const s = content("Each 10 m pixel is described by 14 features from three free satellite sources", "Data");
  const cols = [
    ["Sentinel-2 optical", "9", "Bands B2, B3, B4, B8, B11, B12 and the indices NDWI, MNDWI, NDVI; cloud-masked median of Aug–Oct 2020"],
    ["Terrain", "3", "Elevation, slope and hillshade from the Copernicus 30 m DEM; lakes lie on flat ground"],
    ["Sentinel-1 radar", "2", "VV and VH backscatter; calm water is dark on radar and sees through cloud"],
  ];
  const cw = 2.55, cx0 = MX;
  cols.forEach(([name, n, desc], i) => {
    const x = cx0 + i * (cw + 0.35);
    text(s, n, { x, y: 1.85, w: cw, h: 0.95, fontFace: HEAD, fontSize: 54, color: TEAL });
    text(s, name, { x, y: 2.85, w: cw, h: 0.4, fontFace: HEAD, fontSize: 17 });
    text(s, desc, { x, y: 3.3, w: cw, h: 1.8, fontSize: 14, color: MUTED });
    if (i > 0) s.addShape(pres.shapes.LINE, { x: x - 0.18, y: 1.95, w: 0, h: 3.0, line: { color: RULE, width: 0.75 } });
  });
  text(s, "Labels: HKH-PK-2020 lake outlines (CC BY 4.0). Training pixels: 19,384 of a 32,384-pixel table that is half lake and half look-alikes (shadow, ice and snow, rivers, other land). The U-Net uses 256 × 256-pixel tiles.",
       { x: cx0, y: 5.35, w: 8.3, h: 1.0, fontSize: 13, color: MUTED });
  s.addImage({ path: path.join(IMG, "gilgit_west_137_1554_c0.png"), x: 9.55, y: 1.85, w: 3.15, h: 3.15, altText: "Sentinel-2 true-colour tile, west Gilgit" });
  caption(s, "One 2.56 km tile, west Gilgit", 9.55, 5.1, 3.15);
  s.addNotes("All features come from Google Earth Engine. Hillshade uses the actual sun position of the images, so low values mark real shadow, the most common look-alike of water.");
}

// ================================================================== 6. EDA
{
  const s = content("Lakes look different from basin to basin: Chitral's are clear water, Shigar's are murky", "Data");
  const order = ["hunza", "gilgit_east", "shigar", "chitral", "gilgit_west"];
  const lab = { hunza: "Hunza (train)", gilgit_east: "East Gilgit (train)", shigar: "Shigar", chitral: "Chitral", gilgit_west: "West Gilgit" };
  const vals = order.map(a => r2(eda.find(r => r.area === a).MNDWI));
  s.addChart(pres.charts.BAR, [{ name: "Median MNDWI of lake pixels", labels: order.map(a => lab[a]), values: vals }], {
    x: MX, y: 1.7, w: 7.4, h: 4.7, barDir: "col", chartColors: [SLATE, SLATE, SLATE, TEAL, SLATE], barGapWidthPct: 70,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.7,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "Median MNDWI of lake pixels (higher = clearer water)",
    titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  text(s, [
    { text: "MNDWI is a water index from green and short-wave infrared light.", options: { breakLine: true } },
    { text: "Shigar's lakes look like the training lakes of Hunza: many small, murky ponds on debris-covered glaciers.", options: { breakLine: true } },
    { text: "Chitral's lakes are clear and the most different, so Chitral is the hard test on paper.", options: {} },
  ], { x: 8.55, y: 2.0, w: 4.15, h: 4.0, fontSize: 16, paraSpaceAfter: 14, bullet: { indent: 16 } });
  s.addNotes("Exploratory analysis on the pixel table. Missing values were rare (0.36 % in Shigar, 0.02 % in Chitral) and filled with the training median plus a was-missing flag.");
}

// ================================================================== 7. models and honest testing
pres.addSection({ title: "Method" });
{
  const s = content("Seven detectors, one shared test: nothing is tuned on the test basins", "Method");
  text(s, "Pixel models", { x: MX, y: 1.8, w: 5.2, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, [
    { text: "Logistic regression and an MNDWI threshold (baselines)", options: { breakLine: true } },
    { text: "Random Forest, XGBoost, LightGBM, SVM", options: { breakLine: true } },
    { text: "Tuned with Optuna on 5 folds of 20 km blocks", options: {} },
  ], { x: MX, y: 2.25, w: 5.2, h: 1.6, fontSize: 15, color: INK, paraSpaceAfter: 8, bullet: { indent: 16 } });
  text(s, "Image model", { x: MX, y: 4.0, w: 5.2, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, [
    { text: "U-Net with a ResNet-18 encoder on 256 × 256 tiles", options: { breakLine: true } },
    { text: "Sees each pixel's neighbourhood, not just the pixel", options: {} },
  ], { x: MX, y: 4.45, w: 5.2, h: 1.1, fontSize: 15, paraSpaceAfter: 8, bullet: { indent: 16 } });
  // the testing protocol as a numbered sequence
  const steps = [
    ["Train", "Hunza and east Gilgit only"],
    ["Choose cut-offs", "on 600 training tiles, out-of-fold"],
    ["Audit labels", "rule fixed before any test score"],
    ["Predict", "Shigar, Chitral, west Gilgit"],
    ["Score", "one scorer, same pixels, block bootstrap"],
  ];
  const sx = 6.6, sy = 1.85;
  steps.forEach(([h, d], i) => {
    const y = sy + i * 0.92;
    s.addText(String(i + 1), { shape: pres.shapes.OVAL, x: sx, y, w: 0.5, h: 0.5, fill: { color: i === 4 ? TEAL : "FFFFFF" },
      line: { color: TEAL, width: 1.25 }, align: "center", valign: "middle", margin: 0, fontFace: HEAD, fontSize: 15, color: i === 4 ? "FFFFFF" : TEAL });
    if (i < steps.length - 1) s.addShape(pres.shapes.LINE, { x: sx + 0.25, y: y + 0.52, w: 0, h: 0.38, line: { color: RULE, width: 1 } });
    text(s, [{ text: h + "  ", options: { fontFace: HEAD, fontSize: 16 } }, { text: d, options: { fontSize: 15, color: MUTED } }], { x: sx + 0.75, y: y + 0.1, w: 5.4, h: 0.4 });
  });
  s.addNotes("The protocol is the main design choice: cut-offs come from training land only, the label audit rule was agreed before any tile score was seen, and all seven models are scored by the same code on the same pixels.");
}

// ================================================================== 8. balanced vs real
pres.addSection({ title: "Results" });
{
  const s = content("On a balanced pixel table the models look equal; on real land they are far apart", "Results");
  const ms = ["svm", "xgb", "logreg", "lgbm", "rf"];
  s.addChart(pres.charts.BAR, [
    { name: "Balanced pixel table (cross-validation)", labels: ms.map(m => MODEL_LABEL[m]), values: ms.map(m => PIXEL_CV[m]) },
    { name: "Chitral, whole tiles", labels: ms.map(m => MODEL_LABEL[m]), values: ms.map(m => r2(get(comp, "chitral", m).f1)) },
  ], {
    x: MX, y: 1.65, w: 8.1, h: 4.95, barDir: "col", barGrouping: "clustered", chartColors: [GREY, INK], barGapWidthPct: 55,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showTitle: true, title: "F1 score",
    titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  text(s, [
    { text: "In a 50/50 table every model separates lake from non-lake pixels well.", options: { breakLine: true } },
    { text: "Real land is over 99.7 % not lake, so every small false alarm counts.", options: { breakLine: true } },
    { text: "XGBoost was the best tree model on the table and the weakest on tiles.", options: {} },
  ], { x: 9.15, y: 2.0, w: 3.55, h: 4.2, fontSize: 16, paraSpaceAfter: 14, bullet: { indent: 16 } });
  s.addNotes("This is why we evaluate on whole tiles with cut-offs chosen on training land, and why we report false-alarm area next to F1.");
}

// ================================================================== 9. main results
{
  const s = content("The U-Net has the highest F1 in all three test basins; the SVM comes second", "Results");
  s.addChart(pres.charts.BAR, AREAS.map(a => ({ name: AREA_LABEL[a], labels: MODELS.map(m => MODEL_LABEL[m]), values: MODELS.map(m => r2(get(comp, a, m).f1)) })), {
    x: MX, y: 1.65, w: 9.0, h: 4.95, barDir: "col", barGrouping: "clustered", chartColors: AREAS.map(a => AREA_COLOR[a]), barGapWidthPct: 45,
    showValue: false, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t",
    showTitle: true, title: "F1 score on whole test tiles (agreed labels)", titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED,
    ...axisFont, ...quietAxes(),
  });
  const u = AREAS.map(a => get(comp, a, "unet"));
  text(s, [
    { text: "U-Net F1", options: { fontFace: HEAD, fontSize: 16, breakLine: true } },
    { text: `${u.map(r => r.f1.toFixed(3)).join("  ·  ")}`, options: { fontSize: 15, color: MUTED, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "U-Net lakes found", options: { fontFace: HEAD, fontSize: 16, breakLine: true } },
    { text: `${u.map(r => Math.round(r.lakes_found * 100) + " %").join("  ·  ")}`, options: { fontSize: 15, color: MUTED, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "The MNDWI threshold scores 0: snow is brighter in that index than the lakes.", options: { fontSize: 14, color: MUTED } },
  ], { x: 9.95, y: 2.0, w: 2.75, h: 4.4 });
  s.addNotes("Order of the values: Shigar, Chitral, west Gilgit. Intervals of the U-Net and SVM overlap, and no test between them was declared, so we do not claim the U-Net is significantly better than the SVM.");
}

// ================================================================== 10. transfer gap
{
  const s = content("There is no consistent drop from Shigar to Chitral; most models do better in Chitral", "Results");
  s.addChart(pres.charts.LINE, MODELS.map(m => ({ name: MODEL_LABEL[m], labels: ["Shigar (same range)", "Chitral (new range)"],
      values: [r2(get(comp, "shigar", m).f1), r2(get(comp, "chitral", m).f1)] })), {
    x: MX, y: 1.65, w: 7.2, h: 4.95, chartColors: [TEAL, INK, SLATE, OCHRE, GREY, "8FA8A3"], lineSize: 2.25, lineDataSymbol: "circle",
    lineDataSymbolSize: 8, valAxisMinVal: 0.3, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "r",
    showTitle: true, title: "F1 score (agreed labels)", titleFontFace: BODY, titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  const gapU = get(comp, "shigar", "unet").f1 - get(comp, "chitral", "unet").f1;
  text(s, [
    { text: `U-Net gap: ${gapU.toFixed(3).replace("-", "−")}`, options: { fontFace: HEAD, fontSize: 18, breakLine: true } },
    { text: "95 % interval −0.280 to +0.011: it includes zero.", options: { fontSize: 15, color: MUTED, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Only Random Forest is flat; every other learned model scores higher in Chitral.", options: { fontSize: 16, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "One basin per condition, so this is not proof that models transfer to the Hindu Kush in general.", options: { fontSize: 14, color: MUTED } },
  ], { x: 8.25, y: 2.0, w: 4.45, h: 4.4 });
  s.addNotes("Gap = Shigar minus Chitral. Negative means better in Chitral. The interval comes from a bootstrap over 20 km blocks (results/transfer_gap.csv).");
}

// ================================================================== 11. lake size
{
  const s = content("Small lakes are the main weakness: the U-Net finds most large lakes but few tiny ones", "Results");
  const sizes = [["tiny", "Tiny\n< 5,400 m²"], ["small", "Small\n5,400–20,000"], ["medium", "Medium\n20,000–100,000"], ["large", "Large\n≥ 100,000 m²"]];
  s.addChart(pres.charts.BAR, AREAS.map(a => ({ name: AREA_LABEL[a], labels: sizes.map(x => x[1]),
      values: sizes.map(([k]) => Math.round(get(comp, a, "unet")["found_" + k] * 100)) })), {
    x: MX, y: 1.65, w: 8.0, h: 4.95, barDir: "col", barGrouping: "clustered", chartColors: AREAS.map(a => AREA_COLOR[a]), barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisLabelFormatCode: "0",
    showLegend: true, legendPos: "t", showTitle: true, title: "U-Net: share of lakes found, % (agreed labels)", titleFontFace: BODY,
    titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  const tinyShare = a => { const r = get(comp, a, "unet"); return Math.round(100 * r.n_tiny / r.n_lakes); };
  text(s, "Share of lakes that are tiny", { x: 9.1, y: 1.95, w: 3.6, h: 0.4, fontFace: HEAD, fontSize: 16 });
  AREAS.forEach((a, i) => {
    const y = 2.5 + i * 0.95;
    text(s, `${tinyShare(a)} %`, { x: 9.1, y, w: 1.6, h: 0.7, fontFace: HEAD, fontSize: 34, color: AREA_COLOR[a] });
    text(s, AREA_LABEL[a], { x: 10.75, y: y + 0.18, w: 2.0, h: 0.4, fontSize: 15, color: MUTED });
  });
  text(s, "In every size class the U-Net does at least as well in Chitral, so size explains about a third of the gap, not all of it.", { x: 9.1, y: 5.45, w: 3.6, h: 1.0, fontSize: 13, color: MUTED });
  s.addNotes("Tiny lakes are only a few 10 m pixels. Weighting Shigar's per-size detection rates by Chitral's size mix (exploratory, after the scores were seen) explains roughly a third of the difference.");
}

// ================================================================== 12. examples
{
  const s = content("The U-Net finds whole lakes; the tree models miss murky water and scatter false alarms", "Results");
  const rowsImg = [["shigar_243_1544", "Shigar: a large murky glacier lake"], ["gilgit_west_137_1554", "West Gilgit: clear valley lakes"]];
  const heads = ["Satellite image", "Labels", "U-Net", "XGBoost", "LightGBM"];
  const pw = 1.6, pg = 0.13, px0 = MX, py0 = 2.0;
  heads.forEach((h, k) => text(s, h, { x: px0 + k * (pw + pg), y: py0 - 0.35, w: pw, h: 0.3, fontSize: 12, color: MUTED }));
  rowsImg.forEach(([tile, label], r) => {
    const y = py0 + r * (pw + 0.55);
    for (let k = 0; k < 5; k++) s.addImage({ path: path.join(IMG, `${tile}_c${k}.png`), x: px0 + k * (pw + pg), y, w: pw, h: pw, altText: `${label}, ${heads[k]}` });
    text(s, label, { x: px0, y: y + pw + 0.08, w: 5 * pw + 4 * pg, h: 0.3, fontSize: 12, color: MUTED });
  });
  const lx = 9.75;
  const leg = [["FFFFFF", "correct lake pixels"], ["E8833A", "false alarm"], ["3B7DD8", "missed lake"]];
  text(s, "Colours in the predictions", { x: lx, y: 2.0, w: 2.9, h: 0.4, fontFace: HEAD, fontSize: 15 });
  leg.forEach(([c, t], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 2.55 + i * 0.45, w: 0.25, h: 0.25, fill: { color: c }, line: { color: "3A4750", width: 0.75 } });
    text(s, t, { x: lx + 0.4, y: 2.53 + i * 0.45, w: 2.5, h: 0.3, fontSize: 13, color: MUTED });
  });
  text(s, "Tiles were picked by a fixed rule (most and median lake pixels), not by hand.", { x: lx, y: 4.15, w: 2.85, h: 1.0, fontSize: 13, color: MUTED });
  s.addNotes("Read across a row: satellite image, the reference labels, then the three models. In Shigar the two tree models miss much of the large turquoise lake (blue) and XGBoost adds scattered orange false alarms.");
}

// ================================================================== 13. label audit
{
  const s = content("Checking the labels mattered: one snow slope was mapped as a lake", "Results");
  const u0 = get(compOrig, "chitral", "unet"), u1 = get(comp, "chitral", "unet");
  s.addChart(pres.charts.BAR, [{ name: "U-Net F1 in Chitral", labels: ["Published labels", "Agreed labels"], values: [r2(u0.f1), r2(u1.f1)] }], {
    x: 6.95, y: 1.75, w: 5.75, h: 4.6, barDir: "bar", chartColors: [GREY, TEAL], barGapWidthPct: 60, showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 13, valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "U-Net F1 in Chitral", titleFontFace: BODY,
    titleFontSize: 13, titleColor: MUTED, ...axisFont, ...quietAxes(),
  });
  text(s, [
    { text: "Polygon 564 in Chitral: slope 37°, about 500 m from bottom to top, almost no water signal.", options: { breakLine: true } },
    { text: "It held 18 % of Chitral's labelled lake pixels.", options: { breakLine: true } },
    { text: "We excluded 8 such outlines in the test basins with a rule agreed before any tile score was seen, and we report every result both ways.", options: { breakLine: true } },
    { text: "The ranking of the models is the same with both label versions.", options: {} },
  ], { x: MX, y: 1.95, w: 5.8, h: 4.4, fontSize: 16, paraSpaceAfter: 14, bullet: { indent: 16 } });
  s.addNotes("The rule: an outline is excluded only if it breaks what any lake must be (level water on flat ground) and no water is visible on the image. Training-area labels were kept, because every model had already been trained on them.");
}

// ================================================================== 14. conclusion
pres.addSection({ title: "Close" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  text(s, "What we found", { x: MX, y: 0.75, w: 8, h: 0.6, fontFace: HEAD, fontSize: 28, color: "FFFFFF" });
  const pts = [
    ["No consistent drop", "from Shigar to Chitral; lake size and lake type seem to matter more than the mountain range."],
    ["U-Net first", "in F1 in all three test basins; it finds most lakes over 5,400 m² but under a third of tiny ones."],
    ["Test on real land", "balanced pixel tables hid large differences between models."],
    ["Check the answer key", "one wrong label changed the Chitral score by 0.07 F1."],
  ];
  pts.forEach(([h, d], i) => {
    const y = 1.75 + i * 1.0;
    text(s, [{ text: h + "  ", options: { fontFace: HEAD, fontSize: 19, color: "FFFFFF" } }, { text: d, options: { fontSize: 17, color: "C9D3D8" } }],
         { x: MX, y, w: 7.4, h: 0.9 });
  });
  text(s, "Limits", { x: 8.75, y: 1.75, w: 3.9, h: 0.4, fontFace: HEAD, fontSize: 17, color: "FFFFFF" });
  text(s, [
    { text: "One basin per condition", options: { breakLine: true } },
    { text: "Labels from one inventory; small outlines not audited", options: { breakLine: true } },
    { text: "Free hardware: one seed, three CV groups for the U-Net", options: {} },
  ], { x: 8.75, y: 2.2, w: 3.9, h: 2.0, fontSize: 14, color: "AFC0C8", paraSpaceAfter: 8, bullet: { indent: 14 } });
  text(s, "Next", { x: 8.75, y: 4.45, w: 3.9, h: 0.4, fontFace: HEAD, fontSize: 17, color: "FFFFFF" });
  text(s, [
    { text: "More basins per range", options: { breakLine: true } },
    { text: "Sharper images for tiny lakes", options: { breakLine: true } },
    { text: "Lake change 2019 to 2025", options: {} },
  ], { x: 8.75, y: 4.9, w: 3.9, h: 1.4, fontSize: 14, color: "AFC0C8", paraSpaceAfter: 8, bullet: { indent: 14 } });
  s.addNotes("Close with the answer to the question and the two methodological lessons: evaluate on real land, and check the labels.");
}

// ================================================================== 15. questions
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  text(s, "Thank you", { x: MX, y: 2.3, w: 7, h: 1.1, fontFace: HEAD, fontSize: 48, color: "FFFFFF" });
  text(s, "Questions are welcome.", { x: MX, y: 3.45, w: 7, h: 0.5, fontSize: 20, color: "C9D3D8" });
  text(s, [
    { text: "Code and results  ", options: { fontFace: HEAD, color: "FFFFFF" } },
    { text: "github.com/Arsalan692/glacial-lake-detector", options: { color: "AFC0C8", breakLine: true } },
    { text: "Labels  ", options: { fontFace: HEAD, color: "FFFFFF" } },
    { text: "HKH-PK-2020, doi.org/10.5281/zenodo.15476013", options: { color: "AFC0C8" } },
  ], { x: MX, y: 5.4, w: 8, h: 0.8, fontSize: 14, paraSpaceAfter: 6 });
  s.addImage({ path: path.join(IMG, "chitral_96_1548_c0.png"), x: W - MX - 3.6, y: 1.95, w: 3.6, h: 3.6, altText: "Sentinel-2 true-colour tile, Chitral" });
  text(s, "Chitral, Sentinel-2 true colour", { x: W - MX - 3.6, y: 5.65, w: 3.6, h: 0.3, fontSize: 11, color: "7F939D" });
  s.addNotes("Likely questions: why not accuracy (over 99.7 % of pixels are not lake); why two label versions; why Otsu scores 0; why Chitral is not harder; why XGBoost looks good in cross-validation and weak on tiles.");
}

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
