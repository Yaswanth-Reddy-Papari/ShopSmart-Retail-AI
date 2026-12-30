import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";

const BASE_URL = process.env.QA_BASE_URL || "http://localhost:3001";
const OUT_DIR = path.resolve(process.cwd(), "..", "frontend_redesign_verification", "screenshots");
const VID_DIR = path.resolve(process.cwd(), "..", "frontend_redesign_verification", "videos");
const REPORT_PATH = path.resolve(process.cwd(), "..", "frontend_redesign_verification", "visual_qa_report.json");

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(VID_DIR, { recursive: true });

async function waitSettle(page, ms = 800) {
  await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});
  await page.waitForTimeout(ms);
}

async function checkOverflow(page) {
  return page.evaluate(() => {
    const main = document.querySelector("main");
    const mainRight = main ? Math.round(main.getBoundingClientRect().right) : 0;
    const sw = Math.max(document.documentElement.scrollWidth, main ? main.scrollWidth : 0);
    return {
      scrollWidth: sw,
      innerWidth: window.innerWidth,
      mainRight,
      hasOverflow: sw > window.innerWidth + 1,
    };
  });
}

async function main() {
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    colorScheme: "dark",
    recordVideo: { dir: VID_DIR, size: { width: 1280, height: 720 } },
  });
  const page = await context.newPage();

  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push({ url: page.url(), text: msg.text() });
  });
  page.on("pageerror", (err) => {
    pageErrors.push({ url: page.url(), text: String(err) });
  });
  page.on("response", (res) => {
    if (res.status() >= 400 && !res.url().includes("favicon")) {
      failedRequests.push({ url: res.url(), status: res.status() });
    }
  });

  const results = {
    baseUrl: BASE_URL,
    timestamp: new Date().toISOString(),
    screenshots: [],
    overflowChecks: {},
    autocompleteChecks: {},
    contextMeterChecks: {},
    themePersistence: false,
    webgpuAvailable: false,
    webgpuAdapterAvailable: false,
    backgroundEngine: "unknown",
    cursorEngine: "unknown",
    defaultTheme: "",
    sidebarCollapsedWidth: 0,
    sidebarExpandedWidth: 0,
    videoPath: "",
  };

  const snap = async (filename, fullPage = false) => {
    const full = path.join(OUT_DIR, filename);
    await page.screenshot({ path: full, fullPage });
    results.screenshots.push(filename);
    console.log("CAPTURED:", filename);
  };

  try {
    // 1. Overview with collapsed ContextMeter (default Midnight Amethyst)
    await page.goto(`${BASE_URL}/`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 1200);
    results.webgpuAvailable = await page.evaluate(() => Boolean("gpu" in navigator && navigator.gpu));
    results.webgpuAdapterAvailable = await page.evaluate(async () => {
      try {
        if (!("gpu" in navigator) || !navigator.gpu) return false;
        const adapter = await navigator.gpu.requestAdapter();
        return Boolean(adapter);
      } catch {
        return false;
      }
    });
    results.backgroundEngine = await page.evaluate(
      () => document.querySelector("[data-bg-engine]")?.getAttribute("data-bg-engine") || "missing"
    );
    results.cursorEngine = await page.evaluate(
      () => document.querySelector("[data-cursor-engine]")?.getAttribute("data-cursor-engine") || "missing"
    );
    results.defaultTheme = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
    results.overflowChecks["overview_1440x900"] = await checkOverflow(page);
    results.sidebarExpandedWidth = await page.evaluate(() => {
      const aside = document.querySelector("aside");
      return aside ? Math.round(aside.getBoundingClientRect().width) : 0;
    });

    // Smooth cursor sweep across viewport for video recording (shows trail + diamond attraction)
    const sweepPts = [
      [520, 260],
      [760, 220],
      [1040, 310],
      [1180, 480],
      [960, 620],
      [680, 560],
      [480, 410],
      [740, 340],
    ];
    for (const [x, y] of sweepPts) {
      await page.mouse.move(x, y, { steps: 14 });
      await page.waitForTimeout(80);
    }

    await snap("01_overview_contextmeter_collapsed_1440.png", true);

    // 2. Expand ContextMeter & verify 4 real KPI values
    const meterBtn = page.getByRole("button", { name: /Catalog Overview/i });
    const collapsedState = await meterBtn.getAttribute("aria-expanded");
    await meterBtn.click();
    await page.waitForTimeout(650);
    const expandedState = await meterBtn.getAttribute("aria-expanded");
    const meterText = await page.evaluate(() => document.body.innerText);
    results.contextMeterChecks = {
      initiallyCollapsed: collapsedState === "false",
      expandedAfterClick: expandedState === "true",
      hasProducts: meterText.includes("5,000"),
      hasCategories: meterText.includes("12"),
      hasAccuracy: meterText.includes("84.91%"),
      hasLeakage: meterText.includes("Zero Overlap"),
      noTokenCopy: !/token budget|tokens remaining/i.test(meterText),
    };
    await snap("02_overview_contextmeter_expanded_1440.png", true);

    // Hover a bar in Catalog Distribution chart to verify rolling readout interaction
    await page.getByRole("button", { name: /Pet Supplies/i }).first().hover();
    await page.waitForTimeout(350);
    await snap("03_overview_catalog_distribution_hover.png", false);

    // 3. Test Escape collapses ContextMeter
    await page.keyboard.press("Escape");
    await page.waitForTimeout(450);
    results.contextMeterChecks.collapsedOnEscape =
      (await meterBtn.getAttribute("aria-expanded")) === "false";

    // 4. All 4 alternate themes + persistence check
    const themeTests = [
      { label: /Midnight Nitro/i, file: "04_theme_midnight_nitro.png" },
      { label: /Crimson Forest/i, file: "05_theme_crimson_forest.png" },
      { label: /Amber Royale/i, file: "06_theme_amber_royale.png" },
      { label: /Velvet Gold/i, file: "07_theme_velvet_gold.png" },
    ];
    for (const t of themeTests) {
      await page.getByRole("radio", { name: t.label }).first().click();
      await page.waitForTimeout(450);
      await snap(t.file, false);
    }

    await page.reload({ waitUntil: "domcontentloaded" });
    await waitSettle(page, 600);
    const persisted = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
    results.themePersistence = persisted === "velvet-gold";
    await page.getByRole("radio", { name: /Midnight Amethyst/i }).first().click();
    await page.waitForTimeout(400);

    // 5. Collapse sidebar check
    const collapseBtn = page.getByRole("button", { name: "Collapse", exact: true });
    if (await collapseBtn.isVisible().catch(() => false)) {
      await collapseBtn.click();
      await page.mouse.move(950, 350);
      await page.waitForTimeout(750);
    }
    results.sidebarCollapsedWidth = await page.evaluate(() => {
      const aside = document.querySelector("aside");
      return aside ? Math.round(aside.getBoundingClientRect().width) : 0;
    });
    const expandBtn = page.getByRole("button", { name: /Expand sidebar/i });
    if (await expandBtn.isVisible().catch(() => false)) {
      await expandBtn.click();
      await page.waitForTimeout(550);
    }

    // 6. AI Classifier — single-letter autocomplete ("W"), narrow ("Wi"), select, classify
    await page.goto(`${BASE_URL}/classifier`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["classifier_1440x900"] = await checkOverflow(page);

    const titleInput = page.getByRole("combobox");
    await titleInput.fill("W");
    await page.waitForTimeout(600);
    const singleOptions = await page.getByRole("option").count();
    results.autocompleteChecks.singleLetterCount = singleOptions;
    await snap("08_classifier_autocomplete_single_letter.png", false);

    await titleInput.fill("Wi");
    await page.waitForTimeout(600);
    const filteredOptions = await page.getByRole("option").allInnerTexts();
    results.autocompleteChecks.multiLetterCount = filteredOptions.length;
    results.autocompleteChecks.multiLetterStartsWithWi = filteredOptions.some((t) =>
      t.toLowerCase().includes("wi")
    );
    await snap("09_classifier_autocomplete_filtered.png", false);

    // Keyboard select first suggestion with ArrowDown + Enter (must NOT auto-classify)
    await titleInput.press("ArrowDown");
    await page.waitForTimeout(150);
    await titleInput.press("Enter");
    await page.waitForTimeout(250);
    results.autocompleteChecks.valueAfterSelect = await titleInput.inputValue();

    // Verify no-results message & Escape close
    await titleInput.fill("zzzznoexist999");
    await page.waitForTimeout(550);
    results.autocompleteChecks.noResultsVisible = await page
      .getByText(/No catalog titles match/i)
      .isVisible()
      .catch(() => false);
    await titleInput.press("Escape");
    await page.waitForTimeout(200);

    // Run real classification on an existing product title
    await titleInput.fill("Wireless Bluetooth Headphones Pro");
    await titleInput.press("Escape");
    await page.getByRole("button", { name: /Classify Product/i }).click();
    await page.getByText(/Top 3 Alternatives/i).waitFor({ timeout: 25000 });
    await page.waitForTimeout(1000);
    await snap("10_classifier_prediction_result.png", true);

    // 7. Catalog table
    await page.goto(`${BASE_URL}/catalog`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["catalog_1440x900"] = await checkOverflow(page);
    await snap("11_catalog_animated_table_1440.png", false);

    // 8. Retail Analytics (Catalog + Reviews tabs)
    await page.goto(`${BASE_URL}/analytics`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["analytics_1440x900"] = await checkOverflow(page);
    await snap("12_analytics_catalog_1440.png", true);
    await page.getByRole("button", { name: /Reviews \(Independent\)/i }).click();
    await page.waitForTimeout(900);
    await snap("13_analytics_reviews_1440.png", true);

    // 9. Model Performance
    await page.goto(`${BASE_URL}/model`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["model_1440x900"] = await checkOverflow(page);
    await snap("14_model_performance_1440.png", true);

    // 10. History (verify preserved, do NOT clear)
    await page.goto(`${BASE_URL}/history`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["history_1440x900"] = await checkOverflow(page);
    await snap("15_history_1440.png", false);

    // 11. Docs
    await page.goto(`${BASE_URL}/docs`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 800);
    results.overflowChecks["docs_1440x900"] = await checkOverflow(page);
    await snap("16_docs_1440.png", false);

    // 12. Batch
    await page.goto(`${BASE_URL}/batch`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 800);
    results.overflowChecks["batch_1440x900"] = await checkOverflow(page);

    // 13. Desktop 1920x1080
    await page.setViewportSize({ width: 1920, height: 1080 });
    await page.goto(`${BASE_URL}/`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 800);
    results.overflowChecks["overview_1920x1080"] = await checkOverflow(page);
    await snap("17_overview_1920x1080.png", false);

    // 14. Mobile 390x844 (collapsed + expanded ContextMeter)
    const mobileCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      colorScheme: "dark",
      hasTouch: true,
    });
    const mPage = await mobileCtx.newPage();
    await mPage.goto(`${BASE_URL}/`, { waitUntil: "domcontentloaded" });
    await waitSettle(mPage, 900);
    await mPage.getByRole("button", { name: /Catalog Overview/i }).click();
    await mPage.waitForTimeout(550);
    await mPage.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await mPage.waitForTimeout(500);
    await mPage.evaluate(() => window.scrollTo(0, 0));
    await mPage.waitForTimeout(250);
    results.overflowChecks["overview_mobile_390x844"] = await checkOverflow(mPage);
    await mPage.screenshot({ path: path.join(OUT_DIR, "18_overview_mobile_390x844.png"), fullPage: true });
    results.screenshots.push("18_overview_mobile_390x844.png");
    console.log("CAPTURED: 18_overview_mobile_390x844.png");

    await mPage.goto(`${BASE_URL}/classifier`, { waitUntil: "domcontentloaded" });
    await waitSettle(mPage, 800);
    results.overflowChecks["classifier_mobile_390x844"] = await checkOverflow(mPage);
    await mPage.screenshot({ path: path.join(OUT_DIR, "19_classifier_mobile_390x844.png"), fullPage: true });
    results.screenshots.push("19_classifier_mobile_390x844.png");
    console.log("CAPTURED: 19_classifier_mobile_390x844.png");
    await mobileCtx.close();

    const vid = page.video();
    await context.close();
    if (vid) {
      const vidFile = await vid.path();
      const targetVid = path.join(VID_DIR, "cursor_and_diamonds_demo.webm");
      if (fs.existsSync(vidFile)) {
        fs.copyFileSync(vidFile, targetVid);
        results.videoPath = targetVid;
        console.log("VIDEO SAVED:", targetVid);
      }
    }

    results.consoleErrors = consoleErrors;
    results.pageErrors = pageErrors;
    results.failedRequests = failedRequests;
    fs.writeFileSync(REPORT_PATH, JSON.stringify(results, null, 2), "utf-8");

    console.log("\n=== REFINEMENTS VISUAL QA REPORT ===");
    console.log("Screenshots:", results.screenshots.length);
    console.log("Console errors:", consoleErrors.length);
    console.log("Page errors:", pageErrors.length);
    console.log("Failed requests:", failedRequests.length);
    console.log("Default theme:", results.defaultTheme);
    console.log("Theme persistence:", results.themePersistence);
    console.log("Sidebar widths:", results.sidebarCollapsedWidth, "->", results.sidebarExpandedWidth);
    console.log("Background engine:", results.backgroundEngine);
    console.log("WebGPU adapter:", results.webgpuAdapterAvailable);
    console.log("Cursor engine:", results.cursorEngine);
    console.log("ContextMeter checks:", JSON.stringify(results.contextMeterChecks));
    console.log("Autocomplete checks:", JSON.stringify(results.autocompleteChecks));
    const overflows = Object.entries(results.overflowChecks).filter(([, v]) => v.hasOverflow);
    console.log("Horizontal overflows:", overflows.length, overflows);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error("VISUAL QA FAILED:", err);
  process.exit(1);
});
