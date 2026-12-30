import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";

const BASE_URL = process.env.QA_BASE_URL || "http://localhost:3001";
const OUT_DIR = path.resolve(process.cwd(), "..", "frontend_redesign_verification", "screenshots");
const REPORT_PATH = path.resolve(process.cwd(), "..", "frontend_redesign_verification", "visual_qa_report.json");

fs.mkdirSync(OUT_DIR, { recursive: true });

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
    themePersistence: false,
    webgpuAvailable: false,
    classifierResultText: "",
    sidebarCollapsedWidth: 0,
    sidebarExpandedWidth: 0,
  };

  const snap = async (filename, fullPage = false) => {
    const full = path.join(OUT_DIR, filename);
    await page.screenshot({ path: full, fullPage });
    results.screenshots.push(filename);
    console.log("CAPTURED:", filename);
  };

  try {
    // 1. Overview (Default Midnight Amethyst)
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
    results.backgroundEngine = await page.evaluate(() => {
      const el = document.querySelector("[data-bg-engine]");
      return el ? el.getAttribute("data-bg-engine") : "missing";
    });
    results.defaultTheme = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
    results.overflowChecks["overview_1440x900"] = await checkOverflow(page);
    results.sidebarExpandedWidth = await page.evaluate(() => {
      const aside = document.querySelector("aside");
      return aside ? Math.round(aside.getBoundingClientRect().width) : 0;
    });
    await snap("01_overview_midnight_amethyst_1440.png", true);

    // 2. Collapse MorphingSidebar via exact Collapse button
    const collapseBtn = page.getByRole("button", { name: "Collapse", exact: true });
    if (await collapseBtn.isVisible().catch(() => false)) {
      await collapseBtn.click();
      await page.mouse.move(950, 350);
      await page.waitForTimeout(900);
    }
    results.sidebarCollapsedWidth = await page.evaluate(() => {
      const aside = document.querySelector("aside");
      return aside ? Math.round(aside.getBoundingClientRect().width) : 0;
    });
    await snap("02_overview_sidebar_collapsed_1440.png", false);

    // Re-expand sidebar via Expand button
    const expandBtn = page.getByRole("button", { name: /Expand sidebar/i });
    if (await expandBtn.isVisible().catch(() => false)) {
      await expandBtn.click();
      await page.waitForTimeout(600);
    }

    // 3. Test all 4 alternate themes via real sidebar ThemeSelector radio clicks + persistence
    const themeTests = [
      { label: /Midnight Nitro/i, file: "03_overview_theme_midnight_nitro.png" },
      { label: /Crimson Forest/i, file: "04_overview_theme_crimson_forest.png" },
      { label: /Amber Royale/i, file: "05_overview_theme_amber_royale.png" },
      { label: /Velvet Gold/i, file: "06_overview_theme_velvet_gold.png" },
    ];
    for (const t of themeTests) {
      await page.getByRole("radio", { name: t.label }).first().click();
      await page.waitForTimeout(450);
      await snap(t.file, false);
    }

    // Verify Velvet Gold persists across hard reload
    await page.reload({ waitUntil: "domcontentloaded" });
    await waitSettle(page, 600);
    const persisted = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
    results.themePersistence = persisted === "velvet-gold";

    // Switch back to Midnight Amethyst default via real click
    await page.getByRole("radio", { name: /Midnight Amethyst/i }).first().click();
    await page.waitForTimeout(400);

    // 4. AI Classifier before & after real prediction
    await page.goto(`${BASE_URL}/classifier`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["classifier_1440x900"] = await checkOverflow(page);
    await snap("07_classifier_before_prediction.png", true);

    await page.getByRole("option", { name: /Wireless Bluetooth Headphones Pro/i }).first().click();
    await page.waitForTimeout(250);
    await page.getByRole("button", { name: /Classify Product/i }).click();
    await page.getByText(/Top 3 Alternatives/i).waitFor({ timeout: 25000 });
    await page.waitForTimeout(900);
    results.classifierResultText = await page.evaluate(() => document.body.innerText.slice(0, 1200));
    await snap("08_classifier_after_prediction.png", true);

    // 5. Catalog
    await page.goto(`${BASE_URL}/catalog`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["catalog_1440x900"] = await checkOverflow(page);
    await snap("09_catalog_1440.png", false);

    // 6. Batch
    await page.goto(`${BASE_URL}/batch`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 800);
    results.overflowChecks["batch_1440x900"] = await checkOverflow(page);
    await snap("10_batch_upload_1440.png", false);

    // 7. Analytics (Catalog + Reviews tabs)
    await page.goto(`${BASE_URL}/analytics`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["analytics_1440x900"] = await checkOverflow(page);
    await snap("11_analytics_catalog_1440.png", true);
    await page.getByRole("button", { name: /Reviews \(Independent\)/i }).click();
    await page.waitForTimeout(1000);
    await snap("12_analytics_reviews_1440.png", true);

    // 8. Model Performance
    await page.goto(`${BASE_URL}/model`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["model_1440x900"] = await checkOverflow(page);
    await snap("13_model_performance_1440.png", true);

    // 9. History (do NOT delete user's real history)
    await page.goto(`${BASE_URL}/history`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 900);
    results.overflowChecks["history_1440x900"] = await checkOverflow(page);
    await snap("14_history_1440.png", false);

    // 10. Documentation
    await page.goto(`${BASE_URL}/docs`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 800);
    results.overflowChecks["docs_1440x900"] = await checkOverflow(page);
    await snap("15_docs_1440.png", false);

    // 11. Desktop breakpoints (1920x1080 & 1366x768)
    await page.setViewportSize({ width: 1920, height: 1080 });
    await page.goto(`${BASE_URL}/`, { waitUntil: "domcontentloaded" });
    await waitSettle(page, 800);
    results.overflowChecks["overview_1920x1080"] = await checkOverflow(page);
    await snap("16_overview_1920x1080.png", false);

    await page.setViewportSize({ width: 1366, height: 768 });
    await page.waitForTimeout(500);
    results.overflowChecks["overview_1366x768"] = await checkOverflow(page);
    await snap("17_overview_1366x768.png", false);

    // 12. Mobile 390x844
    const mobileCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      colorScheme: "dark",
      hasTouch: true,
    });
    const mPage = await mobileCtx.newPage();
    await mPage.goto(`${BASE_URL}/`, { waitUntil: "domcontentloaded" });
    await waitSettle(mPage, 900);
    await mPage.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await mPage.waitForTimeout(550);
    await mPage.evaluate(() => window.scrollTo(0, 0));
    await mPage.waitForTimeout(300);
    results.overflowChecks["overview_mobile_390x844"] = await checkOverflow(mPage);
    await mPage.screenshot({ path: path.join(OUT_DIR, "18_overview_mobile_390x844.png"), fullPage: true });
    results.screenshots.push("18_overview_mobile_390x844.png");
    console.log("CAPTURED: 18_overview_mobile_390x844.png");

    await mPage.goto(`${BASE_URL}/classifier`, { waitUntil: "domcontentloaded" });
    await waitSettle(mPage, 900);
    results.overflowChecks["classifier_mobile_390x844"] = await checkOverflow(mPage);
    await mPage.screenshot({ path: path.join(OUT_DIR, "19_classifier_mobile_390x844.png"), fullPage: true });
    results.screenshots.push("19_classifier_mobile_390x844.png");
    console.log("CAPTURED: 19_classifier_mobile_390x844.png");
    await mobileCtx.close();

    results.consoleErrors = consoleErrors;
    results.pageErrors = pageErrors;
    results.failedRequests = failedRequests;
    fs.writeFileSync(REPORT_PATH, JSON.stringify(results, null, 2), "utf-8");
    console.log("\n=== VISUAL QA REPORT ===");
    console.log("Screenshots:", results.screenshots.length);
    console.log("Console errors:", consoleErrors.length);
    console.log("Page errors:", pageErrors.length);
    console.log("Failed requests:", failedRequests.length);
    console.log("Theme persistence:", results.themePersistence);
    console.log("Default theme:", results.defaultTheme);
    console.log("Sidebar widths:", results.sidebarCollapsedWidth, "->", results.sidebarExpandedWidth);
    console.log("WebGPU available (headless Chromium):", results.webgpuAvailable);
    console.log("WebGPU adapter available (headless Chromium):", results.webgpuAdapterAvailable);
    console.log("Active background engine:", results.backgroundEngine);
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
