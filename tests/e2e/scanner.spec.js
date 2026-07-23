import { expect, test } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

const fixture = path.resolve("tests/fixtures/generated-document.jpg");
const screenshotDir = path.resolve("test-results/manual");

async function expectNoHorizontalOverflow(page) {
  const dimensions = await page.evaluate(() => ({
    documentWidth: document.documentElement.scrollWidth,
    viewportWidth: document.documentElement.clientWidth,
  }));
  expect(dimensions.documentWidth).toBeLessThanOrEqual(
    dimensions.viewportWidth,
  );
}

test.beforeAll(() => fs.mkdirSync(screenshotDir, { recursive: true }));

test("upload, adjust, process, switch modes, download, and finish", async ({
  page,
}, testInfo) => {
  await page.goto("/");
  await expect(page.locator("#screen-idle")).toBeVisible();
  await expectNoHorizontalOverflow(page);
  await page.screenshot({
    path: path.join(screenshotDir, `${testInfo.project.name}-idle.png`),
    fullPage: true,
  });

  await page.locator("#file-input").setInputFiles(fixture);
  await expect(page.locator("#screen-editor")).toBeVisible();
  const canvas = page.locator("#editor-canvas");
  await expect(canvas).toBeVisible();
  await expect
    .poll(() => canvas.evaluate((node) => node.width * node.height))
    .toBeGreaterThan(0);
  const nonBlank = await canvas.evaluate((node) => {
    const data = node
      .getContext("2d")
      .getImageData(0, 0, node.width, node.height).data;
    for (let index = 0; index < data.length; index += 64) {
      if (data[index] || data[index + 1] || data[index + 2] || data[index + 3])
        return true;
    }
    return false;
  });
  expect(nonBlank).toBe(true);

  const box = await canvas.boundingBox();
  if (!box) throw new Error("editor canvas has no bounding box");
  const imageScale = Math.min(box.width / 1200, box.height / 900);
  const imageWidth = 1200 * imageScale;
  const imageHeight = 900 * imageScale;
  const imageX = box.x + (box.width - imageWidth) / 2;
  const imageY = box.y + (box.height - imageHeight) / 2;
  await page.mouse.move(
    imageX + imageWidth * 0.14,
    imageY + imageHeight * 0.12,
  );
  await page.mouse.down();
  await page.mouse.move(
    imageX + imageWidth * 0.16,
    imageY + imageHeight * 0.14,
  );
  await page.mouse.up();
  await page.screenshot({
    path: path.join(screenshotDir, `${testInfo.project.name}-editor.png`),
    fullPage: true,
  });

  await page.locator("#process-button").click();
  await expect(page.locator("#screen-result")).toBeVisible();
  await expect(page.locator("#result-image")).toHaveAttribute(
    "src",
    /results\/color/,
  );
  await expect
    .poll(() =>
      page.locator("#result-image").evaluate((image) => image.naturalWidth),
    )
    .toBeGreaterThan(0);
  await page.locator('[data-mode="bw"]').click();
  await expect(page.locator("#result-image")).toHaveAttribute(
    "src",
    /results\/bw/,
  );
  const downloadPromise = page.waitForEvent("download");
  await page.locator("#download-button").click();
  expect((await downloadPromise).suggestedFilename()).toBe("scan-bw.png");
  await expectNoHorizontalOverflow(page);
  await page.screenshot({
    path: path.join(screenshotDir, `${testInfo.project.name}-result.png`),
    fullPage: true,
  });

  await page.locator("#finish-button").click();
  await expect(page.locator("#screen-idle")).toBeVisible();
});

test("camera denial keeps the upload fallback available", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: async () => {
          throw new DOMException("denied", "NotAllowedError");
        },
      },
    });
  });
  await page.goto("/");
  await page.locator("#open-camera-button").click();
  await expect(page.locator("#camera-message")).toContainText("权限");
  await expect(page.locator("#camera-upload-button")).toBeVisible();
  await expectNoHorizontalOverflow(page);
});

test("camera captures one local frame into the editor", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: async () => {
          const canvas = document.createElement("canvas");
          canvas.width = 800;
          canvas.height = 600;
          const context = canvas.getContext("2d");
          context.fillStyle = "#202522";
          context.fillRect(0, 0, 800, 600);
          context.fillStyle = "#f7f7f2";
          context.fillRect(100, 70, 600, 460);
          context.fillStyle = "#202522";
          context.font = "bold 42px sans-serif";
          context.fillText("DOCUMENT", 170, 150);
          return canvas.captureStream(1);
        },
      },
    });
  });
  await page.goto("/");
  await page.locator("#open-camera-button").click();
  await expect
    .poll(() =>
      page.locator("#camera-video").evaluate((video) => video.videoWidth),
    )
    .toBeGreaterThan(0);
  await page.locator("#capture-button").click();
  await expect(page.locator("#screen-editor")).toBeVisible();
  await expect(page.locator("#camera-video")).toHaveJSProperty(
    "srcObject",
    null,
  );
});
