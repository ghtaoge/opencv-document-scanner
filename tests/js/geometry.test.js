import test from "node:test";
import assert from "node:assert/strict";
import {
  canvasToNormalized,
  fitContain,
  normalizedToCanvas,
} from "../../app/static/js/geometry.js";

test("fitContain letterboxes a portrait image in a landscape canvas", () => {
  assert.deepEqual(fitContain(1200, 800, 600, 800), {
    x: 300,
    y: 0,
    width: 600,
    height: 800,
  });
});

test("normalized coordinates round-trip through the fitted image", () => {
  const rect = fitContain(1200, 800, 600, 800);
  const canvasPoint = normalizedToCanvas({ x: 0.25, y: 0.75 }, rect);
  assert.deepEqual(canvasPoint, { x: 450, y: 600 });
  assert.deepEqual(canvasToNormalized(canvasPoint, rect), { x: 0.25, y: 0.75 });
});

test("canvas points outside the image clamp to normalized bounds", () => {
  const rect = { x: 100, y: 50, width: 400, height: 300 };
  assert.deepEqual(canvasToNormalized({ x: 0, y: 999 }, rect), { x: 0, y: 1 });
});
