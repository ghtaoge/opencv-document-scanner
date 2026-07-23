import test from "node:test";
import assert from "node:assert/strict";
import { ApiError, deleteScan, processScan } from "../../app/static/js/api.js";

test("processScan posts normalized corners", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/scans/task-1/process");
    assert.equal(options.method, "POST");
    assert.deepEqual(JSON.parse(options.body), {
      corners: [{ x: 0.1, y: 0.2 }],
    });
    return new Response(JSON.stringify({ task_id: "task-1", results: {} }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  });
  assert.equal(
    (await processScan("task-1", [{ x: 0.1, y: 0.2 }])).task_id,
    "task-1",
  );
});

test("structured server errors become ApiError", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () =>
      new Response(
        JSON.stringify({
          error: { code: "INVALID_CORNERS", message: "四角范围无效" },
        }),
        { status: 422, headers: { "content-type": "application/json" } },
      ),
  );
  await assert.rejects(processScan("task", []), (error) => {
    assert.equal(error instanceof ApiError, true);
    assert.equal(error.code, "INVALID_CORNERS");
    return true;
  });
});

test("delete treats an already missing task as clean", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () =>
      new Response(
        JSON.stringify({
          error: { code: "TASK_NOT_FOUND", message: "任务不存在" },
        }),
        { status: 404, headers: { "content-type": "application/json" } },
      ),
  );
  assert.equal(await deleteScan("missing"), null);
});
