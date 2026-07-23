# OpenCV 文档扫描器

一个本地运行的 Web 文档扫描案例。上传照片或通过浏览器摄像头拍照后，应用会融合边缘、区域和直线检测结果，自动裁剪并完成透视矫正。可靠检测会直接生成扫描件，不确定的检测才进入四角编辑器；处理结果提供原图、增强、锐化、灰度和黑白五种滤镜。

## 功能边界

- 输入：JPEG、PNG、WebP，单张最大 15 MB、3000 万像素，宽高均不少于 160 px。
- 自动流程：高置信度检测直接透视矫正，低置信度检测要求人工确认四角；结果页始终可以重新校正。
- 输出：原图、增强、锐化和灰度使用 JPEG，黑白使用 PNG；最长边不超过 6000 px。
- 临时任务：不使用数据库，不提供历史列表。点击完成时主动删除，异常退出的任务最多保留 30 分钟。
- 摄像头：只上传拍下的单帧，不上传连续视频；需要 `localhost` 或 HTTPS 安全上下文。
- 自动摆正仅指纸张四角检测与透视矫正，不包含页面方向旋转、文字基线纠偏或曲面展平。
- 当前版本不包含 OCR、PDF、多页扫描、账户、云同步或批注功能。

## 环境要求

- Python 3.11+
- Node.js 24+（仅 JavaScript 与浏览器测试需要）

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
npm install
npx playwright install chromium
```

## 启动

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

访问 `http://127.0.0.1:8000`。

任务锁位于当前应用进程内，因此该案例按单 Uvicorn worker 运行。若扩展为多进程部署，应先把锁和任务元数据迁移到跨进程存储。

## API

| 方法     | 路径                             | 说明                              |
| -------- | -------------------------------- | --------------------------------- |
| `GET`    | `/api/health`                    | 健康检查与 OpenCV 版本            |
| `POST`   | `/api/scans`                     | 上传图片并检测文档边缘            |
| `GET`    | `/api/scans/{id}/preview`        | 获取临时预览图                    |
| `POST`   | `/api/scans/{id}/process`        | 提交归一化四角并生成结果          |
| `GET`    | `/api/scans/{id}/results/{mode}` | 获取 `original`、`enhanced`、`sharpen`、`gray` 或 `bw` 结果 |
| `DELETE` | `/api/scans/{id}`                | 幂等删除任务                      |

错误统一返回：

```json
{
  "error": {
    "code": "INVALID_CORNERS",
    "message": "四角范围无效，请重新调整",
    "details": {}
  }
}
```

## 临时文件与隐私

原始图片、预览和结果只存放在随机 UUID 命名的任务目录中。任务 ID 不接受路径形式，图片响应禁止浏览器缓存。用户完成或取消后前端请求删除整个目录；应用启动时及运行期间也会清理超过 30 分钟的任务。服务端日志不记录图片内容、任务文件路径或响应堆栈。

## 验证

```powershell
python -m pytest -q
npm run test:js
npm run test:e2e
```

测试图片由 `scripts/generate_test_fixtures.py` 在本机确定性生成，不包含个人文档，也不需要网络资源。

## 第三方资源

界面图标来自 [Lucide](https://lucide.dev/)，按 ISC License 使用。OpenCV、FastAPI、Pillow、NumPy 与 Playwright 分别遵循其上游许可证。
