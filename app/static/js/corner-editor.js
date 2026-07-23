import {
  canvasToNormalized,
  fitContain,
  normalizedToCanvas,
  pointerInCanvas,
} from "./geometry.js";

export class CornerEditor {
  constructor({ canvas, onChange = () => {} }) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.onChange = onChange;
    this.image = null;
    this.corners = [];
    this.initialCorners = [];
    this.imageRect = null;
    this.activeIndex = -1;
    this.pointerId = null;
    this.onPointerDown = this.onPointerDown.bind(this);
    this.onPointerMove = this.onPointerMove.bind(this);
    this.onPointerUp = this.onPointerUp.bind(this);
    canvas.addEventListener("pointerdown", this.onPointerDown);
    canvas.addEventListener("pointermove", this.onPointerMove);
    canvas.addEventListener("pointerup", this.onPointerUp);
    canvas.addEventListener("pointercancel", this.onPointerUp);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
  }

  async load(imageUrl, corners) {
    this.assertCorners(corners);
    const image = new Image();
    image.decoding = "async";
    const loaded = new Promise((resolve, reject) => {
      image.addEventListener("load", resolve, { once: true });
      image.addEventListener(
        "error",
        () => reject(new Error("预览图片加载失败")),
        { once: true },
      );
    });
    image.src = imageUrl;
    await loaded;
    this.image = image;
    this.initialCorners = corners.map((point) => ({ ...point }));
    this.corners = corners.map((point) => ({ ...point }));
    this.resize();
  }

  assertCorners(corners) {
    const valid =
      Array.isArray(corners) &&
      corners.length === 4 &&
      corners.every(
        (point) =>
          Number.isFinite(point.x) &&
          Number.isFinite(point.y) &&
          point.x >= 0 &&
          point.x <= 1 &&
          point.y >= 0 &&
          point.y <= 1,
      );
    if (!valid) throw new Error("四角坐标无效");
  }

  setCorners(corners) {
    this.assertCorners(corners);
    this.corners = corners.map((point) => ({ ...point }));
    this.render();
  }

  getCorners() {
    return this.corners.map((point) => ({ ...point }));
  }

  reset() {
    this.setCorners(this.initialCorners);
    this.onChange(this.getCorners());
  }

  resize() {
    const width = Math.max(1, this.canvas.clientWidth);
    const height = Math.max(1, this.canvas.clientHeight);
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    this.context.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.render();
  }

  render() {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    this.context.clearRect(0, 0, width, height);
    if (!this.image || this.corners.length !== 4) return;
    this.imageRect = fitContain(
      width,
      height,
      this.image.naturalWidth,
      this.image.naturalHeight,
    );
    const rect = this.imageRect;
    this.context.drawImage(this.image, rect.x, rect.y, rect.width, rect.height);
    const points = this.corners.map((point) => normalizedToCanvas(point, rect));

    this.context.save();
    this.context.beginPath();
    this.context.rect(rect.x, rect.y, rect.width, rect.height);
    this.context.moveTo(points[0].x, points[0].y);
    points.slice(1).forEach((point) => this.context.lineTo(point.x, point.y));
    this.context.closePath();
    this.context.fillStyle = "rgba(10, 16, 12, 0.54)";
    this.context.fill("evenodd");
    this.context.restore();

    this.context.beginPath();
    this.context.moveTo(points[0].x, points[0].y);
    points.slice(1).forEach((point) => this.context.lineTo(point.x, point.y));
    this.context.closePath();
    this.context.lineWidth = 3;
    this.context.strokeStyle = "#43d18b";
    this.context.stroke();

    points.forEach((point, index) => {
      this.context.beginPath();
      this.context.arc(
        point.x,
        point.y,
        index === this.activeIndex ? 10 : 8,
        0,
        Math.PI * 2,
      );
      this.context.fillStyle = "#ffffff";
      this.context.fill();
      this.context.lineWidth = 3;
      this.context.strokeStyle = "#19704d";
      this.context.stroke();
    });
    if (this.activeIndex >= 0) this.drawMagnifier(points[this.activeIndex]);
  }

  drawMagnifier(activePoint) {
    const normalized = this.corners[this.activeIndex];
    const size = 112;
    const radius = size / 2;
    const centerX =
      activePoint.x < this.canvas.clientWidth / 2
        ? activePoint.x + 84
        : activePoint.x - 84;
    const centerY = Math.max(
      radius + 8,
      Math.min(this.canvas.clientHeight - radius - 8, activePoint.y - 80),
    );
    const sourceSize =
      Math.min(this.image.naturalWidth, this.image.naturalHeight) * 0.12;
    const sourceX = normalized.x * this.image.naturalWidth - sourceSize / 2;
    const sourceY = normalized.y * this.image.naturalHeight - sourceSize / 2;
    this.context.save();
    this.context.beginPath();
    this.context.arc(centerX, centerY, radius, 0, Math.PI * 2);
    this.context.clip();
    this.context.imageSmoothingEnabled = false;
    this.context.drawImage(
      this.image,
      sourceX,
      sourceY,
      sourceSize,
      sourceSize,
      centerX - radius,
      centerY - radius,
      size,
      size,
    );
    this.context.strokeStyle = "rgba(25, 112, 77, 0.9)";
    this.context.lineWidth = 1;
    this.context.beginPath();
    this.context.moveTo(centerX - 15, centerY);
    this.context.lineTo(centerX + 15, centerY);
    this.context.moveTo(centerX, centerY - 15);
    this.context.lineTo(centerX, centerY + 15);
    this.context.stroke();
    this.context.restore();
    this.context.beginPath();
    this.context.arc(centerX, centerY, radius, 0, Math.PI * 2);
    this.context.lineWidth = 3;
    this.context.strokeStyle = "#ffffff";
    this.context.stroke();
  }

  onPointerDown(event) {
    if (!this.imageRect) return;
    const pointer = pointerInCanvas(event, this.canvas);
    const points = this.corners.map((point) =>
      normalizedToCanvas(point, this.imageRect),
    );
    let nearest = -1;
    let distance = 29;
    points.forEach((point, index) => {
      const candidate = Math.hypot(pointer.x - point.x, pointer.y - point.y);
      if (candidate < distance) {
        nearest = index;
        distance = candidate;
      }
    });
    if (nearest < 0) return;
    this.activeIndex = nearest;
    this.pointerId = event.pointerId;
    this.canvas.setPointerCapture(event.pointerId);
    this.render();
  }

  onPointerMove(event) {
    if (
      event.pointerId !== this.pointerId ||
      this.activeIndex < 0 ||
      !this.imageRect
    )
      return;
    this.corners[this.activeIndex] = canvasToNormalized(
      pointerInCanvas(event, this.canvas),
      this.imageRect,
    );
    this.onChange(this.getCorners());
    this.render();
  }

  onPointerUp(event) {
    if (event.pointerId !== this.pointerId) return;
    if (this.canvas.hasPointerCapture(event.pointerId))
      this.canvas.releasePointerCapture(event.pointerId);
    this.activeIndex = -1;
    this.pointerId = null;
    this.render();
  }

  destroy() {
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("pointercancel", this.onPointerUp);
    this.resizeObserver.disconnect();
    this.image = null;
  }
}
