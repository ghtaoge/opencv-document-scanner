export function fitContain(
  containerWidth,
  containerHeight,
  imageWidth,
  imageHeight,
) {
  const scale = Math.min(
    containerWidth / imageWidth,
    containerHeight / imageHeight,
  );
  const width = imageWidth * scale;
  const height = imageHeight * scale;
  return {
    x: (containerWidth - width) / 2,
    y: (containerHeight - height) / 2,
    width,
    height,
  };
}

export function normalizedToCanvas(point, rect) {
  return {
    x: rect.x + point.x * rect.width,
    y: rect.y + point.y * rect.height,
  };
}

export function canvasToNormalized(point, rect) {
  const clamp = (value) => Math.max(0, Math.min(1, value));
  return {
    x: clamp((point.x - rect.x) / rect.width),
    y: clamp((point.y - rect.y) / rect.height),
  };
}

export function pointerInCanvas(event, canvas) {
  const bounds = canvas.getBoundingClientRect();
  return { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
}
