export class CameraController {
  constructor(video) {
    this.video = video;
    this.stream = null;
  }

  async open() {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("当前环境无法使用摄像头，请改为上传图片");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    this.video.srcObject = this.stream;
    if (this.video.readyState < HTMLMediaElement.HAVE_METADATA) {
      await new Promise((resolve) =>
        this.video.addEventListener("loadedmetadata", resolve, { once: true }),
      );
    }
    await this.video.play();
  }

  async capture() {
    if (!this.video.videoWidth || !this.video.videoHeight)
      throw new Error("摄像头尚未准备好");
    const canvas = document.createElement("canvas");
    canvas.width = this.video.videoWidth;
    canvas.height = this.video.videoHeight;
    canvas.getContext("2d").drawImage(this.video, 0, 0);
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        (value) =>
          value ? resolve(value) : reject(new Error("拍照失败，请重试")),
        "image/jpeg",
        0.95,
      );
    });
    return new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
  }

  close() {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.video.srcObject = null;
    this.stream = null;
  }
}
