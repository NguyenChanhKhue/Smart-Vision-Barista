export function cameraError(error: unknown) {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Bạn cần cho phép trình duyệt truy cập camera. Bạn cũng có thể chọn ảnh bên dưới.';
  }
  return 'Không mở được camera. Hãy kiểm tra thiết bị hoặc chọn ảnh bên dưới.';
}

export async function captureFrame(video: HTMLVideoElement): Promise<Blob> {
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const context = canvas.getContext('2d');
  if (!context || !canvas.width || !canvas.height) throw new Error('Camera chưa có ảnh. Hãy thử lại.');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const image = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
  if (!image) throw new Error('Không chụp được ảnh. Hãy thử lại.');
  return image;
}
