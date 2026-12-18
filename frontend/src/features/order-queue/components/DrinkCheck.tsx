import { useEffect, useRef, useState } from 'react';
import { Camera, ScanLine } from 'lucide-react';
import { Badge, Button, Modal } from '@/shared/ui';
import { cn } from '@/shared/lib/cn';
import { compareDrink, DRINK_LABEL, predictDrink, type DrinkClass, type DrinkPrediction } from '../drink-vision';

const resultStyle = {
  success: 'border-emerald-300 bg-emerald-50 text-emerald-900',
  warning: 'border-warning/40 bg-warning-soft text-warning-strong',
  error: 'border-error/30 bg-error-soft text-error-strong',
};
const confidenceFormat = new Intl.NumberFormat('vi-VN', { style: 'percent', maximumFractionDigits: 1 });

export function DrinkCheck({ expected, productName }: { expected: DrinkClass; productName: string }) {
  const [open, setOpen] = useState(false);
  const [prediction, setPrediction] = useState<DrinkPrediction | null>(null);
  const result = prediction ? compareDrink(expected, prediction) : null;

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2">
      <Button variant="outline" size="sm" leftIcon={<Camera className="size-4" aria-hidden />}
        aria-label={`Quét món ${productName}`} onClick={() => setOpen(true)}>
        Quét món
      </Button>
      {result && <Badge tone={result.tone}>{result.title}</Badge>}
      <Modal open={open} onClose={() => setOpen(false)} title="Đối chiếu đồ uống">
        <DrinkScanner expected={expected} productName={productName} prediction={prediction} onResult={setPrediction} />
      </Modal>
    </div>
  );
}

function cameraError(error: unknown) {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Bạn cần cho phép trình duyệt truy cập camera. Bạn cũng có thể chọn ảnh bên dưới.';
  }
  return 'Không mở được camera. Hãy kiểm tra thiết bị hoặc chọn ảnh bên dưới.';
}

async function captureFrame(video: HTMLVideoElement): Promise<Blob> {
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

function DrinkScanner({ expected, productName, prediction, onResult }: {
  expected: DrinkClass;
  productName: string;
  prediction: DrinkPrediction | null;
  onResult: (value: DrinkPrediction | null) => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const requestRef = useRef<AbortController | null>(null);
  const [cameraMessage, setCameraMessage] = useState('Đang mở camera…');
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const result = prediction ? compareDrink(expected, prediction) : null;

  useEffect(() => {
    const video = videoRef.current;
    let closed = false;
    let stream: MediaStream | undefined;

    async function startCamera() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraMessage('Camera cần HTTPS hoặc localhost. Bạn có thể chọn ảnh bên dưới.');
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false });
        if (closed || !video) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        video.srcObject = stream;
        await video.play();
        if (!closed) {
          setReady(true);
          setCameraMessage('Đặt một ly giữa khung hình, rồi bấm Chụp và quét.');
        }
      } catch (error) {
        stream?.getTracks().forEach((track) => track.stop());
        if (!closed) setCameraMessage(cameraError(error));
      }
    }

    void startCamera();
    return () => {
      closed = true;
      requestRef.current?.abort();
      if (video) video.srcObject = null;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  async function scan(getImage: () => Blob | Promise<Blob>) {
    if (requestRef.current) return;
    const request = new AbortController();
    requestRef.current = request;
    setBusy(true);
    setError(null);
    onResult(null);
    try {
      const image = await getImage();
      const signal = AbortSignal.any([request.signal, AbortSignal.timeout(15_000)]);
      const prediction = await predictDrink(image, signal);
      if (!request.signal.aborted) onResult(prediction);
    } catch (error) {
      if (request.signal.aborted) return;
      const message = error instanceof DOMException && error.name === 'TimeoutError'
        ? 'Dịch vụ nhận diện phản hồi quá lâu. Hãy thử lại.'
        : error instanceof Error && !(error instanceof TypeError)
          ? error.message
          : 'Không kết nối được dịch vụ nhận diện. Hãy kiểm tra API Vision rồi thử lại.';
      setError(message);
    } finally {
      requestRef.current = null;
      if (!request.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="space-y-3">
      <p className="text-body text-gray-600">Món cần kiểm tra <strong className="text-gray-900">{productName}</strong></p>
      <div className={cn('overflow-hidden rounded-lg bg-gray-900', ready ? 'block' : 'hidden')}>
        <video ref={videoRef} muted playsInline aria-label="Camera quét đồ uống" className="aspect-video w-full object-contain" />
      </div>
      <p role="status" className="text-caption text-gray-600">{cameraMessage}</p>
      <div className="flex flex-wrap items-end gap-3">
        <Button disabled={!ready} loading={busy} leftIcon={<ScanLine className="size-4" aria-hidden />} onClick={() => {
          const video = videoRef.current;
          if (video) void scan(() => captureFrame(video));
        }}>
          {busy ? 'Đang nhận diện…' : 'Chụp và quét'}
        </Button>
        <label className="min-w-0 grow text-caption text-gray-700">
          Hoặc chọn ảnh
          <input type="file" accept="image/jpeg,image/png,image/webp" disabled={busy}
            className="mt-1 block w-full text-sm file:mr-2 file:rounded file:border-0 file:bg-gray-100 file:px-3 file:py-2"
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = '';
              if (file) void scan(() => file);
            }}
          />
        </label>
      </div>
      {error && <p role="alert" className="rounded-md bg-error-soft p-3 text-error-strong">{error}</p>}
      {result && prediction && (
        <div role="status" className={cn('space-y-1 rounded-lg border p-3', resultStyle[result.tone])}>
          <p className="font-semibold">{result.title}</p>
          <p>AI nhận diện <strong>{DRINK_LABEL[prediction.predicted_class]}</strong> ({confidenceFormat.format(prediction.confidence)})</p>
          {result.suggestion && <p>{result.suggestion}</p>}
        </div>
      )}
    </div>
  );
}
