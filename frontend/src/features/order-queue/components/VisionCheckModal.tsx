import { useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, RotateCcw } from 'lucide-react';
import { toast } from 'sonner';
import { isApiError } from '@/shared/api';
import { Button, Modal } from '@/shared/ui';
import type { OrderDetail } from '@/shared/types';
import { orderApi } from '@/shared/api';

export type VisionResult = Awaited<ReturnType<typeof orderApi.checkVision>>;

interface VisionCheckModalProps {
  open: boolean;
  order: OrderDetail;
  onClose: () => void;
  onPassConfirmed: () => void;
  onOrderReload: () => void;
}

type CameraStatus = 'starting' | 'ready' | 'error';

function cameraError(error: unknown): string {
  const name = (error as { name?: string } | null)?.name;
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Không có quyền truy cập máy ảnh. Hãy cho phép camera trong cài đặt trình duyệt.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return 'Không tìm thấy camera trên thiết bị này.';
  }
  if (name === 'NotReadableError') {
    return 'Camera đang được ứng dụng khác sử dụng.';
  }
  return 'Không mở được camera. Hãy thử lại.';
}

export function VisionCheckModal({
  open,
  order,
  onClose,
  onPassConfirmed,
  onOrderReload,
}: VisionCheckModalProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const requestRef = useRef(0);
  const orderIdRef = useRef(order.id);
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('starting');
  const [cameraMessage, setCameraMessage] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<VisionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    orderIdRef.current = order.id;
  }, [order.id]);

  useEffect(() => {
    if (!open) return;
    let stopped = false;

    async function startCamera() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraStatus('error');
        setCameraMessage('Trình duyệt không hỗ trợ camera (cần HTTPS hoặc localhost).');
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 } },
          audio: false,
        });
        if (stopped) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        streamRef.current = stream;
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play().catch(() => undefined);
        }
        setCameraStatus('ready');
      } catch (cameraErrorValue) {
        if (!stopped) {
          setCameraStatus('error');
          setCameraMessage(cameraError(cameraErrorValue));
        }
      }
    }

    void startCamera();
    return () => {
      stopped = true;
      requestRef.current += 1;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    };
  }, [open, order.id]);

  const close = () => {
    requestRef.current += 1;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setResult(null);
    setError(null);
    setSubmitting(false);
    onClose();
  };

  const captureAndCheck = async () => {
    if (submitting) return;
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth === 0) {
      setError('Camera chưa sẵn sàng. Hãy chờ khung hình ổn định rồi chụp lại.');
      return;
    }

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) {
      setError('Không thể xử lý ảnh chụp.');
      return;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, 'image/jpeg', 0.92),
    );
    if (!blob) {
      setError('Không thể tạo ảnh JPEG. Hãy chụp lại.');
      return;
    }
    if (blob.size > 5 * 1024 * 1024) {
      setError('Ảnh vượt quá 5 MB. Hãy chụp lại.');
      return;
    }

    const requestId = ++requestRef.current;
    const submittedOrderId = order.id;
    setSubmitting(true);
    setError(null);
    setResult(null);

    try {
      const checked = await orderApi.checkVision(submittedOrderId, {
        image: blob,
        version: order.version,
        mode: 'preview',
      });
      if (requestId !== requestRef.current || submittedOrderId !== orderIdRef.current) return;
      setResult(checked);
      if (checked.result === 'pass') toast.success('AI xác nhận đúng món.');
      if (checked.result === 'wrong_drink') toast.warning('Ly không khớp món đang chờ.');
      if (checked.result === 'retake') toast.warning(checked.reason ?? 'Cần chụp lại ảnh ly.');
    } catch (requestError) {
      if (requestId !== requestRef.current || submittedOrderId !== orderIdRef.current) return;
      if (isApiError(requestError) && requestError.status === 409) {
        setError('Phiên đơn đã thay đổi. Hãy tải lại đơn trước khi chụp tiếp.');
        onOrderReload();
      } else {
        setError(
          isApiError(requestError)
            ? requestError.message
            : 'Không thể gửi ảnh kiểm tra. Hãy thử lại.',
        );
      }
    } finally {
      if (requestId === requestRef.current) setSubmitting(false);
    }
  };

  const confirmPass = () => {
    onPassConfirmed();
  };

  const expectedName = order.items.length === 1
    ? order.items[0].productName
    : `${order.items.length} món trong đơn`;

  return (
    <Modal open={open} onClose={close} title="Kiểm tra ly bằng camera" size="lg">
      <div className="space-y-4">
        <div className="rounded-md border border-gray-200 bg-gray-50 p-3">
          <p className="text-caption text-gray-500">Món đang chờ</p>
          <p className="font-semibold text-gray-900">{expectedName}</p>
        </div>

        {cameraStatus === 'error' ? (
          <div role="alert" className="rounded-md border border-warning/40 bg-warning-soft p-4 text-warning-strong">
            <div className="flex items-start gap-2">
              <CameraOff className="mt-0.5 size-5 shrink-0" aria-hidden />
              <p>{cameraMessage}</p>
            </div>
          </div>
        ) : (
          <div className="relative aspect-video overflow-hidden rounded-lg bg-gray-900">
            <video
              ref={videoRef}
              muted
              playsInline
              aria-label="Camera kiểm tra ly"
              className="size-full object-cover"
            />
            <div className="pointer-events-none absolute inset-[12%] rounded-lg border-2 border-white/90 shadow-[0_0_0_9999px_rgba(0,0,0,0.25)]" aria-hidden />
            {cameraStatus === 'starting' && (
              <p role="status" className="absolute inset-0 flex items-center justify-center text-white">
                Đang mở camera…
              </p>
            )}
          </div>
        )}

        {error && (
          <p role="alert" className="rounded-md bg-error-soft p-3 text-caption text-error-strong">
            {error}
          </p>
        )}

        {result && (
          <div
            role="status"
            className={result.result === 'pass'
              ? 'rounded-md border border-success/30 bg-success-soft p-4 text-success-strong'
              : 'rounded-md border border-warning/40 bg-warning-soft p-4 text-warning-strong'}
          >
            {result.result === 'pass' && (
              <p className="font-semibold">Đúng món — {result.predictedLabel ?? expectedName}</p>
            )}
            {result.result === 'wrong_drink' && (
              <p className="font-semibold">
                Sai món
                {result.predictedLabel ? ` — AI nhận ${result.predictedLabel}` : ''}
              </p>
            )}
            {result.result === 'retake' && (
              <p className="font-semibold">{result.reason ?? 'Cần chụp lại ảnh ly.'}</p>
            )}
            {typeof result.confidence === 'number' && (
              <p className="mt-1 text-caption">Độ tin cậy: {(result.confidence * 100).toFixed(1)}%</p>
            )}
          </div>
        )}

        <div className="flex flex-wrap justify-end gap-2">
          {cameraStatus === 'ready' && (
            <Button
              variant="ai"
              leftIcon={<Camera className="size-4" aria-hidden />}
              loading={submitting}
              onClick={() => void captureAndCheck()}
            >
              Chụp &amp; kiểm tra
            </Button>
          )}
          {result?.result === 'pass' && (
            <Button variant="primary" onClick={confirmPass}>
              Xác nhận đúng món
            </Button>
          )}
          {(result?.result === 'wrong_drink' || result?.result === 'retake') && (
            <Button
              variant="outline"
              leftIcon={<RotateCcw className="size-4" aria-hidden />}
              onClick={() => {
                setResult(null);
                setError(null);
              }}
            >
              Chụp lại
            </Button>
          )}
          <Button variant="outline" onClick={close}>
            Đóng
          </Button>
        </div>
      </div>
    </Modal>
  );
}
