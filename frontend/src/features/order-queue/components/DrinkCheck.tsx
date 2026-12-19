import { useEffect, useRef, useState } from 'react';
import { Camera, ImagePlus, ScanLine, X } from 'lucide-react';
import { Badge, Button, Modal } from '@/shared/ui';
import { cn } from '@/shared/lib/cn';
import { compareDrink, DRINK_LABEL, scanDrinks, type DrinkClass, type ScanResult } from '../drink-vision';
import { cameraError, captureFrame } from './camera';

const reasons: Record<string, string> = {
  vote: 'Các mẫu gần nhất chưa đồng thuận.',
  distance: 'Màu của ly khác nhiều so với kho mẫu.',
  small: 'Vùng ly nhỏ. Hãy đưa camera lại gần.',
  exposure: 'Điều chỉnh ánh sáng để thấy rõ thân ly.',
  blur: 'Thân ly ít chi tiết. Hãy lấy nét lại.',
};
const sampleNames = { bac_xiu:'Bạc xỉu', ca_phe_den:'Cà phê đen', tra_dao:'Trà đào' };

export function DrinkCheck({ expected, productName }: { expected: DrinkClass; productName: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-2">
      <Button variant="outline" size="sm" leftIcon={<Camera className="size-4" />}
        aria-label={'Quét món ' + productName} onClick={() => setOpen(true)}>Quét món</Button>
      <Modal open={open} onClose={() => setOpen(false)} size="lg" title={'Đối chiếu ' + productName}>
        <DrinkScanner expected={expected} />
      </Modal>
    </div>
  );
}

function CupResult({cup, index, expected}: {
  cup: ScanResult['cups'][number]; index: number; expected?: DrinkClass;
}) {
  const {knn, yolo} = cup;
  const comparison = expected && compareDrink(expected, {
    predicted_class: knn.predicted_class, confidence: knn.score, is_confident: !knn.reason,
  });
  const yoloComparison = expected && yolo && compareDrink(expected, yolo);
  return (
    <article className="rounded-xl border border-gray-200 p-4">
      <div className="flex gap-4">
        <img src={'data:image/jpeg;base64,' + cup.preview} alt={'Vùng ly ' + (index+1)}
          className="h-32 w-24 shrink-0 rounded-lg bg-gray-50 object-contain" />
        <div className="min-w-0 space-y-1.5">
          <p className="text-xs font-medium text-gray-500">Ly {index+1} · KNN</p>
          <h3 className="text-xl font-bold leading-tight">{DRINK_LABEL[knn.predicted_class]}</h3>
          <p className="text-sm text-gray-600">{Math.round(knn.k*knn.score)}/{knn.k} phiếu · d = {knn.nearest_distance.toFixed(3)}</p>
          {comparison && <Badge tone={comparison.tone}>{comparison.title}</Badge>}
          {knn.reason && <p className="text-xs leading-5 text-amber-800">{reasons[knn.reason]}</p>}
        </div>
      </div>
      {yolo && <div className="mt-3 border-t border-gray-200 pt-3">
        YOLO11 · <strong>{DRINK_LABEL[yolo.predicted_class]}</strong> · {(100*yolo.confidence).toFixed(1)}%
        {yoloComparison && <Badge className="ml-2" tone={yoloComparison.tone}>{yoloComparison.title}</Badge>}
        {!yolo.is_confident && <p className="text-amber-800">YOLO có độ tin cậy thấp.</p>}
      </div>}
      <details className="mt-3 text-xs text-gray-600">
        <summary className="cursor-pointer font-medium">Mẫu KNN gần nhất</summary>
        <div className="mt-2 grid grid-cols-3 gap-2">
          {knn.neighbors.map(n => <div key={n.index}>
            <img className="mb-1 h-20 w-full rounded-md object-contain bg-gray-50" alt="" src={'/vision/neighbor/'+n.index}/>
            <p>{sampleNames[n.label as keyof typeof sampleNames]}</p><p>d = {n.distance.toFixed(3)}</p>
          </div>)}
        </div>
        <p className="mt-2">Ngưỡng đối chiếu tại quầy · {knn.threshold.toFixed(3)}</p>
      </details>
    </article>
  );
}

export function DrinkScanner({ expected }: {expected?: DrinkClass}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const captureRef = useRef<HTMLInputElement>(null);
  const requestRef = useRef<AbortController | null>(null);
  const [camera, setCamera] = useState(false);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<ScanResult | null>(null);

  useEffect(() => () => requestRef.current?.abort(), []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  useEffect(() => {
    if (!camera) return;
    const video = videoRef.current;
    let closed = false;
    let stream: MediaStream | undefined;
    async function start() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: {ideal:'environment'}, width: {ideal:1280} }, audio: false,
        });
        if (closed || !video) {
          stream.getTracks().forEach(t => t.stop());
          return;
        }
        video.srcObject = stream;
        await video.play();
        if (!closed) setReady(true);
      } catch (e) {
        if (!closed) {setCamera(false); setError(cameraError(e));}
      }
    }
    void start();
    return () => {
      closed = true;
      if (video) video.srcObject = null;
      stream?.getTracks().forEach(t => t.stop());
    };
  }, [camera]);

  async function scan(getImage: () => Blob | Promise<Blob>) {
    if (requestRef.current) return;
    const request = new AbortController();
    requestRef.current = request;
    setBusy(true);
    setError('');
    setResult(null);
    setPreview('');
    try {
      const image = await getImage();
      if (request.signal.aborted) return;
      setCamera(false);
      setReady(false);
      if (image.size > 12 * 1024 * 1024) throw new Error('Chọn ảnh nhỏ hơn 12 MB.');
      if (!['image/jpeg','image/png','image/webp'].includes(image.type)) throw new Error('Chọn ảnh JPEG, PNG hoặc WebP.');
      setPreview(URL.createObjectURL(image));
      const data = await scanDrinks(image, AbortSignal.any([request.signal, AbortSignal.timeout(30000)]));
      if (!request.signal.aborted) setResult(data);
    } catch (e) {
      if (!request.signal.aborted) setError(e instanceof Error && !(e instanceof TypeError) ? e.message : 'Kiểm tra kết nối với dịch vụ quét ly.');
    } finally {
      requestRef.current = null;
      if (!request.signal.aborted) setBusy(false);
    }
  }

  function selectFile(input: HTMLInputElement) {
    const file = input.files?.[0];
    input.value = '';
    if (file) void scan(() => file);
  }
  function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) return captureRef.current?.click();
    setError('');
    setPreview('');
    setResult(null);
    setReady(false);
    setCamera(true);
  }
  const cups = result?.cups ?? [];
  return (
    <div className={cn('grid items-start gap-5', !expected && 'lg:grid-cols-[1.15fr_1fr]')}>
      <section className="min-w-0 rounded-2xl border border-gray-200 bg-white p-4 sm:p-5">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-bold">Ảnh đầu vào</h2>
          {!expected && <span className="text-xs text-gray-500">JPG, PNG, WebP · 12 MB</span>}
        </div>
        <div className="flex min-h-56 items-center justify-center overflow-hidden rounded-xl bg-stone-100"
          onDragOver={e => e.preventDefault()} onDrop={e => {
            e.preventDefault();
            const file = e.dataTransfer.files[0];
            if (file) void scan(() => file);
          }}>
          {camera ? <video ref={videoRef} muted playsInline className="max-h-96 w-full bg-stone-900 object-contain" /> :
            preview ? <div className="relative">
              <img src={preview} className="block max-h-[48vh] max-w-full" alt="Ảnh đang quét" />
              {result && cups.map(({box:[x,y,w,h],knn},i) =>
                <div key={i} className="absolute rounded border-2 border-emerald-400 shadow-sm"
                  style={{left:x/result.width*100+'%',top:y/result.height*100+'%',width:w/result.width*100+'%',height:h/result.height*100+'%'}}>
                  <span className="absolute left-0 top-0 max-w-full truncate rounded-br bg-emerald-800 px-1.5 py-1 text-xs font-semibold text-white">{i+1} · {DRINK_LABEL[knn.predicted_class]}</span>
                </div>)}
            </div> :
            <button type="button" className="flex w-full flex-col items-center gap-3 py-16 text-gray-600"
              onClick={() => fileRef.current?.click()} disabled={busy}>
              <ImagePlus className="size-9 text-primary-600" />Kéo thả hoặc chọn ảnh đồ uống
            </button>}
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          {camera ? <>
            <Button className="grow" loading={busy} disabled={!ready} leftIcon={<ScanLine size={18}/>}
              onClick={() => {const video = videoRef.current; if (video) void scan(() => captureFrame(video));}}>Chụp và quét</Button>
            <Button variant="outline" onClick={() => setCamera(false)} aria-label="Đóng camera"><X size={18}/></Button>
          </> : <Button className="grow" disabled={busy} leftIcon={<Camera size={18}/>} onClick={startCamera}>Chụp ảnh</Button>}
          <Button className="grow" variant="outline" disabled={busy} leftIcon={<ImagePlus size={18}/>}
            onClick={() => fileRef.current?.click()}>Tải ảnh lên</Button>
        </div>
        <input type="file" ref={fileRef} hidden accept="image/jpeg,image/png,image/webp" onChange={e=>selectFile(e.currentTarget)} />
        <input type="file" ref={captureRef} hidden accept="image/*" capture="environment" onChange={e=>selectFile(e.currentTarget)} />
        {error && <p role="alert" className="mt-3 text-error-strong">{error}</p>}
        {!expected && <div className="mt-5 flex items-center gap-3 border-t border-gray-100 pt-4">
          <span className="text-sm text-gray-500">Thử ảnh mẫu</span>
          {Object.entries(sampleNames).map(([key,name]) => <button type="button" key={key} disabled={busy}
            aria-label={'Mở ảnh mẫu '+name} onClick={() => void scan(async () => (await fetch('/vision/sample/'+key)).blob())}>
            <img src={'/vision/sample/'+key} alt={name} className="size-14 rounded-lg object-cover hover:ring-2 hover:ring-primary-500"/>
          </button>)}
        </div>}
      </section>
      <section aria-live="polite" className="min-w-0 space-y-3 rounded-2xl border border-gray-200 bg-white p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-lg font-bold">Kết quả nhận diện</h2>
          {result && <Badge tone="primary">{cups.length} ly · {Math.round(result.elapsed_ms)} ms</Badge>}
        </div>
        {busy ? <p>Đang tìm và phân loại từng ly…</p> : !result ?
          <p className="text-gray-600">Chụp hoặc tải ảnh để nhận diện bạc xỉu, cà phê đen và trà đào.</p> :
          !cups.length ? <p>Chưa phát hiện ly. Thử chụp rõ thân ly và miệng ly.</p> : <>
            {expected && cups.length > 1 && <p className="text-amber-800">Hãy chụp riêng một ly để đối chiếu với đơn.</p>}
            {cups.map((cup,i) => <CupResult key={i} cup={cup} index={i} expected={cups.length===1 ? expected : undefined}/>)}
            {cups.some(c=>!c.yolo) && <p className="text-xs text-gray-500">YOLO11 chưa trả kết quả. Đang hiển thị dự đoán KNN.</p>}
          </>}
      </section>
    </div>
  );
}
