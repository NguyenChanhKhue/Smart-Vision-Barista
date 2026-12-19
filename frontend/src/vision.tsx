import { createRoot } from 'react-dom/client';
import { ScanLine, ClipboardList } from 'lucide-react';
import '@fontsource-variable/plus-jakarta-sans';
import '@fontsource-variable/inter';
import './index.css';
import './styles/tokens.css';
import { DrinkScanner } from './features/order-queue/components/DrinkCheck';

createRoot(document.getElementById('root')!).render(
  <>
    <header className="border-b border-gray-200 bg-white">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-4 sm:px-7">
        <div className="flex items-center gap-2 font-bold sm:text-lg">
          <span className="rounded-lg bg-primary-600 p-2 text-white"><ScanLine size={22} /></span>
          Smart Vision Barista
        </div>
        <div className="flex gap-4 font-medium text-primary-700">
          <a className="hidden sm:inline hover:underline" href="/lab">Phân tích HSV V2</a>
          <a className="flex items-center gap-2 hover:underline" href="/orders">
            <ClipboardList className="hidden size-4 sm:block" />Quầy pha chế
          </a>
        </div>
      </div>
    </header>
    <main className="mx-auto max-w-6xl px-4 py-6 sm:px-7 sm:py-9">
      <h1 className="mb-2 text-2xl font-bold sm:text-3xl">Quét đồ uống</h1>
      <p className="mb-6 text-gray-600">Đặt các ly cách nhau để hệ thống tách và nhận diện từng ly.</p>
      <DrinkScanner />
    </main>
  </>,
);
