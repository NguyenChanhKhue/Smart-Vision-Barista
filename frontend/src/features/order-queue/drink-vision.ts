import { z } from 'zod';

const drinkClass = z.enum(['bac_xiu', 'cafe_den', 'tra_dao']);
export type DrinkClass = z.infer<typeof drinkClass>;

export const DRINK_LABEL: Record<DrinkClass, string> = {
  bac_xiu: 'Bạc xỉu',
  cafe_den: 'Cà phê đen',
  tra_dao: 'Trà đào',
};

const menuNames = new Map<string, DrinkClass>([
  ['bac xiu', 'bac_xiu'],
  ['bac xiu sai gon', 'bac_xiu'],
  ['ca phe den', 'cafe_den'],
  ['ca phe den da', 'cafe_den'],
  ['ca phe den nong', 'cafe_den'],
  ['cafe den', 'cafe_den'],
  ['cafe den da', 'cafe_den'],
  ['cafe den nong', 'cafe_den'],
  ['tra dao', 'tra_dao'],
  ['tra dao cam sa', 'tra_dao'],
]);

export function drinkClassForProduct(name: string): DrinkClass | undefined {
  const normalized = name.toLowerCase().normalize('NFD')
    .replace(/\p{M}/gu, '')
    .replace(/đ/g, 'd')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
  return menuNames.get(normalized);
}

const predictionSchema = z.object({
  predicted_class: drinkClass,
  confidence: z.number().min(0).max(1),
  is_confident: z.boolean(),
});

export type DrinkPrediction = z.infer<typeof predictionSchema>;

export function compareDrink(expected: DrinkClass, prediction: DrinkPrediction) {
  if (!prediction.is_confident) {
    return {
      tone: 'warning',
      title: prediction.predicted_class === expected ? 'Cần kiểm tra lại' : 'Có thể sai món',
      suggestion: 'Độ tin cậy thấp. Hãy chụp lại một ly trong ánh sáng tốt hoặc kiểm tra trực tiếp trước khi giao.',
    } as const;
  }
  if (prediction.predicted_class === expected) {
    return { tone: 'success', title: 'Đúng món đã đặt', suggestion: null } as const;
  }
  return {
    tone: 'error',
    title: 'Sai món đã đặt',
    suggestion: 'Hãy kiểm tra nhãn ly, lấy đúng món trong đơn rồi quét lại trước khi giao.',
  } as const;
}

const scanSchema = z.object({
  width: z.number().positive(),
  height: z.number().positive(),
  elapsed_ms: z.number().nonnegative(),
  cups: z.array(z.object({
    box: z.tuple([z.number(), z.number(), z.number(), z.number()]),
    preview: z.string(),
    knn: z.object({
      predicted_class: drinkClass,
      score: z.number().min(0).max(1),
      k: z.number().positive(),
      reason: z.string().nullable(),
      nearest_distance: z.number(),
      threshold: z.number(),
      neighbors: z.array(z.object({index:z.number(), distance:z.number(), label:z.string()})),
    }),
    yolo: predictionSchema.nullable(),
  })),
});

export type ScanResult = z.infer<typeof scanSchema>;

export async function scanDrinks(image: Blob, signal: AbortSignal): Promise<ScanResult> {
  const form = new FormData();
  form.append('file', image, image instanceof File ? image.name : 'camera.jpg');
  const response = await fetch('/vision/scan', { method: 'POST', body: form, signal });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(data?.error ?? 'Không kết nối được dịch vụ quét ly.');
  const result = scanSchema.safeParse(data);
  if (!result.success) throw new Error('Dịch vụ quét trả về kết quả không hợp lệ.');
  return result.data;
}
