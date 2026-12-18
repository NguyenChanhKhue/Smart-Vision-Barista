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

export async function predictDrink(image: Blob, signal: AbortSignal): Promise<DrinkPrediction> {
  const form = new FormData();
  form.append('file', image, image instanceof File ? image.name : 'camera.jpg');
  const response = await fetch('/vision/predict', { method: 'POST', body: form, signal });
  if (response.status === 413) throw new Error('Ảnh quá lớn. Hãy chọn ảnh nhỏ hơn 5 MB.');
  if (response.status === 400 || response.status === 415) throw new Error('Hãy dùng ảnh JPEG, PNG hoặc WebP hợp lệ.');
  if (!response.ok) throw new Error('Không kết nối được dịch vụ nhận diện. Hãy kiểm tra API Vision rồi thử lại.');
  const result = predictionSchema.safeParse(await response.json().catch(() => null));
  if (!result.success) throw new Error('Dịch vụ nhận diện trả về kết quả không hợp lệ.');
  return result.data;
}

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
