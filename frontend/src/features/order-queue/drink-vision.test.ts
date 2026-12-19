import { describe, expect, it } from 'vitest';
import { compareDrink, drinkClassForProduct } from './drink-vision';

describe('Đối chiếu món đã đặt', () => {
  it('nhận diện tên trong menu và bỏ qua món ngoài ba lớp', () => {
    expect(drinkClassForProduct('Cà Phê Đen Đá')).toBe('cafe_den');
    expect(drinkClassForProduct('Bạc Xỉu Sài Gòn')).toBe('bac_xiu');
    expect(drinkClassForProduct('Trà Đào Cam Sả')).toBe('tra_dao');
    expect(drinkClassForProduct('Trà đào sữa')).toBeUndefined();
  });

  it('so với dòng món đang quét, kể cả khi món nhận diện thuộc dòng khác trong đơn', () => {
    const prediction = { predicted_class: 'tra_dao', confidence: 0.95, is_confident: true } as const;
    expect(compareDrink('tra_dao', prediction).tone).toBe('success');
    expect(compareDrink('bac_xiu', prediction)).toMatchObject({
      tone: 'error', title: 'Sai món đã đặt', suggestion: expect.any(String),
    });
  });

  it('yêu cầu kiểm tra thủ công khi độ tin cậy thấp dù tên món trùng khớp', () => {
    const prediction = { predicted_class: 'bac_xiu', confidence: 0.735, is_confident: false } as const;
    expect(compareDrink('bac_xiu', prediction).tone).toBe('warning');
    expect(compareDrink('tra_dao', prediction).tone).toBe('warning');
  });
});
