import type { ChangeOrderStatusInput, CreateOrderInput, FulfillmentType, ListOrdersParams, OrderDetail, OrderSource, OrderStatus, Page } from '@/shared/types';
import { http } from './http';
import { guestHeaders, HEADER_IDEMPOTENCY_KEY } from './guest';

const P = '/orders';

/** Branch with the most completed orders; public aggregate only. */
export const getBestSellingBranchId = () => http.get<number | null>('/orders/public/best-selling-branch', { auth: false });

// ── Giỏ hàng QR (spec "4. Order / Giỏ hàng"; guest = X-Table-Session-Code + X-Client-Key + ?source=QR) ──
export interface QrCartOption {
  optionId: number;
  quantity: number;
  optionName?: string | null;
  unitPrice?: number | null;
  isAvailable?: boolean;
}

/** Spec chỉ cố định {id, variant_id, quantity, note, options[]}; các field snapshot bên dưới là TUỲ CHỌN (xem báo cáo, mục Giả định). */
export interface QrCartItem {
  id: number;
  variantId: number;
  quantity: number;
  note: string | null;
  options: QrCartOption[];
  productId?: number | null;
  productName?: string | null;
  productImage?: string | null;
  variantName?: string | null;
  unitPrice?: number | null;
  optionsUnitTotal?: number | null;
  lineTotal?: number | null;
  isAvailable?: boolean;
}

/** pricing◇ do server tính (FE chỉ hiển thị). */
export interface QrCartPricing {
  subTotal: number | null;
  itemCount?: number | null;
  /** Spec chỉ cố định sub_total; nếu server trả thêm phí/tổng trong pricing◇ thì dùng, không tự tính. */
  deliveryFee?: number | null;
  finalAmount?: number | null;
}

export interface QrCart {
  id: number;
  cartSource: 'Online' | 'QR';
  branchId: number;
  fulfillmentType: string;
  tableSessionId: number | null;
  clientKey: string | null;
  userId?: string | null;
  status: 'Active' | 'Converted' | 'Abandoned';
  items: QrCartItem[];
  pricing: QrCartPricing | null;
}

const num = (v: unknown): number | null => {
  if (v === null || v === undefined || v === '') return null;
  const n = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(n) ? n : null;
};

type Loose = Record<string, unknown>;

/** Mapper: DECIMAL dạng chuỗi → number, thiếu mảng → [], nhận cả `lines` thay cho `items`. */
export function toQrCart(raw: unknown): QrCart {
  const r = (raw ?? {}) as Loose;
  const rawItems = (Array.isArray(r.items) ? r.items : Array.isArray(r.lines) ? r.lines : []) as Loose[];
  const pricing = r.pricing as Loose | null | undefined;
  const pricedItems = (Array.isArray(pricing?.items) ? pricing.items : []) as Loose[];
  return {
    id: Number(r.id),
    cartSource: (r.cartSource as QrCart['cartSource']) ?? 'QR',
    branchId: Number(r.branchId),
    fulfillmentType: String(r.fulfillmentType ?? 'Dine_In'),
    tableSessionId: num(r.tableSessionId),
    clientKey: (r.clientKey as string | null | undefined) ?? null,
    userId: (r.userId as string | null | undefined) ?? null,
    status: (r.status as QrCart['status']) ?? 'Active',
    items: rawItems.map((it) => {
      const priced = pricedItems.find(p => Number(p.cartItemId) === Number(it.id));
      return ({
      id: Number(it.id),
      variantId: Number(it.variantId),
      quantity: Number(it.quantity),
      note: (it.note as string | null | undefined) ?? null,
      options: ((Array.isArray(it.options) ? it.options : []) as Loose[]).map((o) => {
        const pricedOption = ((Array.isArray(priced?.options) ? priced.options : []) as Loose[]).find(p => Number(p.optionId) === Number(o.optionId));
        return ({
        optionId: Number(o.optionId),
        quantity: num(o.quantity) ?? 1,
        optionName: ((o.optionName ?? pricedOption?.optionName) as string | null | undefined) ?? null,
        unitPrice: num(o.unitPrice ?? o.extraPrice ?? pricedOption?.extraPrice),
        ...(o.isAvailable === undefined ? {} : { isAvailable: Boolean(o.isAvailable) }),
      }); }),
      productId: num(it.productId ?? priced?.productId),
      productName: ((it.productName ?? priced?.productName) as string | null | undefined) ?? null,
      productImage: (it.productImage as string | null | undefined) ?? null,
      variantName: ((it.variantName ?? priced?.variantName) as string | null | undefined) ?? null,
      unitPrice: num(it.unitPrice ?? priced?.unitPrice),
      optionsUnitTotal: num(it.optionsUnitTotal ?? priced?.optionsUnitTotal),
      lineTotal: num(it.lineTotal ?? priced?.lineTotal),
      ...(it.isAvailable === undefined ? {} : { isAvailable: Boolean(it.isAvailable) }),
    }); }),
    pricing: pricing
      ? {
          subTotal: num(pricing.subTotal ?? pricing.total),
          itemCount: num(pricing.itemCount),
          deliveryFee: num(pricing.deliveryFee),
          finalAmount: num(pricing.finalAmount),
        }
      : null,
  };
}

export interface QrCartCtx {
  sessionCode: string;
}
/** Giỏ Online: định danh bằng Bearer (user_id lấy từ JWT) + ?source=Online. KHÔNG có header guest. */
export interface OnlineCartCtx {
  source: 'Online';
  fulfillmentType: 'Delivery' | 'Pickup';
}
export type CartCtx = QrCartCtx | OnlineCartCtx;
export const isOnlineCtx = (ctx: CartCtx): ctx is OnlineCartCtx => 'source' in ctx && ctx.source === 'Online';
export interface QrCartItemInput {
  variantId: number;
  quantity: number;
  note?: string | null;
  options?: { optionId: number; quantity?: number }[];
}

const QR_QUERY = { source: 'QR' } as const;
const ONLINE_QUERY = { source: 'Online' } as const;
/**
 * QR: auth:false → guest bị 401/403 không kích hoạt refresh/logout của lát 1; định danh bằng header guest.
 * Online: dùng Bearer mặc định của http.ts (401 → refresh single-flight), TUYỆT ĐỐI không gắn X-Client-Key/X-Table-Session-Code.
 */
const cartOpts = (ctx: CartCtx) =>
  isOnlineCtx(ctx)
    ? { query: ONLINE_QUERY }
    : { auth: false, query: QR_QUERY, headers: guestHeaders(ctx.sessionCode, { clientKey: true }) };

const cleanItem = (input: QrCartItemInput) => ({
  variantId: input.variantId,
  quantity: input.quantity,
  ...(input.note?.trim() ? { note: input.note.trim() } : {}),
  options: (input.options ?? []).map((o) => ({ optionId: o.optionId, quantity: o.quantity ?? 1 })),
});

/** POST /carts — tạo hoặc lấy giỏ Active (200 = đã có, 201 = mới). Idempotent theo (phiên bàn, client key). */
export const ensureCart = async (ctx: CartCtx, branchId: number) =>
  toQrCart(
    await http.post<unknown>(
      '/carts',
      isOnlineCtx(ctx)
        ? { cartSource: 'Online', branchId, fulfillmentType: ctx.fulfillmentType }
        : { cartSource: 'QR', branchId, fulfillmentType: 'Dine_In' },
      // Spec: POST /carts nhận cart_source ở body; query source chỉ dùng cho các call còn lại.
      { ...(isOnlineCtx(ctx) ? {} : cartOpts(ctx)), snake: true },
    ),
  );
/** GET /carts/current — 404 nếu chưa có giỏ Active. */
export const getCurrentCart = async (ctx: CartCtx, signal?: AbortSignal) =>
  toQrCart(await http.get<unknown>('/carts/current', { ...cartOpts(ctx), signal }));
export const addCartItem = async (ctx: CartCtx, input: QrCartItemInput) =>
  toQrCart(await http.post<unknown>('/carts/current/items', cleanItem(input), { ...cartOpts(ctx), snake: true }));
/** PUT thay TOÀN BỘ quantity/note/options của một dòng. */
export const updateCartItem = async (ctx: CartCtx, itemId: number, input: QrCartItemInput) =>
  toQrCart(await http.put<unknown>(`/carts/current/items/${itemId}`, cleanItem(input), { ...cartOpts(ctx), snake: true }));
/** DELETE → 204, không có body: caller tự GET lại giỏ. */
export const removeCartItem = (ctx: CartCtx, itemId: number) => http.delete(`/carts/current/items/${itemId}`, cartOpts(ctx));
/** DELETE /carts/current — chuyển giỏ sang Abandoned. */
export const clearCart = (ctx: CartCtx) => http.delete('/carts/current', cartOpts(ctx));

// Order
/** @deprecated Legacy body `lines`; Online/POS use the dedicated checkout flows. */
export const createOrder = (input: CreateOrderInput) => http.post<OrderDetail>(P, input);

async function listOrderPage(params: ListOrdersParams, signal?: AbortSignal): Promise<Page<OrderDetail>> {
  const page = params.page ?? 1;
  const pageSize = params.pageSize ?? 20;
  const { data, meta } = await http.getWithMeta<OrderDetail[] | Page<OrderDetail>>(P, {
    query: {
      branch_id: params.branchId,
      status: params.status,
      payment_status: params.paymentStatus,
      order_source: params.orderSource,
      fulfillment_type: params.fulfillmentType,
      from: params.from,
      to: params.to,
      page,
      size: pageSize,
      sort: params.cashier === 'feed' ? 'created_at,asc' : 'created_at,desc',
    },
    signal,
  });
  const items = (Array.isArray(data) ? data : data.items ?? []).map(toOrderDetail);
  return {
    items,
    total: Number(meta?.total ?? (Array.isArray(data) ? items.length : data.total)),
    page: meta?.page ?? (Array.isArray(data) ? page : data.page),
    pageSize: meta?.size ?? (Array.isArray(data) ? pageSize : data.pageSize),
  };
}

/** Page<OrderDetail>: Kanban cần items/tableNumber mà không phải gọi N lần. */
export async function listOrders(params: ListOrdersParams = {}, signal?: AbortSignal): Promise<Page<OrderDetail>> {
  const statuses = Array.isArray(params.status) ? [...new Set(params.status)] : [params.status];
  if (statuses.length <= 1) return listOrderPage(params, signal);

  const pages = await Promise.all(statuses.map((status) => listOrderPage({ ...params, status }, signal)));
  const items = [...new Map(pages.flatMap((page) => page.items).map((order) => [order.id, order])).values()];
  const direction = params.cashier === 'feed' ? 1 : -1;
  items.sort((a, b) => direction * (Date.parse(a.createdAt) - Date.parse(b.createdAt)) || a.id - b.id);
  return {
    items,
    total: pages.reduce((total, page) => total + page.total, 0),
    page: params.page ?? 1,
    pageSize: params.pageSize ?? pages[0]?.pageSize ?? 20,
  };
}

/** Dashboard Manager: backend v1 contract, branch scoped. */
export async function listManagerOrders(branchId: number, size = 100, signal?: AbortSignal): Promise<Page<OrderDetail>> {
  const { data, meta } = await http.getWithMeta<OrderDetail[] | { items?: OrderDetail[]; total?: number; page?: number; size?: number; pageSize?: number }>('/orders', {
    query: { branch_id: branchId, page: 1, size, sort: 'created_at,desc' }, signal,
  });
  const wrapped = !Array.isArray(data) ? data : null;
  const items = Array.isArray(data) ? data : wrapped?.items ?? [];
  return { items, total: Number(meta?.total ?? wrapped?.total ?? items.length), page: meta?.page ?? wrapped?.page ?? 1, pageSize: meta?.size ?? wrapped?.size ?? wrapped?.pageSize ?? size };
}
export const getOrder = async (id: number) => toOrderDetail(await http.get<unknown>(`${P}/${id}`));

/** Lệch version → ApiError 409 VERSION_CONFLICT; sai transition → INVALID_TRANSITION. */
export const changeOrderStatus = async (id: number, input: ChangeOrderStatusInput) => {
  const isCancellation = input.to === 'Cancelled' || input.to === 'Rejected';
  return toOrderDetail(await http.patch<unknown>(
    `${P}/${id}/status`,
    {
      status: input.to,
      version: input.version,
      ...(isCancellation ? { cancelReason: input.note } : { note: input.note }),
    },
    { snake: true },
  ));
};

export type VisionCheckMode = 'preview' | 'auto';
export type VisionCheckResult = 'pass' | 'wrong_drink' | 'retake';

export interface VisionCheckResponse {
  result: VisionCheckResult;
  expectedProductId?: number | null;
  predictedLabel?: string | null;
  confidence?: number | null;
  modelVersion?: string | null;
  orderStatus?: OrderStatus | null;
  orderVersion?: number | null;
  reason?: string | null;
}

export interface VisionCheckInput {
  image: Blob;
  version: number;
  mode: VisionCheckMode;
}

export const checkVision = async (orderId: number, input: VisionCheckInput): Promise<VisionCheckResponse> =>
  http.post<VisionCheckResponse>(`${P}/${orderId}/vision-check`, (() => {
    const form = new FormData();
    form.append('image', input.image, 'vision-check.jpg');
    form.append('version', String(input.version));
    form.append('mode', input.mode);
    return form;
  })());

// ── Đặt hàng QR (spec: POST /orders) ──────────────────────────────────
const MONEY_KEYS = new Set([
  'subTotal', 'itemDiscountAmount', 'voucherDiscountAmount', 'deliveryFee', 'vatAmount', 'finalAmount',
  'unitPrice', 'optionsUnitTotal', 'discountAmount', 'lineTotal',
]);

function normalizeMoney(value: unknown, key?: string): unknown {
  if (Array.isArray(value)) return value.map((v) => normalizeMoney(v));
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, normalizeMoney(v, k)]));
  }
  return key && MONEY_KEYS.has(key) ? (num(value) ?? 0) : value;
}

/** Mapper đơn: tiền → number; items/options/statusHistory thiếu → [] (spec gọi lịch sử là `history`). */
export function toOrderDetail(raw: unknown): OrderDetail {
  const o = normalizeMoney(raw) as OrderDetail & { history?: OrderDetail['statusHistory'] };
  const { history, ...rest } = o;
  return {
    ...rest,
    items: (o.items ?? []).map((i) => ({ ...i, options: i.options ?? [] })),
    statusHistory: o.statusHistory ?? history ?? [],
  };
}

export interface CreateQrOrderInput {
  cartId: number;
  branchId: number;
  tableSessionId: number;
  note?: string;
}

/**
 * Body {cart_id, order_source:'QR', fulfillment_type:'Dine_In', branch_id, table_session_id, note?}.
 * Idempotency-Key BẮT BUỘC (caller giữ nguyên key khi retry). KHÔNG gửi giá/tổng tiền: server snapshot + tính.
 * Bearer tuỳ chọn (gắn user để tích điểm); auth:false để 401 không kích hoạt logout.
 */
export const createQrOrder = async (
  input: CreateQrOrderInput,
  ctx: { sessionCode: string; idempotencyKey: string; accessToken?: string | null },
) =>
  toOrderDetail(
    await http.post<unknown>(
      '/orders',
      {
        cartId: input.cartId,
        orderSource: 'QR',
        fulfillmentType: 'Dine_In',
        branchId: input.branchId,
        tableSessionId: input.tableSessionId,
        ...(input.note?.trim() ? { note: input.note.trim() } : {}),
      },
      {
        auth: false,
        snake: true,
        headers: {
          ...guestHeaders(ctx.sessionCode),
          [HEADER_IDEMPOTENCY_KEY]: ctx.idempotencyKey,
          ...(ctx.accessToken ? { Authorization: `Bearer ${ctx.accessToken}` } : {}),
        },
      },
    ),
  );

// ── Đặt hàng Online (spec: POST /orders, Bearer) ──────────────────────
export interface CreateOnlineOrderInput {
  cartId: number;
  fulfillmentType: 'Delivery' | 'Pickup';
  branchId: number;
  /** Delivery: một chuỗi địa chỉ (snapshot) + toạ độ; KHÔNG gửi address_id. */
  deliveryName?: string;
  deliveryPhone?: string;
  deliveryAddress?: string;
  deliveryLatitude?: number;
  deliveryLongitude?: number;
  note?: string;
  /** Chỉ chế độ mock (spec tạo đơn thuộc Engagement ngoài phạm vi). Chế độ thật KHÔNG gửi. */
  voucherCode?: string;
}

/** Header CHỈ gửi khi chạy mock: spec POST /orders không có trường phương thức thanh toán nên mock cần gợi ý để tạo Pending_Payment. */
export const HEADER_MOCK_PAYMENT_METHOD = 'X-Mock-Payment-Method';

/**
 * Body {cart_id, order_source:'Online', fulfillment_type, branch_id, delivery_*, note?}.
 * KHÔNG gửi user_id (server lấy từ JWT), giá/tổng tiền (server snapshot + tính), voucher_code (thật), header guest.
 * Idempotency-Key BẮT BUỘC: caller giữ nguyên key khi retry, sinh key mới cho lần đặt mới.
 * Bearer mặc định của http.ts (auth bật) → 401 được refresh single-flight.
 */
export const createOnlineOrder = async (
  input: CreateOnlineOrderInput,
  ctx: { idempotencyKey: string; mockPaymentMethod?: string },
) =>
  toOrderDetail(
    await http.post<unknown>(
      '/orders',
      { ...input, orderSource: 'Online' },
      {
        snake: true,
        headers: {
          [HEADER_IDEMPOTENCY_KEY]: ctx.idempotencyKey,
          ...(ctx.mockPaymentMethod ? { [HEADER_MOCK_PAYMENT_METHOD]: ctx.mockPaymentMethod } : {}),
        },
      },
    ),
  );

// ── Báo cáo Doanh thu Admin / Chi nhánh ──────────────────────────────
export interface RevenueSummary {
  totalRevenue: number;
  subTotal: number;
  itemDiscountAmount: number;
  voucherDiscountAmount: number;
  deliveryFee: number;
  vatAmount: number;
  totalOrders: number;
  completedOrders: number;
  cancelledOrders: number;
  averageOrderValue: number;
}

export interface BranchRevenueItem {
  branchId: number;
  ordersCount: number;
  subTotal?: number;
  itemDiscountAmount?: number;
  voucherDiscountAmount?: number;
  deliveryFee?: number;
  vatAmount?: number;
  finalAmount?: number;
  revenue?: number;
  averageOrderValue?: number;
  percentage?: number;
  revenuePercentage?: number;
}

export interface RevenueTimelinePoint {
  period: string;
  ordersCount: number;
  revenue: number;
}

export interface RevenueOverviewResponse {
  from: string;
  to: string;
  branchId: number | null;
  summary: RevenueSummary;
  byBranch: BranchRevenueItem[];
  timeline: RevenueTimelinePoint[];
}

export interface RevenueByBranchesResponse {
  from: string;
  to: string;
  branchId: number | null;
  totalOrders: number;
  totalRevenue: number;
  branches: BranchRevenueItem[];
}

export interface RevenueReportParams {
  branchId?: number;
  from?: string; // YYYY-MM-DD
  to?: string;   // YYYY-MM-DD
  groupBy?: 'day' | 'week' | 'month';
  orderSource?: 'Online' | 'QR' | 'POS';
  fulfillmentType?: 'Delivery' | 'Pickup' | 'Dine_In';
}

export interface OrderSummary {
  totalOrders: number;
  completedOrders: number;
  totalRevenue: number;
  byStatus: { status: OrderStatus; count: number }[];
  bySource: { orderSource: OrderSource; count: number }[];
  byFulfillment: { fulfillmentType: FulfillmentType; count: number }[];
}

export const getOrderSummary = (branchId: number, from: string, to: string, signal?: AbortSignal) =>
  http.get<OrderSummary>('/orders/summary', {
    query: { branch_id: branchId, from, to },
    signal,
  });

const revenueQuery = (params?: RevenueReportParams) => ({
  branch_id: params?.branchId,
  from: params?.from,
  to: params?.to,
  group_by: params?.groupBy,
  order_source: params?.orderSource,
  fulfillment_type: params?.fulfillmentType,
});

export const getRevenueOverview = (params?: RevenueReportParams) =>
  http.get<RevenueOverviewResponse>('/orders/reports/revenue', { query: revenueQuery(params) });

export const getRevenueByBranches = (params?: RevenueReportParams) =>
  http.get<RevenueByBranchesResponse>('/orders/reports/revenue/branches', { query: revenueQuery(params) });

