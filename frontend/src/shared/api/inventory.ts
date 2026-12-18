import type {
  AdjustInventoryInput,
  Ingredient,
  InventoryItemView,
  InventoryLog,
  ListInventoryLogsParams,
  ListInventoryParams,
  Page,
  PurchaseOrder,
  PurchaseOrderDetail,
  PurchaseOrderStatus,
  Supplier,
} from '@/shared/types';
import { http } from './http';

const P = '/inventory';

export interface ListIngredientsParams {
  q?: string;
  isActive?: boolean;
  page?: number;
  size?: number;
}

export interface IngredientInput {
  name: string;
  unit: string;
  averageCost?: number;
  isActive?: boolean;
}

export interface IngredientPage {
  items: Ingredient[];
  meta: {
    page: number;
    size: number;
    totalElements: number;
    totalPages: number;
  };
}

export const listIngredients = () => http.get<Ingredient[]>(`${P}/ingredients`);

export const listIngredientsPaged = async (
  params: ListIngredientsParams = {},
  signal?: AbortSignal,
): Promise<IngredientPage> => {
  const page = params.page ? Math.max(0, params.page - 1) : 0;
  const size = params.size ?? 10;
  const { data, meta } = await http.getWithMeta<Ingredient[]>(`${P}/ingredients`, {
    query: {
      q: params.q?.trim() || undefined,
      is_active: params.isActive,
      page,
      size,
    },
    signal,
  });
  const items = Array.isArray(data) ? data : [];
  const totalElements = Number(meta?.totalElements ?? meta?.total ?? items.length);
  const totalPages = Number(meta?.totalPages ?? Math.max(1, Math.ceil(totalElements / size)));
  const currentPage = Number(meta?.page != null ? meta.page + 1 : (params.page ?? 1));
  return {
    items,
    meta: {
      page: currentPage,
      size,
      totalElements,
      totalPages,
    },
  };
};

export const createIngredient = (input: IngredientInput) =>
  http.post<Ingredient>(`${P}/ingredients`, input);

export const updateIngredient = (id: number, input: IngredientInput) =>
  http.put<Ingredient>(`${P}/ingredients/${id}`, input);

export const updateIngredientStatus = (id: number, isActive: boolean) =>
  http.patch<Ingredient>(`${P}/ingredients/${id}/active`, { is_active: isActive });

export const deleteIngredient = (id: number) =>
  http.delete(`${P}/ingredients/${id}`);
export const listSuppliers = () => http.get<Supplier[]>(`${P}/suppliers`);

export const listInventory = (params: ListInventoryParams) => http.get<InventoryItemView[]>(`${P}/stock`, { query: params });
export const listInventoryLogs = (params: ListInventoryLogsParams) =>
  http.get<Page<InventoryLog>>(`${P}/logs`, { query: params });
/** Waste / Adjustment / Stocktake – bắt buộc `reason`. */
export const adjustInventory = (input: AdjustInventoryInput) => http.post<InventoryLog>(`${P}/adjustments`, input);

export const listPurchaseOrders = (branchId: number, status?: PurchaseOrderStatus) =>
  http.get<PurchaseOrder[]>(`${P}/purchase-orders`, { query: { branchId, status } });
export const getPurchaseOrder = (id: number) => http.get<PurchaseOrderDetail>(`${P}/purchase-orders/${id}`);

export interface RecipeItem {
  id?: number;
  recipeId?: number;
  ingredientId: number;
  ingredientName?: string;
  unit?: string;
  quantityRequired: number;
  averageCost?: number;
  lineCost?: number;
}

interface RecipeResponse {
  variantId: number;
  items: RecipeItem[];
  costPrice?: number;
}

interface RecipeSummaryResponse {
  variantId: number;
  ingredientCount: number;
  costPrice?: number;
}

interface RecipeRequest {
  items: { ingredientId: number; quantityRequired: number }[];
}

export const getRecipeByVariant = (variantId: number, branchId?: number) =>
  http.get<RecipeResponse>(`${P}/recipes/variants/${variantId}`, {
    query: branchId ? { branch_id: branchId } : undefined,
  });

export const setRecipeForVariant = (variantId: number, input: RecipeRequest) =>
  http.put<RecipeResponse>(`${P}/recipes/variants/${variantId}`, input);

export const listRecipeSummaries = (params?: { branchId?: number; variantId?: number; page?: number; size?: number }) =>
  http.get<RecipeSummaryResponse[]>(`${P}/recipes`, {
    query: {
      branch_id: params?.branchId,
      variant_id: params?.variantId,
      page: params?.page ?? 0,
      size: params?.size ?? 100,
    },
  });
