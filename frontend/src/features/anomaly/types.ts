export type {
  AnomalyDetail,
  AnomalyItem,
  AnomalyList,
  DailyHistoryPoint,
  FeedbackRequest,
  FeedbackResponse,
  FeedbackStatus,
  FeedbackStatusList,
  MeterHistory,
  MeterHistoryDay,
} from "./api/contract.generated";

import type { FeedbackRequest } from "./api/contract.generated";

export type InspectionOutcome = FeedbackRequest["outcome"];

export interface ModelInfo {
  service: string;
  version: string;
  model_version: string;
  stub: boolean;
}
