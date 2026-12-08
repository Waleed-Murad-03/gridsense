import { expectTypeOf, it } from "vitest";

import type { AnomalyItem, AnomalyList, FeedbackRequest, FeedbackResponse, FeedbackStatus, FeedbackStatusList, MeterHistoryDay } from "../types";

it("types the fields used by the Inbox and preserves null daily readings", () => {
  expectTypeOf<AnomalyItem["rank"]>().toEqualTypeOf<number | undefined>();
  expectTypeOf<AnomalyList["items"]>().toEqualTypeOf<AnomalyItem[]>();
  expectTypeOf<FeedbackRequest["inspected_on"]>().toEqualTypeOf<string>();
  expectTypeOf<FeedbackResponse["created"]>().toEqualTypeOf<boolean | undefined>();
  expectTypeOf<FeedbackStatusList["items"]>().toEqualTypeOf<FeedbackStatus[]>();
  expectTypeOf<FeedbackStatus["inspected_on"]>().toEqualTypeOf<string | null>();
  expectTypeOf<MeterHistoryDay["consumption_kwh"]>().toEqualTypeOf<number | null>();
});
