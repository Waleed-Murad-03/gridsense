// Checks the hand-written types in types.ts against contracts/api/forecast.yaml.
// Compile time: every field listed below must be a REQUIRED field of the type.
// Run time: the lists must equal the contract's fields exactly (so a contract change fails here).
import { describe, expect, it } from "vitest";

import contractYaml from "../../../../../contracts/api/forecast.yaml?raw";
import type { Accuracy, ActualPoint, Actuals, ApiErrorBody, Forecast, ForecastSummary, Point, SummaryItem } from "./types";

type RequiredKeys<T> = { [K in keyof T]-?: object extends Pick<T, K> ? never : K }[keyof T];

const FIELDS = {
  Point: ["target_ts", "predicted_kw"] satisfies RequiredKeys<Point>[],
  Forecast: ["feeder_id", "model_version", "points"] satisfies RequiredKeys<Forecast>[],
  ForecastSummary: ["items", "model_version"] satisfies RequiredKeys<ForecastSummary>[],
  SummaryItem: ["feeder_id", "peak_kw", "peak_ts", "energy_kwh"] satisfies RequiredKeys<SummaryItem>[],
  Accuracy: ["feeder_id", "window", "wape", "rmse", "baselines", "model_version"] satisfies RequiredKeys<Accuracy>[],
  ActualPoint: ["target_ts", "actual_kw", "is_outage", "is_estimated"] satisfies RequiredKeys<ActualPoint>[],
  Actuals: ["feeder_id", "as_of", "points", "note"] satisfies RequiredKeys<Actuals>[],
  Error: ["code", "message", "request_id"] satisfies RequiredKeys<ApiErrorBody>[],
};

interface Node {
  [key: string]: Node;
}

/** Keys of the YAML file as a tree (values are ignored): enough to read schema field names. */
function yamlKeyTree(text: string): Node {
  const root: Node = {};
  const stack: { indent: number; node: Node }[] = [{ indent: -1, node: root }];
  for (const line of text.split(/\r?\n/)) {
    const m = /^( *)(?:- )?([^\s#-][^:]*):(?:\s|$)/.exec(line);
    if (!m) continue;
    const indent = m[1].length;
    while (stack.length > 1 && stack[stack.length - 1].indent >= indent) stack.pop();
    const parent = stack[stack.length - 1].node;
    parent[m[2]] = parent[m[2]] ?? {};
    stack.push({ indent, node: parent[m[2]] });
  }
  return root;
}

const schemas = yamlKeyTree(contractYaml).components.schemas;
const fieldsOf = (node: Node) => Object.keys(node.properties).sort();

describe("forecast types match contracts/api/forecast.yaml", () => {
  it.each(["Point", "Forecast", "ForecastSummary", "Accuracy", "ActualPoint", "Actuals", "Error"] as const)("%s", (name) => {
    expect(fieldsOf(schemas[name])).toEqual([...FIELDS[name]].sort());
  });

  it("ForecastSummary.items", () => {
    expect(fieldsOf(schemas.ForecastSummary.properties.items.items)).toEqual([...FIELDS.SummaryItem].sort());
  });

  it("the forecast routes exist", () => {
    const paths = Object.keys(yamlKeyTree(contractYaml).paths);
    expect(paths).toEqual(expect.arrayContaining([
      "/api/v1/forecast/{feeder_id}", "/api/v1/forecast/summary", "/api/v1/forecast/{feeder_id}/accuracy",
      "/api/v1/forecast/{feeder_id}/actuals",
    ]));
  });
});
