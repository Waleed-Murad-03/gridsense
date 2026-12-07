# Anomaly API contract deviations

The baseline is `contracts/api/anomaly.yaml`. The additive
`GET /api/v1/anomalies/{meter_id}/history` endpoint is now defined there. It
serves measured daily totals and peer quartiles for the inspection chart.
Optional additions to earlier endpoints are marked as extensions in their
generated OpenAPI descriptions.

## Optional response extensions

- `Anomaly` list items add `feeder_id` and `category`, so clients can filter and
  label rows without an extra detail request.
- `AnomalyDetail` adds `sanctioned_kw` and `history_daily`. The latter contains
  up to 90 daily points with `day`, `kwh_mean`, `peer_p10`, `peer_median`, and
  `peer_p90` in the legacy stub response.
- `AnomalyDetail` also adds `score`, `rank`, and `reasons` to expose the
  current list score and its feature-name explanations in the detail view.
- The existing numeric `history_kwh` and `peer_band_kwh` arrays are retained
  unchanged. `history_kwh` represents missing daily readings as `0.0` only to
  preserve the contract's numeric-array type; `history_daily.kwh_mean` is
  `null` for a meter that stopped reporting in the stub.
- `Feedback` adds `label_id`, `created`, and `used_for_training`; the existing
  `inspection_id` and `status` fields remain present.
- `FeedbackIn` adds optional `inspected_on` to form the retry key. The OpenAPI
  property remains optional to avoid making an existing contract field
  required; the stub returns 422 unless `outcome`, `inspector`, and
  `inspected_on` are all supplied.

## Additional response statuses

- `GET /api/v1/anomalies/{meter_id}` adds 404 for an unknown meter, using the
  shared error envelope.
- `POST /api/v1/anomalies/{meter_id}/feedback` adds 200 for a retry with the
  same `(meter_id, inspected_on, inspector, outcome)` and 409 when that key is
  retried with a different outcome. The contract's original 201 first-write
  response remains unchanged.

`access_denied` is already listed in the contract's allowed outcome enum. Its
feedback response sets `used_for_training` to false.
