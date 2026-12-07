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

## Required feedback fields

`FeedbackIn` requires `outcome`, `inspector`, and `inspected_on` in the API
and OpenAPI schema. `inspected_on` is the calendar date in Asia/Kolkata.
An omitted required field returns 422.

## Additional response statuses

- `GET /api/v1/anomalies/{meter_id}` adds 404 for an unknown meter, using the
  shared error envelope.
- `POST /api/v1/anomalies/{meter_id}/feedback` returns 201 for the first write.
  The key is `(meter_id, inspected_on, inspector)`. Retrying it with the same
  outcome and notes returns 200 with the original ID and `created: false`.
  Changing the outcome or notes for that key returns 409 with the shared error
  envelope and code `feedback_conflict`. The shared OpenAPI documents both
  responses.

`access_denied` is already listed in the contract's allowed outcome enum. Its
feedback response sets `used_for_training` to false.
