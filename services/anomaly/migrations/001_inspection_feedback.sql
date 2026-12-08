-- Apply through Platform after review, including on databases already initialized.
-- Old rows keep unknown metadata. Anomaly supplies these fields on new writes.
BEGIN;

ALTER TABLE inspection_labels
    ADD COLUMN IF NOT EXISTS notes TEXT,
    ADD COLUMN IF NOT EXISTS submitted_by TEXT,
    ADD COLUMN IF NOT EXISTS model_version TEXT,
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ;

-- Existing duplicates must be reviewed explicitly. Building this index aborts
-- the migration if duplicate non-null keys exist.
CREATE UNIQUE INDEX IF NOT EXISTS inspection_labels_retry_key
    ON inspection_labels (meter_id, inspected_on, inspector);

COMMIT;
