class MeterNotFoundError(LookupError):
    pass


class ScoreTimestampUnavailableError(ValueError):
    pass


class FeedbackConflictError(ValueError):
    pass
