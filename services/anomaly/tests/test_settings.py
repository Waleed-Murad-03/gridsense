from app.core.settings import DEV_JWT_SECRET, Settings


def test_settings_identifies_the_local_development_secret():
    settings = Settings.from_env({"ANOMALY_ENV": "local"})

    assert settings.jwt_secret == DEV_JWT_SECRET
    assert settings.uses_dev_secret


def test_settings_identifies_a_configured_secret_as_non_development():
    settings = Settings.from_env(
        {
            "ANOMALY_ENV": "local",
            "ANOMALY_JWT_SECRET": "configured-test-secret",
        }
    )

    assert not settings.uses_dev_secret


def test_jwt_secret_takes_precedence_over_the_legacy_fallback():
    env = {"ANOMALY_ENV": "production", "JWT_SECRET": "shared-platform-test-key"}
    assert Settings.from_env(env).jwt_secret == env["JWT_SECRET"]
    env["ANOMALY_JWT_SECRET"] = "anomaly-specific-test-key"
    assert Settings.from_env(env).jwt_secret == env["JWT_SECRET"]


def test_reads_shared_database_and_tracking_settings():
    assert Settings.from_env({}).database_url is None
    env = {
        "DATABASE_URL": "postgresql://db:5432/gridsense",
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
    }
    settings = Settings.from_env(env)
    assert settings.database_url == env["DATABASE_URL"]
    assert settings.mlflow_tracking_uri == env["MLFLOW_TRACKING_URI"]
