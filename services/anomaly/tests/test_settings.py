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


def test_shared_platform_secret_and_anomaly_override():
    env = {"ANOMALY_ENV": "production", "JWT_SECRET": "shared-platform-test-key"}
    assert Settings.from_env(env).jwt_secret == env["JWT_SECRET"]
    env["ANOMALY_JWT_SECRET"] = "anomaly-specific-test-key"
    assert Settings.from_env(env).jwt_secret == env["ANOMALY_JWT_SECRET"]
