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
