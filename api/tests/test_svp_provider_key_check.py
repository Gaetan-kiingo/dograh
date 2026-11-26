"""P-56 (Swiss Voice Platform, ADR-002; CF-316): with SVP_PROVIDER_KEY_CHECK=off a saved
configuration is checked for its shape only - no provider is called from the event loop."""

from types import SimpleNamespace

import pytest

from api.services.configuration import check_validity
from api.services.configuration.check_validity import UserConfigurationValidator


def _configuration(llm):
    return SimpleNamespace(llm=llm, stt=None, tts=None, embeddings=None, realtime=None, is_realtime=False)


def _openai_llm():
    return SimpleNamespace(provider="openai", api_key="sk-test", model="x", base_url="https://maas.example.com/v1", endpoint=None)


@pytest.mark.asyncio
async def test_cf316_the_switch_off_makes_no_provider_call(monkeypatch):
    monkeypatch.setenv(check_validity.SVP_PROVIDER_KEY_CHECK_ENV, "off")
    calls = []

    def never(*args, **kwargs):
        calls.append(args)
        raise AssertionError("the provider was called")

    validator = UserConfigurationValidator()
    monkeypatch.setattr(validator, "_check_openai_api_key", never)
    validator._validator_map["openai"] = never
    monkeypatch.setattr(check_validity, "validate_user_configured_service_url", lambda url, field_name: None)
    # the stt and tts services missing: the shape check still reports them
    result = validator._validate_service(_configuration(_openai_llm()).llm, "llm")
    assert result == [] and calls == []
    assert validator._validate_service(None, "stt") == [{"model": "stt", "message": "API key is missing"}]


@pytest.mark.asyncio
async def test_cf316_the_address_is_still_judged_with_the_switch_off(monkeypatch):
    monkeypatch.setenv(check_validity.SVP_PROVIDER_KEY_CHECK_ENV, "off")
    validator = UserConfigurationValidator()

    def refuse(url, field_name):
        raise ValueError(f"{field_name} not allowed")

    monkeypatch.setattr(check_validity, "validate_user_configured_service_url", refuse)
    assert validator._validate_service(_openai_llm(), "llm") == [{"model": "llm", "message": "base_url not allowed"}]


def test_cf316_unset_is_stock_the_provider_is_called(monkeypatch):
    monkeypatch.delenv(check_validity.SVP_PROVIDER_KEY_CHECK_ENV, raising=False)
    validator = UserConfigurationValidator()
    called = []
    validator._validator_map["openai"] = lambda provider, api_key, service_config=None: called.append(provider) or True
    monkeypatch.setattr(check_validity, "validate_user_configured_service_url", lambda url, field_name: None)
    monkeypatch.setattr(check_validity, "resolve_value", lambda v: v, raising=False)
    assert validator._validate_service(_openai_llm(), "llm") == []
    assert called == ["openai"]
