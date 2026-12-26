import logging

from core.logging_config import SensitiveDataRedactionFilter, _redact_text, safe_provider_error, safe_provider_url


def test_central_log_redaction_removes_provider_query_and_traveler_text():
    traveler_text = "traveler-" + ("x" * 24)
    provider_url = "https://provider.invalid/search?q=" + traveler_text + "&opaque=" + ("y" * 18)

    record = logging.LogRecord(
        name="provider-test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="provider request failed: %s",
        args=(provider_url,),
        exc_info=None,
    )
    SensitiveDataRedactionFilter().filter(record)

    rendered = record.getMessage()
    assert rendered == "provider request failed: https://provider.invalid/search"
    assert traveler_text not in rendered
    assert "?" not in rendered


def test_safe_provider_helpers_keep_diagnostic_endpoint_without_query():
    traveler_text = "route-" + ("z" * 20)
    url = "https://provider.invalid/data?query=" + traveler_text + "#fragment"

    assert safe_provider_url(url) == "https://provider.invalid/data"
    assert "query=" not in safe_provider_error(RuntimeError(url))
    assert traveler_text not in safe_provider_error(RuntimeError(url))


def test_redact_text_strips_query_from_httpx_style_failure():
    traveler_text = "destination-" + ("m" * 19)
    failure = "GET https://provider.invalid/search?destination=" + traveler_text + "&attempt=1 returned 503"

    redacted = _redact_text(failure)
    assert redacted == "GET https://provider.invalid/search returned 503"
