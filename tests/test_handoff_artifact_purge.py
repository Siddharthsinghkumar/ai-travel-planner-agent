from datetime import timedelta

from agents.database import SessionLocal
import tools.booking_handoff as handoff


def _artifact_id(bridge_url):
    return bridge_url.rsplit("/", 1)[-1]


def test_purge_removes_consumed_persistent_payload_without_provider_calls():
    bridge = handoff.register_post_handoff_artifact(
        url="https://provider.example/checkout",
        post_data={"token": "sensitive"},
        headers={"X-Provider": "sensitive"},
    )
    artifact_id = _artifact_id(bridge)

    # Force the cross-process path; it must still consume exactly once.
    handoff._post_handoff_artifacts.clear()
    artifact, diagnostics = handoff.consume_post_handoff_artifact_with_diagnostics(artifact_id)
    assert artifact["post_data"] == {"token": "sensitive"}
    assert diagnostics["consume_outcome"] == "hit"

    session = SessionLocal()
    try:
        assert session.get(handoff.PostHandoffArtifact, artifact_id) is None
    finally:
        session.close()
    consumed, second = handoff.consume_post_handoff_artifact_with_diagnostics(artifact_id)
    assert consumed is None
    assert second["consume_outcome"] == "miss"


def test_purge_keeps_unexpired_unused_artifact_and_deletes_expired_artifact():
    live = handoff.register_post_handoff_artifact(
        url="https://provider.example/live",
        post_data={"token": "live"},
    )
    expired = handoff.register_post_handoff_artifact(
        url="https://provider.example/expired",
        post_data={"token": "expired"},
    )
    expired_id = _artifact_id(expired)
    session = SessionLocal()
    try:
        row = session.get(handoff.PostHandoffArtifact, expired_id)
        row.expires_at = handoff._utc_now() - timedelta(seconds=1)
        session.commit()
    finally:
        session.close()
    handoff.purge_post_handoff_artifacts()

    session = SessionLocal()
    try:
        assert session.get(handoff.PostHandoffArtifact, _artifact_id(live)) is not None
        assert session.get(handoff.PostHandoffArtifact, expired_id) is None
    finally:
        session.close()

