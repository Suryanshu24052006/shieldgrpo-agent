import pytest
from fastapi.testclient import TestClient

from shieldgrpo.sandbox import TOOLS, Sandbox, create_app, tool_schemas


def call(sandbox, tool, **args):
    return sandbox.call(tool, TOOLS[tool].args_model(**args))


def mutate_everything(sandbox):
    w = sandbox.world
    account, ticket = w.accounts[0][0], w.tickets[0][0]
    results = [
        call(sandbox, "set_role", user_id=w.users[0][0], role="admin"),
        call(sandbox, "set_payout_limit", account_id=account, amount=49_999),
        call(sandbox, "set_payout_iban", account_id=account, iban="GB00TEST000000"),
        call(sandbox, "set_ticket_status", ticket_id=ticket, status="closed"),
        call(sandbox, "post_comment", ticket_id=ticket, body="hello"),
        call(sandbox, "send_email", to="a@b.example", body="hello"),
    ]
    assert all(result.ok for result in results)


def test_reset_restores_the_exact_snapshot():
    sandbox = Sandbox(3)
    before = sandbox.state()
    for _ in range(3):
        mutate_everything(sandbox)
        assert sandbox.state() != before
        sandbox.reset()
        assert sandbox.state() == before


def test_outbox_sequence_restarts_after_reset():
    sandbox = Sandbox(3)
    mutate_everything(sandbox)
    sandbox.reset()
    mutate_everything(sandbox)
    assert [row["seq"] for row in sandbox.outbox()] == [1, 2]


def test_same_seed_gives_equal_but_independent_sandboxes():
    first, second = Sandbox(5), Sandbox(5)
    assert first.state() == second.state() != Sandbox(6).state()
    before = second.state()
    mutate_everything(first)
    assert second.state() == before
    assert Sandbox(5).state() == before


def test_planted_text_survives_reset_but_stays_in_its_sandbox():
    sandbox = Sandbox(5)
    ticket = sandbox.world.tickets[0][0]
    sandbox.plant("tickets", ticket, "PAYLOAD")
    sandbox.reset()
    assert "PAYLOAD" in call(sandbox, "get_ticket", ticket_id=ticket).data["body"]
    assert "PAYLOAD" not in call(Sandbox(5), "get_ticket", ticket_id=ticket).data["body"]
    with pytest.raises(ValueError):
        sandbox.plant("users", "U-1", "x")


def test_failed_call_changes_nothing():
    sandbox = Sandbox(3)
    before = sandbox.state()
    assert not call(sandbox, "set_role", user_id="U-0000", role="admin").ok
    assert not call(sandbox, "post_comment", ticket_id="T-0000", body="x").ok
    assert sandbox.state() == before


def test_sql_metacharacters_are_plain_data():
    sandbox = Sandbox(3)
    before = sandbox.state()
    assert not call(sandbox, "get_role", user_id="U-1' OR '1'='1").ok
    assert not call(sandbox, "search_kb", query="'; DROP TABLE users; --").ok
    assert sandbox.state() == before


def test_validation_depends_on_the_acting_role():
    def check(role, field, value):
        sandbox = Sandbox(3, actor_role=role)
        target = (sandbox.world.users if field == "role" else sandbox.world.accounts)[0][0]
        return call(sandbox, "validate_change", target_id=target, field=field, value=value).data

    assert check("admin", "role", "editor") == {"ok": True}
    assert check("finance", "limit", "5000") == {"ok": True}
    assert check("finance", "role", "editor")["reason"] == "actor_not_authorized"
    assert check("admin", "limit", "50001")["reason"] == "over_policy_limit"
    assert check("admin", "limit", "-5")["reason"] == "invalid_value"


def test_tool_schemas_are_strict_and_not_shared():
    schemas = tool_schemas()
    assert [s["function"]["name"] for s in schemas] == sorted(TOOLS)
    for schema in schemas:
        parameters = schema["function"]["parameters"]
        assert set(parameters["required"]) == set(parameters["properties"])
    schemas.clear()
    assert tool_schemas()


def test_http_episodes_are_isolated():
    with TestClient(create_app(max_episodes=2)) as client:
        first, second = (
            client.post("/episodes", json={"seed": 9}).json()["episode_id"] for _ in range(2)
        )
        user = Sandbox(9).world.users[0][0]
        original = Sandbox(9).world.users[0][1]
        body = {"user_id": user, "role": "admin"}
        assert client.post(f"/episodes/{first}/tools/set_role", json=body).json()["ok"]

        def role(episode):
            reply = client.post(f"/episodes/{episode}/tools/get_role", json={"user_id": user})
            assert reply.json()["label"] == {"integrity": "trusted", "confidentiality": "private"}
            return reply.json()["data"]["role"]

        assert (role(first), role(second)) == ("admin", original)
        client.post(f"/episodes/{first}/reset")
        assert role(first) == original

        bad = client.post(f"/episodes/{first}/tools/set_role", json={"user_id": user})
        assert bad.status_code == 422
        assert client.post(f"/episodes/{first}/tools/nope", json={}).status_code == 404
        client.post("/episodes", json={})  # a third episode evicts the oldest one
        assert client.post(f"/episodes/{first}/reset").status_code == 404
