"""Accounts: real sign-out, password change, team management, forced password change."""

import jwt
import pytest

from app.core.config import get_settings
from app.core.security import create_access_token, hash_password
from app.db.models import RevokedToken, User

PW = "correct-horse-battery"


def login(client, email, password=PW):
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    return r


def bearer(r):
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def admin(db):
    u = User(email="boss@test.local", password_hash=hash_password(PW), role="admin")
    db.add(u)
    db.commit()
    return u


# ----------------------------------------------------------------------------- sign out
def test_sign_out_revokes_that_session_only(client, admin, db):
    first, second = bearer(login(client, admin.email)), bearer(login(client, admin.email))
    assert client.get("/api/auth/me", headers=first).status_code == 200
    assert client.post("/api/auth/logout", headers=first).status_code == 204
    assert client.get("/api/auth/me", headers=first).status_code == 401  # the signed-out token is dead
    assert client.get("/api/overview", headers=first).status_code == 401
    assert client.get("/api/auth/me", headers=second).status_code == 200  # the other browser is untouched
    assert db.query(RevokedToken).count() == 1


def test_a_token_from_before_this_feature_still_works_and_logout_ends_all_sessions(client, admin, db):
    """Old tokens carry no jti/tv. They keep working, and signing out one ends every session (it cannot be targeted)."""
    s = get_settings()
    legacy = jwt.encode({"sub": str(admin.id), "role": "admin", "exp": 4102444800}, s.app_secret, algorithm="HS256")
    h = {"Authorization": f"Bearer {legacy}"}
    assert client.get("/api/auth/me", headers=h).status_code == 200
    assert client.post("/api/auth/logout", headers=h).status_code == 204
    assert client.get("/api/auth/me", headers=h).status_code == 401


def test_expired_revocations_are_tidied_up(client, admin, db):
    from datetime import datetime, timedelta, timezone

    db.add(RevokedToken(jti="old", expires_at=datetime.now(timezone.utc) - timedelta(hours=1)))
    db.commit()
    client.post("/api/auth/logout", headers=bearer(login(client, admin.email)))
    assert {r.jti for r in db.query(RevokedToken)} != {"old"} and db.get(RevokedToken, "old") is None


# ----------------------------------------------------------------------------- change password
def test_wrong_current_password_is_a_422_not_a_401(client, admin):
    h = bearer(login(client, admin.email))
    r = client.post("/api/auth/change-password", headers=h, json={"current_password": "nope-nope-nope", "new_password": "a-brand-new-pass-1"})
    assert r.status_code == 422  # a 401 would make the dashboard sign the person out for a typo
    assert client.get("/api/auth/me", headers=h).status_code == 200


def test_changing_the_password_signs_out_other_sessions_but_not_this_one(client, admin):
    this_one, elsewhere = bearer(login(client, admin.email)), bearer(login(client, admin.email))
    r = client.post("/api/auth/change-password", headers=this_one, json={"current_password": PW, "new_password": "a-brand-new-pass-1"})
    assert r.status_code == 200
    fresh = bearer(r)
    assert client.get("/api/auth/me", headers=fresh).status_code == 200
    assert client.get("/api/auth/me", headers=this_one).status_code == 401
    assert client.get("/api/auth/me", headers=elsewhere).status_code == 401
    assert login(client, admin.email).status_code == 401  # the old password no longer works
    assert login(client, admin.email, "a-brand-new-pass-1").status_code == 200


@pytest.mark.parametrize("bad", ["short", "aaaaaaaaaaaa", "boss@test.local", "x" * 73, PW])
def test_password_rules(client, admin, bad):
    h = bearer(login(client, admin.email))
    r = client.post("/api/auth/change-password", headers=h, json={"current_password": PW, "new_password": bad})
    assert r.status_code == 422


# ----------------------------------------------------------------------------- team
def test_team_list_marks_you(client, admin):
    r = client.get("/api/users", headers=bearer(login(client, admin.email)))
    assert [(u["email"], u["is_you"], u["is_active"]) for u in r.json()] == [("boss@test.local", True, True)]


def test_new_member_must_choose_their_own_password_before_anything_else(client, admin):
    h = bearer(login(client, admin.email))
    r = client.post("/api/users", headers=h, json={"email": "New.Person@Test.local", "password": "temporary-pass-9"})
    assert r.status_code == 201 and r.json()["email"] == "new.person@test.local" and r.json()["must_change_password"] is True

    login_r = login(client, "new.person@test.local", "temporary-pass-9")
    assert login_r.status_code == 200 and login_r.json()["must_change_password"] is True
    mine = bearer(login_r)
    blocked = client.get("/api/overview", headers=mine)
    assert blocked.status_code == 403 and blocked.json()["error"]["code"] == "password_change_required"
    assert client.get("/api/auth/me", headers=mine).json()["must_change_password"] is True  # the page can still ask who they are

    done = client.post("/api/auth/change-password", headers=mine, json={"current_password": "temporary-pass-9", "new_password": "my-own-secret-77"})
    assert done.status_code == 200 and done.json()["must_change_password"] is False
    assert client.get("/api/overview", headers=bearer(done)).status_code == 200


def test_cannot_add_a_duplicate_or_invalid_member(client, admin):
    h = bearer(login(client, admin.email))
    assert client.post("/api/users", headers=h, json={"email": "boss@test.local", "password": "temporary-pass-9"}).status_code == 409
    assert client.post("/api/users", headers=h, json={"email": "not-an-email", "password": "temporary-pass-9"}).status_code == 422
    assert client.post("/api/users", headers=h, json={"email": "ok@test.local", "password": "short"}).status_code == 422


def test_deactivating_a_member_ends_their_session_and_blocks_sign_in(client, admin, db):
    h = bearer(login(client, admin.email))
    other = client.post("/api/users", headers=h, json={"email": "other@test.local", "password": "temporary-pass-9"}).json()
    done = client.post("/api/auth/change-password", headers=bearer(login(client, "other@test.local", "temporary-pass-9")),
                       json={"current_password": "temporary-pass-9", "new_password": "other-own-secret-1"})
    other_session = bearer(done)
    assert client.get("/api/overview", headers=other_session).status_code == 200

    assert client.post(f"/api/users/{other['id']}/deactivate", headers=h).json()["is_active"] is False
    assert client.get("/api/overview", headers=other_session).status_code == 401  # open session stopped at once
    r = login(client, "other@test.local", "other-own-secret-1")
    assert r.status_code == 401 and r.json()["error"]["message"] == "Incorrect email or password."  # same message as a wrong password

    assert client.post(f"/api/users/{other['id']}/reactivate", headers=h).json()["is_active"] is True
    assert login(client, "other@test.local", "other-own-secret-1").status_code == 200


def test_you_cannot_deactivate_yourself_or_reset_your_own_password_here(client, admin):
    h = bearer(login(client, admin.email))
    assert client.post(f"/api/users/{admin.id}/deactivate", headers=h).status_code == 422
    assert client.post(f"/api/users/{admin.id}/reset-password", headers=h, json={"password": "temporary-pass-9"}).status_code == 422


def test_reset_password_forces_a_change_and_ends_their_sessions(client, admin):
    h = bearer(login(client, admin.email))
    other = client.post("/api/users", headers=h, json={"email": "other@test.local", "password": "temporary-pass-9"}).json()
    r = client.post(f"/api/users/{other['id']}/reset-password", headers=h, json={"password": "another-temp-pass-3"})
    assert r.status_code == 200 and r.json()["must_change_password"] is True
    assert login(client, "other@test.local", "temporary-pass-9").status_code == 401
    assert login(client, "other@test.local", "another-temp-pass-3").json()["must_change_password"] is True


def test_team_endpoints_require_a_signed_in_admin(client, admin):
    assert client.get("/api/users").status_code == 401
    assert client.post("/api/users", json={"email": "a@b.co", "password": "temporary-pass-9"}).status_code == 401
    forged = create_access_token(admin.id, "admin", token_version=99)  # a version the user never had
    assert client.get("/api/users", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
