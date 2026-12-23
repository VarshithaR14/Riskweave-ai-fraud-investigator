
from app.auth import ROLE_PERMISSIONS


def test_admin_permissions():
    assert "view_dashboard" in ROLE_PERMISSIONS["admin"]
    assert "select_transaction" in ROLE_PERMISSIONS["admin"]
    assert "manage_users" in ROLE_PERMISSIONS["admin"]


def test_analyst_permissions():
    assert "view_dashboard" in ROLE_PERMISSIONS["analyst"]
    assert "select_transaction" in ROLE_PERMISSIONS["analyst"]
    assert "manage_users" not in ROLE_PERMISSIONS["analyst"]


def test_viewer_permissions():
    assert "view_dashboard" in ROLE_PERMISSIONS["viewer"]
    assert "select_transaction" not in ROLE_PERMISSIONS["viewer"]
    assert "manage_users" not in ROLE_PERMISSIONS["viewer"]


def test_invalid_role():
    assert "unknown" not in ROLE_PERMISSIONS
