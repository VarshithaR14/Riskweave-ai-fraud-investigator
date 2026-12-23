
import bcrypt
import streamlit as st


# Role-based permission configuration
ROLE_PERMISSIONS = {
    "admin": {
        "view_dashboard",
        "select_transaction",
        "manage_users",
    },
    "analyst": {
        "view_dashboard",
        "select_transaction",
    },
    "viewer": {
        "view_dashboard",
    },
}


def authenticate(username, password):
    """Verify username and password against secure hashes."""

    users = st.secrets.get("users", {})
    user = users.get(username)

    if not user:
        return False

    password_hash = user.get("password_hash", "")
    role = user.get("role", "")

    if role not in ROLE_PERMISSIONS:
        return False

    try:
        valid = bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except (ValueError, TypeError):
        return False

    if valid:
        st.session_state["authenticated"] = True
        st.session_state["username"] = username
        st.session_state["role"] = role
        return True

    return False


def has_permission(permission):
    """Check whether the logged-in user has a permission."""

    role = st.session_state.get("role")

    return permission in ROLE_PERMISSIONS.get(role, set())


def require_login():
    """Display login form and protect the application."""

    if not st.session_state.get("authenticated", False):

        st.title("🔐 RiskWeave Secure Login")
        st.caption("Identity and Access Management")

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input(
                "Password",
                type="password",
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True,
            )

        if submitted:
            if authenticate(username.strip(), password):
                st.rerun()
            else:
                st.error("Invalid username or password.")

        return False

    # User session information
    username = st.session_state["username"]
    role = st.session_state["role"]

    st.sidebar.success(f"Logged in: {username}")
    st.sidebar.info(f"Role: {role.upper()}")

    if st.sidebar.button("Logout", use_container_width=True):
        for key in (
            "authenticated",
            "username",
            "role",
        ):
            st.session_state.pop(key, None)

        st.rerun()

    return True
