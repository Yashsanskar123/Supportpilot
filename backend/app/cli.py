"""Admin utilities:  python -m app.cli create-admin --email you@example.com"""

from __future__ import annotations

import argparse
import getpass
import sys

from sqlalchemy import select

from app.core.security import hash_password
from app.db.database import get_sessionmaker
from app.db.models import User


def create_admin(email: str, password: str) -> int:
    if len(password) < 10 or len(password.encode()) > 72:
        print("Password must be 10-72 bytes long.", file=sys.stderr)
        return 1
    with get_sessionmaker()() as db:
        user = db.scalar(select(User).where(User.email == email.lower()))
        if user:
            user.password_hash = hash_password(password)
            user.token_version = (user.token_version or 0) + 1  # sign out any open sessions
            user.must_change_password = False
            user.is_active = True  # the way back in if every admin was deactivated
            print(f"Updated password for {email}")
        else:
            db.add(User(email=email.lower(), password_hash=hash_password(password), role="admin"))
            print(f"Created admin {email}")
        db.commit()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("create-admin")
    p.add_argument("--email", required=True)
    p.add_argument("--password", help="omit to be prompted")
    args = ap.parse_args()
    if args.cmd == "create-admin":
        return create_admin(args.email, args.password or getpass.getpass("Password: "))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
