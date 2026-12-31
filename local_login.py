"""Store and manage accounts for the localhost MoodLens installation."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import dataclass
from getpass import getpass
from hashlib import pbkdf2_hmac, sha256
from hmac import compare_digest
import json
from pathlib import Path
from secrets import token_bytes, token_urlsafe
import sqlite3

LEGACY_PATH = Path(__file__).with_name(".moodlens-login.json")
ACCOUNT_PATH = Path(__file__).with_name(".moodlens-accounts.sqlite3")
ITERATIONS = 600_000
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 256
MAX_USERNAME_LENGTH = 100


@dataclass(frozen=True)
class Account:
    username: str
    salt: bytes
    password_digest: bytes
    recovery_digest: bytes | None


def password_hash(password, salt):
    return pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


def validate_username(username):
    username = username.strip()
    if not 1 <= len(username) <= MAX_USERNAME_LENGTH:
        raise ValueError(f"Enter a username of up to {MAX_USERNAME_LENGTH} characters.")
    return username


def validate_new_password(password):
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ValueError(f"Enter a password of {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} characters.")


def read_legacy_account():
    try:
        data = json.loads(LEGACY_PATH.read_text(encoding="utf-8"))
        username = validate_username(data["username"])
        salt = bytes.fromhex(data["salt"])
        digest = bytes.fromhex(data["hash"])
        if len(salt) != 16 or len(digest) != 32:
            raise ValueError("Invalid credentials")
        return Account(username, salt, digest, None)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError("The previous MoodLens account file could not be read.") from exc


@contextmanager
def account_store():
    with closing(sqlite3.connect(ACCOUNT_PATH)) as db, db:
        if db.execute("PRAGMA user_version").fetchone()[0] == 0:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                db.execute("""
                    CREATE TABLE accounts (
                        username TEXT PRIMARY KEY NOT NULL,
                        salt BLOB NOT NULL,
                        password_digest BLOB NOT NULL,
                        recovery_digest BLOB
                    )
                """)
                legacy = read_legacy_account()
                if legacy is not None:
                    db.execute("INSERT INTO accounts VALUES (?, ?, ?, NULL)",
                               (legacy.username, legacy.salt, legacy.password_digest))
                db.execute("PRAGMA user_version = 1")
            db.commit()
        yield db


def read_account(username):
    with account_store() as db:
        row = db.execute(
            "SELECT username, salt, password_digest, recovery_digest FROM accounts WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    return Account(*row) if row else None


def verify_password(account, password):
    if account is None:
        password_hash(password, bytes(16))
        return False
    return compare_digest(password_hash(password, account.salt), account.password_digest)


def recovery_hash(code):
    return sha256(code.strip().encode("utf-8")).digest()


def create_account(username, password):
    username = validate_username(username)
    validate_new_password(password)
    salt = token_bytes(16)
    recovery = token_urlsafe(24)
    try:
        with account_store() as db:
            db.execute(
                "INSERT INTO accounts VALUES (?, ?, ?, ?)",
                (username, salt, password_hash(password, salt), recovery_hash(recovery)),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username is already in use.") from exc
    return recovery


def update_account(account, replacement):
    with account_store() as db:
        result = db.execute("""
            UPDATE accounts SET salt = ?, password_digest = ?, recovery_digest = ?
            WHERE username = ? AND salt = ? AND recovery_digest IS ?
        """, (
            replacement.salt, replacement.password_digest, replacement.recovery_digest,
            account.username, account.salt, account.recovery_digest,
        ))
        if result.rowcount != 1:
            raise ValueError("This account changed in another session. Try again.")


def change_password(account, current_password, new_password):
    if not verify_password(account, current_password):
        raise ValueError("Your current password is incorrect.")
    validate_new_password(new_password)
    salt = token_bytes(16)
    updated = Account(account.username, salt, password_hash(new_password, salt), account.recovery_digest)
    update_account(account, updated)
    return updated


def rotate_recovery_code(account, password):
    if not verify_password(account, password):
        raise ValueError("Your current password is incorrect.")
    code = token_urlsafe(24)
    update_account(account, Account(account.username, account.salt, account.password_digest, recovery_hash(code)))
    return code


def reset_password(username, code, new_password):
    account = read_account(username)
    supplied = recovery_hash(code)
    stored = account.recovery_digest if account else None
    if not compare_digest(supplied, stored or bytes(32)) or stored is None:
        raise ValueError("Check your username and recovery code. Use your latest saved code.")
    return reset_local_account(account, new_password)


def reset_local_account(account, password):
    validate_new_password(password)
    salt = token_bytes(16)
    recovery = token_urlsafe(24)
    update_account(account, Account(account.username, salt, password_hash(password, salt), recovery_hash(recovery)))
    return recovery


def setup():
    parser = argparse.ArgumentParser(description="Manage a MoodLens account from this computer.")
    parser.add_argument("--reset", action="store_true", help="Reset an account you own on this computer.")
    args = parser.parse_args()
    username = input("Username: ").strip()
    try:
        if args.reset:
            account = read_account(username)
            if account is None:
                raise ValueError("That username was not found.")
        password = getpass(f"New password (at least {MIN_PASSWORD_LENGTH} characters): ")
        validate_new_password(password)
        if password != getpass("Confirm your password: "):
            raise ValueError("The passwords did not match.")
        if args.reset:
            recovery = reset_local_account(account, password)
        else:
            recovery = create_account(username, password)
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print("MoodLens account is ready. Save this one-time recovery code somewhere private.")
    print(recovery)


if __name__ == "__main__":
    setup()
