#!/usr/bin/env python3
"""
setup_and_run.py
================
One-shot setup: installs requirements, applies migrations,
creates a demo superuser, and launches the dev server.

Usage:
    python setup_and_run.py
"""
import os
import sys
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANAGE   = os.path.join(BASE_DIR, "manage.py")


def run(cmd, **kwargs):
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        print(f"[ERROR] Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)


def main():
    os.chdir(BASE_DIR)

    # 1. Install dependencies
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt",
         "--break-system-packages", "-q"])

    # 2. Apply migrations
    run([sys.executable, MANAGE, "migrate"])

    # 3. Create superuser (non-interactive)
    env = os.environ.copy()
    env["DJANGO_SUPERUSER_PASSWORD"] = "admin123"
    subprocess.run(
        [sys.executable, MANAGE, "createsuperuser",
         "--noinput", "--username", "admin", "--email", "admin@example.com"],
        env=env
    )  # ignore errors (user may already exist)

    # 4. Collect static files
    run([sys.executable, MANAGE, "collectstatic", "--noinput"])

    # 5. Start dev server
    print("\n" + "="*60)
    print("✅  Setup complete!")
    print("   URL:      http://127.0.0.1:8000/")
    print("   Admin:    http://127.0.0.1:8000/admin/")
    print("   Username: admin")
    print("   Password: admin123")
    print("="*60 + "\n")
    run([sys.executable, MANAGE, "runserver"])


if __name__ == "__main__":
    main()
