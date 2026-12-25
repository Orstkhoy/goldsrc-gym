"""
Rank 7: What the panel needs to be used from a phone: the address in the home network, and a secret key.
"""

from __future__ import annotations

import ipaddress
import pathlib
import secrets
import socket


def is_home_address(host: str) -> bool:
    """Whether `host` is one address inside a private network, and not all addresses or one on the internet."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.version == 4 and address.is_private and not (address.is_unspecified or address.is_link_local)


def home_address() -> str | None:
    """This computer's address in the network that leads to the internet. Sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # a documentation address. Connecting UDP only picks the network
            host = str(s.getsockname()[0])
        except OSError:
            return None
    return host if is_home_address(host) and not host.startswith("127.") else None


def default_key_path() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "phone-key.txt"


def load_key(path: pathlib.Path | None = None, *, new: bool = False) -> str:
    """The key stays the same, so a phone needs the link only once. `new` locks out every phone that had the old one."""
    path = path or default_key_path()
    if not new and path.is_file() and len(key := path.read_text(encoding="ascii").strip()) >= 22:
        return key
    key = secrets.token_urlsafe(16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key, encoding="ascii")
    return key
