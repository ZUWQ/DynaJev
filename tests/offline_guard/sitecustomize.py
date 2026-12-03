"""Test subprocess guard: allow Unix sockets and loopback-only mock HTTP."""
import socket

_original = socket.socket.connect
_original_ex = socket.socket.connect_ex
_original_info = socket.getaddrinfo
_LOCAL = {"127.0.0.1", "::1", "localhost", b"127.0.0.1", b"::1", b"localhost"}


def connect(self, address):
    if isinstance(address, tuple) and address[0] not in _LOCAL:
        raise AssertionError("Offline tests may not connect to external services")
    return _original(self, address)


def connect_ex(self, address):
    if isinstance(address, tuple) and address[0] not in _LOCAL:
        raise AssertionError("Offline tests may not connect to external services")
    return _original_ex(self, address)


def getaddrinfo(host, *args, **kwargs):
    if host is not None and host not in _LOCAL and host not in ("0.0.0.0", "::"):
        raise AssertionError("Offline tests may not resolve external service names")
    return _original_info(host, *args, **kwargs)


socket.socket.connect = connect
socket.socket.connect_ex = connect_ex
socket.getaddrinfo = getaddrinfo
