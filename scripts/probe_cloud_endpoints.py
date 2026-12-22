"""
Probe DNS and TCP reachability for the observed AUX/BroadLink cloud hosts.

This tests connectivity from the machine running the script. It does not prove
that the air conditioner itself can reach the cloud. The optional keepalive
mode sends operating-system TCP keepalive probes; it does not speak the vendor's
device-level heartbeat protocol.
"""

# This standalone CLI prints results and supplies its own exception messages.
# ruff: noqa: INP001, T201, TRY003

from __future__ import annotations

import argparse
import socket
import ssl
import sys
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

HOSTS = (
    "device-gateway-usa-fd7cc04c.smarthomecs.com",
    "device-heartbeat-usa-fd7cc04c.smarthomecs.com",
)
HEARTBEAT_HOST = HOSTS[1]
MAX_TCP_PORT = 65535


def parse_ports(value: str) -> list[int]:
    """Parse a comma-separated list of TCP ports."""
    try:
        ports = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as err:
        message = "ports must be comma-separated integers"
        raise argparse.ArgumentTypeError(message) from err

    if not ports or any(port < 1 or port > MAX_TCP_PORT for port in ports):
        message = f"ports must be between 1 and {MAX_TCP_PORT}"
        raise argparse.ArgumentTypeError(message)
    return list(dict.fromkeys(ports))


def probe_address(  # noqa: PLR0913
    host: str,
    port: int,
    address_info: tuple[Any, ...],
    timeout: float,
    *,
    use_tls: bool,
    keepalive_seconds: float | None,
    keepalive_idle: int,
    keepalive_interval: int,
    keepalive_count: int,
) -> bool:
    """Try one address, optionally holding a TCP keepalive connection open."""
    family, socktype, protocol, _, sockaddr = address_info
    sock = socket.socket(family, socktype, protocol)
    sock.settimeout(timeout)
    started = time.monotonic()

    try:
        sock.connect(sockaddr)
        connected_at = time.monotonic()
        peer = sock.getpeername()
        connect_ms = (connected_at - started) * 1000
        print(f"    TCP {peer[0]}:{port}: connected in {connect_ms:.0f} ms")

        if keepalive_seconds is not None:
            keepalive_options = (
                ("TCP_KEEPIDLE", keepalive_idle),
                ("TCP_KEEPINTVL", keepalive_interval),
                ("TCP_KEEPCNT", keepalive_count),
            )
            for option_name, value in keepalive_options:
                option = getattr(socket, option_name, None)
                if option is None:
                    message = f"this platform does not support {option_name}"
                    raise OSError(message)  # noqa: TRY301
                sock.setsockopt(socket.IPPROTO_TCP, option, value)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(None)
            print(
                f"    TCP keepalive {peer[0]}:{port}: enabled; holding "
                f"{keepalive_seconds:g}s (idle={keepalive_idle}s, "
                f"interval={keepalive_interval}s, retries={keepalive_count})"
            )
            time.sleep(keepalive_seconds)

            sock.setblocking(False)  # noqa: FBT003
            try:
                pending = sock.recv(1, socket.MSG_PEEK)
            except BlockingIOError:
                print(f"    TCP keepalive {peer[0]}:{port}: peer stayed connected")
                sock.close()
                return True
            if pending == b"":
                print(f"    TCP keepalive {peer[0]}:{port}: peer closed the connection")
                sock.close()
                return False
            print(
                f"    TCP keepalive {peer[0]}:{port}: peer sent data; "
                "payload left unread"
            )
            sock.close()
            return True

        if use_tls:
            context = ssl.create_default_context()
            with context.wrap_socket(sock, server_hostname=host) as tls_sock:
                tls_ms = (time.monotonic() - connected_at) * 1000
                print(
                    f"    TLS {peer[0]}:{port}: {tls_sock.version()} handshake "
                    f"completed in {tls_ms:.0f} ms"
                )
            return True

        sock.close()
        return True  # noqa: TRY300
    except (OSError, ssl.SSLError) as err:
        elapsed_ms = (time.monotonic() - started) * 1000
        print(
            f"    TCP/TLS {sockaddr[0]}:{port}: FAILED after {elapsed_ms:.0f} ms: {err}"
        )
        sock.close()
        return False


def probe_host(  # noqa: PLR0913
    host: str,
    ports: Sequence[int],
    tls_ports: set[int],
    timeout: float,
    *,
    send_tcp_keepalives: bool,
    keepalive_seconds: float,
    keepalive_idle: int,
    keepalive_interval: int,
    keepalive_count: int,
) -> tuple[int, int]:
    """Resolve a host and probe each returned address on each selected port."""
    successes = 0
    failures = 0

    for port in ports:
        try:
            started = time.monotonic()
            addresses = socket.getaddrinfo(
                host,
                port,
                family=socket.AF_UNSPEC,
                type=socket.SOCK_STREAM,
            )
            dns_ms = (time.monotonic() - started) * 1000
        except socket.gaierror as err:
            print(f"  DNS {host}: FAILED: {err}")
            failures += 1
            continue

        unique_addresses = list(
            {(info[0], info[2], info[4]): info for info in addresses}.values()
        )
        resolved = sorted({info[4][0] for info in unique_addresses})
        print(f"  DNS {host} port {port}: {', '.join(resolved)} ({dns_ms:.0f} ms)")

        for address_info in unique_addresses:
            use_keepalive = send_tcp_keepalives and host == HEARTBEAT_HOST
            if probe_address(
                host,
                port,
                address_info,
                timeout,
                use_tls=port in tls_ports and not use_keepalive,
                keepalive_seconds=keepalive_seconds if use_keepalive else None,
                keepalive_idle=keepalive_idle,
                keepalive_interval=keepalive_interval,
                keepalive_count=keepalive_count,
            ):
                successes += 1
            else:
                failures += 1

    return successes, failures


def positive_float(value: str) -> float:
    """Parse a positive floating-point value for a timeout or interval."""
    try:
        result = float(value)
    except ValueError as err:
        message = "value must be a number"
        raise argparse.ArgumentTypeError(message) from err
    if result <= 0:
        message = "value must be greater than zero"
        raise argparse.ArgumentTypeError(message)
    return result


def positive_int(value: str) -> int:
    """Parse a positive integer for the probe count."""
    try:
        result = int(value)
    except ValueError as err:
        message = "count must be an integer"
        raise argparse.ArgumentTypeError(message) from err
    if result < 1:
        message = "count must be at least 1"
        raise argparse.ArgumentTypeError(message)
    return result


def main() -> int:
    """Run repeated DNS and connection probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ports",
        type=parse_ports,
        default=parse_ports("80,443"),
        help=(
            "TCP ports to try on both hosts (default: 80,443). These are common "
            "checks, not confirmed device-service ports; "
            "use ports seen in your capture."
        ),
    )
    parser.add_argument(
        "--tls-ports",
        type=parse_ports,
        default=None,
        help="ports on which to also try TLS (default: 443, if included in --ports)",
    )
    parser.add_argument(
        "--count", type=positive_int, default=5, help="probe rounds (default: 5)"
    )
    parser.add_argument(
        "--interval",
        type=positive_float,
        default=5.0,
        help="seconds between rounds (default: 5)",
    )
    parser.add_argument(
        "--timeout",
        type=positive_float,
        default=3.0,
        help="seconds allowed for each connection (default: 3)",
    )
    parser.add_argument(
        "--send-tcp-keepalives",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "enable OS TCP keepalive probes while holding connections to the "
            "device-heartbeat host (enabled by default); this is not the vendor "
            "application heartbeat"
        ),
    )
    parser.add_argument(
        "--keepalive-seconds",
        type=positive_float,
        default=5.0,
        help="hold each heartbeat-host TCP connection this long (default: 5)",
    )
    parser.add_argument(
        "--keepalive-idle",
        type=positive_int,
        default=1,
        help="idle seconds before the first TCP keepalive probe (default: 1)",
    )
    parser.add_argument(
        "--keepalive-interval",
        type=positive_int,
        default=1,
        help="seconds between TCP keepalive probes (default: 1)",
    )
    parser.add_argument(
        "--keepalive-count",
        type=positive_int,
        default=3,
        help="unanswered probes before TCP gives up (default: 3)",
    )
    args = parser.parse_args()

    tls_ports = set(args.tls_ports) if args.tls_ports is not None else {443}
    tls_ports &= set(args.ports)
    extra_tls_ports = (
        set(args.tls_ports or ()) - set(args.ports)
        if args.tls_ports is not None
        else set()
    )
    if extra_tls_ports:
        parser.error(
            "--tls-ports must be included in --ports; missing: "
            + ",".join(map(str, sorted(extra_tls_ports)))
        )

    total_successes = 0
    total_failures = 0
    for round_number in range(1, args.count + 1):
        print(f"\n=== round {round_number}/{args.count} ===")
        for host in HOSTS:
            print(host)
            successes, failures = probe_host(
                host,
                args.ports,
                tls_ports,
                args.timeout,
                send_tcp_keepalives=args.send_tcp_keepalives,
                keepalive_seconds=args.keepalive_seconds,
                keepalive_idle=args.keepalive_idle,
                keepalive_interval=args.keepalive_interval,
                keepalive_count=args.keepalive_count,
            )
            total_successes += successes
            total_failures += failures

        if round_number < args.count:
            time.sleep(args.interval)

    print(
        f"\nSummary: {total_successes} successful connection(s), "
        f"{total_failures} failed attempt(s)."
    )
    print("A successful probe tests this computer's route, not the AC's route.")
    return 0 if total_successes else 1


if __name__ == "__main__":
    sys.exit(main())
