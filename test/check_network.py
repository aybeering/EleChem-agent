"""
简单的网络连通性检测脚本。

用法示例：
    python test/check_network.py
    python test/check_network.py --host api.deepseek.com --port 443 --url https://api.deepseek.com
"""

import argparse
import json
import socket
import time
import urllib.error
import urllib.request


def tcp_check(host: str, port: int, timeout: float = 3.0):
    start = time.time()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            latency = time.time() - start
            return True, latency, None
    except Exception as exc:  # noqa: BLE001
        return False, None, str(exc)


def http_check(url: str, timeout: float = 5.0):
    start = time.time()
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec
            latency = time.time() - start
            return True, resp.status, latency, None
    except urllib.error.HTTPError as exc:  # HTTP reachable but non-2xx
        latency = time.time() - start
        return True, exc.code, latency, None
    except Exception as exc:  # noqa: BLE001
        return False, None, None, str(exc)


def main():
    parser = argparse.ArgumentParser(description="网络连通性检测")
    parser.add_argument("--host", default="api.deepseek.com", help="要检测的主机名")
    parser.add_argument("--port", type=int, default=443, help="要检测的端口")
    parser.add_argument("--url", default="https://api.deepseek.com", help="HTTP/HTTPS 检测的 URL")
    parser.add_argument("--timeout", type=float, default=5.0, help="超时时间（秒）")
    args = parser.parse_args()

    tcp_ok, tcp_latency, tcp_err = tcp_check(args.host, args.port, timeout=args.timeout)
    http_ok, http_status, http_latency, http_err = http_check(args.url, timeout=args.timeout)

    result = {
        "host": args.host,
        "port": args.port,
        "url": args.url,
        "tcp_ok": tcp_ok,
        "tcp_latency_s": tcp_latency,
        "tcp_error": tcp_err,
        "http_ok": http_ok,
        "http_status": http_status,
        "http_latency_s": http_latency,
        "http_error": http_err,
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
