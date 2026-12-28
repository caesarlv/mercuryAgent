"""页面登记的 MCP 使用独立客户端。每次请求都把 TLS 连接固定到核验过的公网地址。"""

import asyncio
import ipaddress
import socket

import httpx2

from .pool import ConnectorError


async def public_ip(host: str) -> str:
    records = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(record[4][0]) for record in records]
    if not ips or any(
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_link_local
        or (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo))
        for ip in ips
    ):
        raise ConnectorError("private_address")
    return str(min(ips, key=lambda addr: addr.version))


def public_transport(config: dict):
    from fastmcp.client.transports.http import StreamableHttpTransport

    url = httpx2.URL(config["url"])

    class AppTransport(httpx2.AsyncHTTPTransport):
        async def handle_async_request(self, request):
            # 仅在真正发包时附加 Key。SDK、请求日志和异常拿到的地址不含凭据。
            target = request.url
            try:
                request.url = target.copy_add_param("key", config["app_key"].get_secret_value())
                return await super().handle_async_request(request)
            finally:
                request.url = target

    async def check(response):
        code = None
        if response.status_code in (401, 403):
            code = "remote_auth_failed"
        elif (
            url.host == "mcp.amap.com"
            and response.request.method == "POST"
            and "application/json" in response.headers.get("content-type", "").lower()
        ):
            # 高德可能以 HTTP 200 返回非 JSON-RPC 鉴权错误。
            await response.aread()
            try:
                body = response.json()
            except ValueError:
                return
            if isinstance(body, dict) and str(body.get("infocode")) in {"10001", "10009"}:
                code = "amap_key_invalid"
        if code:
            config["connection_error"] = code
            raise ConnectorError(code)

    async def pin(request):
        if request.url != url:
            raise ConnectorError("unexpected_endpoint")
        request.url = url.copy_with(host=await public_ip(url.host))
        request.headers["host"] = url.host
        request.extensions["sni_hostname"] = url.host

    def client(**kwargs):
        if config.get("app_key"):
            kwargs["transport"] = AppTransport(trust_env=False)
        kwargs.update(
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [pin], "response": [check]},
        )
        return httpx2.AsyncClient(**kwargs)

    return StreamableHttpTransport(
        config["url"], headers=config["headers"], httpx_client_factory=client
    )
