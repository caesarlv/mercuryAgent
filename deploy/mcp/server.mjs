// Independent, stateless MCP endpoint. Only the authenticated application supplies identity.
import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { join, resolve } from 'node:path'
import { parseEnv } from 'node:util'
import { Server } from '@modelcontextprotocol/sdk/server/index.js'
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js'
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js'

const root = resolve(import.meta.dirname, '../..')
const { MCP_HTTP_TOKEN: token, VOLCENGINE_SEARCH_API_KEY: searchKey, DATA_DIR = 'data',
  MCP_HTTP_BASE_URL: base = 'http://127.0.0.1:8765' } = parseEnv(readFileSync(join(root, '.env'), 'utf8'))
if (!/^[!-~]{32,256}$/.test(token ?? '') || !/^http:\/\/127\.0\.0\.1:[1-9]\d{0,4}$/.test(base)) {
  throw new Error('Check MCP_HTTP_TOKEN and the local MCP_HTTP_BASE_URL')
}
const address = new URL(base)
const data = resolve(root, DATA_DIR)
const { web_search: spec } = JSON.parse(readFileSync(
  join(root, 'src/mercury_agent/connectors/builtins/volcengine_search.json'), 'utf8'))

// Set options before loading weather-mcp. Never export .env to plugin code.
Object.assign(process.env, { DO_NOT_TRACK: '1', WEATHER_UNITS: 'metric', ENABLED_TOOLS: 'all' })
const { createWeatherServer } = await import('@dangahagan/weather-mcp/dist/server/weatherServer.js')
const { LocationStore } = await import('@dangahagan/weather-mcp/dist/services/locationStore.js')

function weatherServer(headers) {
  const tenant = headers['x-mercury-workspace']
  const user = headers['x-mercury-user']
  if (!/^([a-z][a-z0-9-]{0,39}|_default)$/.test(tenant ?? '') || !/^[a-f0-9]{64}$/.test(user ?? '')) {
    return null
  }
  const workspace = tenant === '_default' ? data : join(data, 'tenants', tenant)
  const path = join(workspace, 'connector-users', user, 'weather', '.weather-mcp', 'locations.json')
  return createWeatherServer({ locationStore: new LocationStore(path), remoteCallers: true })
}

function searchPayload(args) {
  const Query = args.Query?.trim()
  const SearchType = args.SearchType?.trim().toLowerCase() || 'web'
  const image = SearchType === 'image'
  const Count = args.Count ?? (image ? 5 : 10)
  if (!Query || [...Query].length > 100 || !['web', 'image'].includes(SearchType) ||
      !Number.isInteger(Count) || Count < 1 || Count > (image ? 5 : 50) ||
      ![0, 1].includes(args.AuthLevel ?? 0)) throw new Error('Invalid search parameters')
  const payload = { Query, SearchType, Count }
  if (args.QueryRewrite != null) payload.QueryControl = { QueryRewrite: args.QueryRewrite }
  const filter = {}
  if (args.AuthLevel) filter.AuthInfoLevel = args.AuthLevel
  for (const name of ['NeedContent', 'NeedUrl', 'Sites', 'BlockHosts', 'Industry']) {
    if (args[name] != null && args[name] !== '') filter[name] = args[name]
  }
  if (Object.keys(filter).length) payload.Filter = filter
  if (args.TimeRange) payload.TimeRange = args.TimeRange
  if (args.ContentFormats) payload.ContentFormats = args.ContentFormats
  if (image && (payload.TimeRange || payload.Filter || payload.ContentFormats)) {
    throw new Error('Unsupported image filters')
  }
  return payload
}

function searchServer() {
  const server = new Server({ name: 'volcengine_search', version: '1.0.0' }, { capabilities: { tools: {} } })
  server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [{ name: 'web_search', description: spec.description, inputSchema: spec.parameters }],
  }))
  server.setRequestHandler(CallToolRequestSchema, async ({ params }, { signal }) => {
    const error = text => ({ isError: true, content: [{ type: 'text', text }] })
    let payload
    if (params.name !== 'web_search') return error('未知搜索工具')
    try {
      payload = searchPayload(params.arguments)
    } catch {
      return error('请检查搜索词、结果数量和筛选条件')
    }
    try {
      const response = await fetch('https://open.feedcoopapi.com/search_api/web_search', {
        method: 'POST', redirect: 'error',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + searchKey },
        body: JSON.stringify(payload), signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]),
      })
      if (!response.ok) {
        await response.body?.cancel()
        return error('搜索服务返回 HTTP ' + response.status)
      }
      const result = await response.json()
      if (!result.Result || result.ResponseMetadata?.Error) return error('搜索服务未返回有效结果')
      return { content: [{ type: 'text', text: JSON.stringify(result) }], structuredContent: result }
    } catch (err) {
      return error(err.name === 'TimeoutError' ? '搜索服务超时' : '搜索服务连接失败')
    }
  })
  return server
}

createServer(async (req, res) => {
  const reject = status => res.writeHead(status).end()
  if (req.headers.origin || req.headers.host !== address.host) return reject(403)
  if (req.url === '/health' && req.method === 'GET') return res.end('ok')
  if (req.headers.authorization !== 'Bearer ' + token) return reject(401)
  if (req.method !== 'POST') return reject(405)
  try {
    let server
    if (req.url === '/weather') server = weatherServer(req.headers)
    else if (req.url === '/volcengine_search' && searchKey) server = searchServer()
    else return reject(404)
    if (!server) return reject(403)
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined, enableJsonResponse: true,
    })
    res.once('close', () => void Promise.allSettled([transport.close(), server.close()]))
    await server.connect(transport)
    await transport.handleRequest(req, res)
  } catch {
    if (!res.headersSent) reject(500)
    else res.end()
  }
}).listen(Number(address.port || 80), '127.0.0.1')
