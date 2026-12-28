"""运行真实记忆页脚本，模拟后台失败、重试、轮询和切换账号。"""

import pytest
from test_async_memory_ui import NODE, run_js


@pytest.mark.skipif(not NODE, reason="需要 Node 运行前端脚本")
def test_retry_only_the_failed_job_and_follow_its_status():
    run_js(r"""
const html = readFileSync("memories.html", "utf8");
const fields = {};
for (const [tag, id] of html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)) {
  fields[id] = Object.assign(new Element(), {hidden: tag.includes(" hidden")});
}
const agent = "agent-common", id = "session:123";
const job = {id, agent, status:"failed", attempts:3, error:"TimeoutError", retryable:true};
const ledger = {
  mode:"read_write", auto_capture_enabled:true, session_enabled:true, waiting_sessions:0,
  jobs:[job, {...job, id:"old", retryable:false}], cards:[], changes:[]
};
let poll, user = "test";
const requests = [], main = new Element();
Object.assign(document, {
  getElementById:id => fields[id], querySelector:() => main, addEventListener() {}
});
async function fetch(url, {method, body}) {
  const path = url.pathname.slice("/api/v1/".length);
  if (path.includes("/retry")) {
    requests.push({method, path, user:url.searchParams.get("user_id"), ...JSON.parse(body)});
    Object.assign(job, {status:"queued", attempts:0, retryable:false});
    return {ok:true, status:202, json:async () => ({queued:1, job_ids:[id]})};
  }
  const data = {
    agents:{agents:[agent], definitions:[{name:agent}], memory_available:true},
    "memories/preferences":{profile:{}}, "memories/personal":{results:[]}, "memories/ledger":ledger
  }[path];
  assert.ok(data, path);
  return {ok:true, json:async () => structuredClone(data)};
}
runInNewContext(html.split("<script>")[1].split("</script>")[0], {
  document, URL, URLSearchParams, fetch, workspaceAccount:{id:user, locked:false},
  localStorage:{getItem:() => user}, location:{origin:"https://example.invalid", search:""},
  Option:function(label,value,_,selected){return {value,selected};},
  setTimeout:callback => {poll=callback;}, clearTimeout:()=>{poll=null;}
});
await new Promise(resolve => setImmediate(resolve));
const row = () => fields.jobs.children[0];
assert.match(row().textContent, /整理超时/);
assert.equal(fields.jobs.children[1].querySelector("button"), null);
const retry = row().querySelector("button");
assert.equal(retry.textContent, "重试这条任务");
await Promise.all([retry.onclick(),retry.onclick()]);
assert.deepEqual(requests, [{method:"POST",path:"memories/jobs/session%3A123/retry",
                             user:"test",agent_name:agent}]);
assert.equal(fields.notice.textContent,"");
assert.ok(fields.jobDetails.open && fields.reviewSessions.disabled);
assert.equal(row().querySelector("button"),null);
assert.doesNotMatch(row().textContent,/TimeoutError|失败/);
job.attempts = 1;
await poll();
assert.match(row().textContent,/等待自动重试/);
Object.assign(job, {status:"failed",attempts:3,retryable:true,stats:{
  reason:"提取事实超时",stage:"extract",elapsed_ms:40008,batch_size:2}});
await poll();
assert.match(row().textContent,/共 2 轮.*模型提取.*40\.0 秒.*提取事实超时/);
assert.equal(fields.notice.textContent,"");
assert.equal(poll,null);
await retry.onclick();
assert.equal(requests.length,1);
user = "other";
await row().querySelector("button").onclick();
assert.equal(requests.length,1);
assert.match(fields.notice.textContent,/身份已切换/);
""")
