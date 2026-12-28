"""按用户、版本、时间查询证据。分析在单个可读图组内进行，路径不跨权限域。"""

import json
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime

from .config import Problem
from .database import now
from .graph_facts import Facts, decision, effective, policy_for


def freeze(conn, job):
    """仅在图组真正可见时生成快照，停用时在同一事务关闭。"""
    _, policy = policy_for(conn, job["kb_id"])
    rows = conn.execute(
        """SELECT x.chunk,x.payload,x.reused,c.text,c.page,c.position,c.section,
       m.valid_from,m.valid_to FROM graph_extracts x JOIN chunks c
       ON c.job_id=x.job AND c.chunk_id=x.chunk
       LEFT JOIN document_metadata m ON m.doc_id=?
       WHERE x.job=? ORDER BY c.position""",
        (job["doc_id"], job["job_id"]),
    )
    entries = []
    for row in rows:
        for raw in Facts.model_validate_json(row["payload"]).facts:
            key = raw.key()
            review, editor, updated = decision(conn, job["doc_id"], key)
            chosen = effective(raw, review, policy, row["text"])
            entries.append(
                dict(
                    chunk=row["chunk"],
                    key=key,
                    page=row["page"],
                    ordinal=row["position"],
                    section=row["section"],
                    reused=bool(row["reused"]),
                    accepted=chosen is not None,
                    exclusive=bool(
                        chosen
                        and any(
                            rule.exclusive
                            and (rule.head, rule.relation, rule.tail)
                            == (chosen.head_type, chosen.relation, chosen.tail_type)
                            for rule in policy.rules
                        )
                    ),
                    review=review.action if review else "pending",
                    editor=editor,
                    updated=updated,
                    valid_from=row["valid_from"],
                    valid_to=row["valid_to"],
                    fact=(chosen or raw).model_dump(mode="json"),
                )
            )
    return json.dumps(entries, ensure_ascii=False, separators=(",", ":"))


def capture(conn, group_id):

    jobs = conn.execute(
        """SELECT j.job_id,d.id doc_id,d.kb_id FROM graph_jobs j
        JOIN graph_groups g ON j.group_id=g.group_id AND g.status='active'
        JOIN versions v ON v.job_id=j.job_id
        JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
        WHERE j.group_id=? AND j.status='ready'
         AND EXISTS(SELECT 1 FROM graph_extracts WHERE job=j.job_id)
         AND NOT EXISTS(SELECT 1 FROM graph_snapshots WHERE job=j.job_id AND ended IS NULL)""",
        (group_id,),
    ).fetchall()
    stamp = now()
    for job in jobs:
        payload = freeze(conn, job)
        conn.execute(
            """INSERT INTO graph_snapshots(job,group_id,started,ended,facts)
               VALUES (?,?,?,NULL,?)""",
            (job["job_id"], group_id, stamp, payload),
        )


def records(conn, kb, *, as_of=None, known_at=None, history=False):
    """业务时间按日，系统时间按实际可查区间。历史不依赖旧 Neo4j 图组仍然存在。"""
    if known_at and (known_at.tzinfo is None or history):
        raise Problem(422, "invalid_snapshot", "时点查询需要携带时区，不能同时选择全部版本。")
    at = known_at.astimezone(UTC).isoformat(timespec="milliseconds") if known_at else None
    day = (as_of or (known_at or datetime.now(UTC)).astimezone(UTC).date()).isoformat()
    rows = conn.execute(
        """SELECT p.*,d.id doc,d.filename,v.version
        FROM graph_snapshots p JOIN versions v ON v.job_id=p.job
        JOIN documents d ON d.id=v.document_id
        WHERE d.kb_id=:kb AND (
        (:at IS NULL AND d.active_version=v.version AND p.ended IS NULL)
        OR (:at IS NOT NULL AND p.started<=:at AND (p.ended IS NULL OR p.ended>:at))
        OR :history) ORDER BY p.started DESC,d.id""",
        {"kb": kb, "at": at, "history": int(history)},
    )
    for row in rows:
        for item in json.loads(row["facts"]):
            f = item["fact"]
            first, last = item.pop("valid_from"), item.pop("valid_to")
            active = (
                item.pop("accepted")
                and (not f["start"] or f["start"] <= day)
                and (not f["end"] or day < f["end"])
                and (not first or first <= day)
                and (not last or last >= day)
            )
            yield dict(
                **item,
                doc=row["doc"],
                job=row["job"],
                filename=row["filename"],
                version=row["version"],
                started=row["started"],
                ended=row["ended"],
                group=row["group_id"],
                active=active,
            )


def inspect(
    db,
    actor,
    kb,
    *,
    as_of=None,
    known_at=None,
    history=False,
    q="",
    source="",
    target="",
    limit=100,
    offset=0,
    hops=3,
):
    with db.scope(actor, kb, manage=bool(known_at or history)) as conn:
        revision, policy = policy_for(conn, kb)
        docs = conn.execute(
            """SELECT d.filename,v.version,count(*) chunks,sum(x.reused) reused
            FROM graph_extracts x JOIN versions v ON v.job_id=x.job
            JOIN documents d ON d.id=v.document_id AND d.active_version=v.version
            WHERE d.kb_id=? GROUP BY x.job,d.filename,v.version""",
            (kb,),
        ).fetchall()
        conflicts = defaultdict(set)
        groups = defaultdict(list)
        matches = []
        total = 0
        counts = Counter()
        evidence = defaultdict(set)
        for item in records(conn, kb, as_of=as_of, known_at=known_at, history=history):
            f = item["fact"]
            head, rel, tail = f["head"], f["relation"], f["tail"]
            group = item["group"]
            counts[item["review"]] += 1
            if not history and item["active"]:
                counts["active"] += 1
                groups[group].append((head, rel, tail))
                evidence[group, head, rel, tail].add(item["doc"])
                if item.get("exclusive"):
                    conflicts[group, head, rel].add(tail)
            if (
                q
                and q.casefold()
                not in " ".join([head, rel, tail, f["quote"], item["filename"]]).casefold()
            ):
                continue
            if offset <= total < offset + limit:
                matches.append(item)
            total += 1
    counts["multi_source"] = sum(len(docs) > 1 for docs in evidence.values())
    issues = [
        {"head": h, "relation": r, "values": sorted(t)}
        for (_, h, r), t in conflicts.items()
        if len(t) > 1
    ]
    return dict(
        revision=revision,
        policy=policy,
        items=matches,
        total=total,
        counts=counts,
        documents=[dict(d, reused=int(d["reused"])) for d in docs],
        conflicts=issues,
        analysis=[analyze(edges, source, target, hops) for edges in groups.values()],
    )


def analyze(edges, source, target, hops):
    """无向最短路径与标签传播社区；影响范围沿依赖关系反向遍历。"""
    adj = defaultdict(set)
    reverse = defaultdict(set)
    links = {}
    for a, r, b in edges:
        if a == b:
            continue
        adj[a].add(b)
        adj[b].add(a)
        reverse[b].add(a)
        links.setdefault((a, b), [a, r, b])
        links.setdefault((b, a), [a, r, b])
    if source and source not in adj:
        return {}
    prev = {}
    impact = {}
    if source:
        queue = deque([source])
        prev[source] = None
        while queue and target not in prev:
            n = queue.popleft()
            for m in sorted(adj[n]):
                if m not in prev:
                    prev[m] = n
                    queue.append(m)
        queue = deque([source])
        impact[source] = 0
        while queue:
            n = queue.popleft()
            if impact[n] < hops:
                for m in sorted(reverse[n]):
                    if m not in impact:
                        impact[m] = impact[n] + 1
                        queue.append(m)
        impact.pop(source)
    path = []
    node = target
    while node in prev and prev[node] is not None:
        path.append(links[prev[node], node])
        node = prev[node]
    labels = {n: n for n in adj}
    for _ in range(10):
        changed = False
        for n in sorted(adj):
            freq = Counter(labels[m] for m in adj[n])
            maximum = max(freq.values())
            if freq[labels[n]] != maximum:
                labels[n] = min(k for k, v in freq.items() if v == maximum)
                changed = True
        if not changed:
            break
    communities = defaultdict(list)
    for n in sorted(adj):
        communities[labels[n]].append(n)
    return dict(
        path=path[::-1],
        impact=sorted(impact.items(), key=lambda x: x[1])[:100],
        centrality=sorted(
            ((n, len(edges) / max(len(adj) - 1, 1)) for n, edges in adj.items()),
            key=lambda x: (-x[1], x[0]),
        )[:15],
        communities=[v[:50] for v in sorted(communities.values(), key=len, reverse=True)[:20]],
    )


def date_filter(conn, episodes, day=None):
    """在工作台与 Agent 检索同时过滤不在生效期的关系。"""
    day = day or datetime.now(UTC).date()
    checks = {}
    for start in range(0, len(episodes), 200):
        batch = episodes[start : start + 200]
        marks = ",".join("?" for _ in batch)
        for row in conn.execute(
            f"""SELECT e.episode_uuid,x.payload,v.document_id,d.kb_id,c.text,
            m.valid_from,m.valid_to FROM graph_episodes e JOIN versions v ON v.job_id=e.job_id
            JOIN documents d ON d.id=v.document_id
            LEFT JOIN graph_extracts x ON x.chunk=e.chunk_id AND x.job=e.job_id
            LEFT JOIN chunks c ON c.chunk_id=x.chunk LEFT JOIN document_metadata m ON m.doc_id=d.id
            WHERE e.episode_uuid IN ({marks})""",
            batch,
        ):
            ep, payload, doc, kb, text, first, last = row
            if (first and first > day.isoformat()) or (last and last < day.isoformat()):
                checks[ep] = set()
            elif payload:
                checks[ep] = set()
                _, policy = policy_for(conn, kb)
                for raw in Facts.model_validate_json(payload).facts:
                    f = effective(raw, decision(conn, doc, raw.key())[0], policy, text)
                    if f and (not f.start or f.start <= day) and (not f.end or day < f.end):
                        checks[ep].add(
                            (
                                f.head,
                                f.relation,
                                f.tail,
                                f"{f.head} {f.relation} {f.tail}。{f.quote}",
                            )
                        )
    return checks
