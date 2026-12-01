r'''
Pemodelan topik pergeseran pekerjaan akibat AI dengan panggilan API LLM (OpenAI / ChatGPT API), pembanding BERTopic (skrip 08).
Data = dataset_tk3 (skrip 06) yang lolos validasi skrip 07; teks disiapkan oleh scripts/topic_text.py.

Tahap (jalankan berurutan, tiap tahap bisa dilanjutkan jika terhenti karena ada cache):
    discover     LLM mengusulkan topik secara induktif dari sampel komentar (tanpa kategori awal).
    consolidate  LLM menggabungkan usulan menjadi kodebook (nama, definisi, batas termasuk/bukan).
                 Kodebook dipakai apa adanya oleh assign (tanpa penyuntingan manual).
    assign       LLM menempatkan setiap komentar ke satu topik kodebook (atau OTHER).
    compare      Bandingkan hasil LLM dengan BERTopic (NMI, ARI, tabel silang).
    all          discover -> consolidate -> assign -> compare (compare hanya jika --bertopic diberikan).

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos). Isi OPENAI_API_KEY=... di file .env:
    python .\scripts\09_llm_topics.py            (sama dengan 'all')
  atau per tahap:
    python .\scripts\09_llm_topics.py discover
    python .\scripts\09_llm_topics.py consolidate
    python .\scripts\09_llm_topics.py assign --sample 300 --dry-run
    python .\scripts\09_llm_topics.py assign --sample 300 --variant definitions
    python .\scripts\09_llm_topics.py compare

Versi folder hasil:
    'all' dan 'discover' selalu membuat folder baru data/processed/llm_tk3_<waktu UTC>; run lama tidak ditimpa.
    consolidate, assign, compare otomatis melanjutkan run llm_tk3_* terbaru yang punya hasil tahap sebelumnya.
    --run FOLDER          lanjutkan run tertentu (mis. run lama data/processed/llm_run1_tk3)
    --reuse-cache FOLDER  run baru, tetapi jawaban API yang sudah tersimpan di FOLDER dipakai ulang (tanpa biaya)
    --output              nama dasar folder (bawaan data/processed/llm_tk3)
    --bertopic            bawaan: run bertopic_tk3_* terbaru dari skrip 08
    Di dalam satu run, tahap yang diulang dengan pengaturan berbeda (model, prompt, kodebook) ditolak; buat run baru.
    compare ditulis ke subfolder compare_<nama run BERTopic>, jadi perbandingan dengan run BERTopic lain tidak saling timpa.

Varian prompt untuk tahap assign (--variant): definitions | fewshot | reasoned.
Folder --output sengaja boleh dipakai ulang (berbeda dari script lain) agar proses mahal ini bisa dilanjutkan.
Reprodusibilitas: setiap jawaban API disimpan di calls_<tahap>.jsonl dengan kunci hash (model, prompt, input).
Menjalankan ulang dengan folder yang sama membaca cache sehingga hasilnya identik; simpan file calls_*.jsonl
bersama hasil. Hash kodebook dan prompt dicatat di usage.json.
--mock menjalankan seluruh alur tanpa API (hanya untuk menguji alur kode).
--keep-ids FILE membatasi ke komentar di FILE (mis. in_scope_comment_ids.csv dari skrip 10) untuk analisis
sensitivitas; pakai folder --output baru agar cache tidak tercampur.
Hasil 08 dan 09 tidak digabung: keduanya metode terpisah, dibandingkan di tahap compare dan skrip 10.
'''
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import threading
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topic_text import DEFAULT_INPUT, PROCESSED, latest_run, load_dataset, versioned_output  # noqa: E402  (scripts/topic_text.py)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
OTHER = "OTHER"
UNASSIGNED = "UNASSIGNED"
VARIANTS = ["definitions", "fewshot", "reasoned"]

SCOPE = """\
The research studies how YouTube audiences discuss SHIFTS IN JOBS caused by the implementation of AI: \
jobs lost or replaced, jobs changed, tasks automated, new jobs or skills needed, hiring and employment, \
how workers use AI at work, and who does the work. Comments about AI capabilities count only when they \
say something about how those capabilities affect jobs or work. Industry overpromise, AI bubble or \
profitability talk is NOT a topic of interest unless the comment is about its effect on jobs."""

DISCOVER_SYSTEM = """\
You are a qualitative research assistant doing inductive thematic analysis of YouTube comments. All comments \
were already filtered as being about AI and work.

{scope}

Find which job-shift topics the commenters actually raise. Do not assume topics in advance.

Rules:
- Topics describe the subject of discussion about jobs and AI (for example a kind of job, a mechanism of \
change, a consequence for workers), not tone or sentiment.
- Do not create topics for subjects outside the scope above; ignore comments that are off-scope.
- Each topic needs at least 3 supporting comments from this batch. Cite them by their ids.
- Prefer 6 to 12 specific topics over a few broad ones. Do not create a topic for a single comment.
- Names are 2 to 6 words. Definitions are one sentence.
Always answer by calling the propose_topics tool."""

CONSOLIDATE_SYSTEM = """\
You are a qualitative research assistant building a codebook for coding YouTube comments about shifts in jobs \
caused by AI. You receive many topic proposals produced independently from different batches of comments. \
Merge duplicates and near-duplicates, split nothing unless a proposal is clearly two subjects, and produce a \
final codebook of 8 to 20 mutually distinguishable topics.

{scope}

Drop proposals that fall outside this scope. For every topic give: a short name, a one-sentence definition, \
an include rule (what belongs), an exclude rule (what looks similar but belongs elsewhere, naming the other \
topic), and up to 3 example ids chosen from the supporting ids you were given. A topic must be about a \
subject, not a tone. Do not add a catch-all topic; the coder has a separate OTHER label.
Always answer by calling the write_codebook tool."""

ASSIGN_SYSTEM = """\
You code YouTube comments about shifts in jobs caused by AI using a fixed codebook. For each comment choose \
the one topic that the comment is mainly about. Judge the subject, not the tone. Use {other} when the comment \
is not about a job shift caused by AI, is too vague to tell, or fits none of the topics. Use the include and \
exclude rules to separate similar topics. A reply may show the comment it replies to as PARENT; use it only \
as context and code the reply itself. Optionally give a secondary topic if the comment clearly covers two \
subjects. Confidence is low, medium, or high.

CODEBOOK
{codebook}
{examples}
Always answer by calling the record_assignments tool, with one entry per comment id."""

DISCOVER_TOOL = {
    "name": "propose_topics",
    "description": "Record the topics found in this batch of comments.",
    "input_schema": {
        "type": "object",
        "properties": {"topics": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}, "definition": {"type": "string"},
                "supporting_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "definition", "supporting_ids"],
        }}},
        "required": ["topics"],
    },
}

CONSOLIDATE_TOOL = {
    "name": "write_codebook",
    "description": "Record the final codebook.",
    "input_schema": {
        "type": "object",
        "properties": {"topics": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}, "definition": {"type": "string"},
                "include": {"type": "string"}, "exclude": {"type": "string"},
                "example_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "definition", "include", "exclude"],
        }}},
        "required": ["topics"],
    },
}


def assign_tool(valid_topics, reasoned):
    properties = {
        "id": {"type": "string"},
        "topic": {"type": "string", "enum": valid_topics},
        "secondary": {"type": "string", "enum": valid_topics + [""]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    }
    required = ["id", "topic", "confidence"]
    if reasoned:
        properties["reason"] = {"type": "string", "description": "At most 15 words, written before choosing the topic."}
        required = ["id", "reason", "topic", "confidence"]
    return {
        "name": "record_assignments",
        "description": "Record the topic of every comment.",
        "input_schema": {"type": "object", "properties": {"assignments": {"type": "array", "items": {
            "type": "object", "properties": properties, "required": required}}},
            "required": ["assignments"]},
    }


class RealClient:
    """Klien OpenAI (ChatGPT API) via Responses API dengan function calling yang dipaksa."""
    REASONING_HEADROOM = 16000  # token penalaran model reasoning ikut dihitung di max_output_tokens

    def __init__(self, temperature, reasoning_effort=None):
        import openai
        from dotenv import load_dotenv

        # Membaca konfigurasi dari file .env di folder utama (sama seperti script 01-03).
        load_dotenv(ROOT / ".env")
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY belum diisi dalam .env.")
        self.openai = openai
        self.client = openai.OpenAI(api_key=api_key, max_retries=6)
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort

    def call(self, model, system, user, tool, max_tokens):
        function = {"type": "function", "name": tool["name"], "description": tool["description"],
                    "parameters": tool["input_schema"]}
        kwargs = dict(model=model, instructions=system, input=user, tools=[function],
                      tool_choice={"type": "function", "name": tool["name"]},
                      max_output_tokens=max_tokens + self.REASONING_HEADROOM, store=False)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        while True:
            try:
                response = self.client.responses.create(**kwargs)
                break
            except self.openai.BadRequestError as error:
                message = str(error).lower()
                dropped = next((k for k in ("temperature", "reasoning") if k in kwargs and k in message), None)
                if dropped is None:
                    raise
                kwargs.pop(dropped)  # model tidak mendukung parameter ini; ulangi tanpanya
        call = next((item for item in response.output if item.type == "function_call"), None)
        if call is None:
            raise ValueError(f"Respons tanpa function_call (status={response.status}, "
                             f"incomplete={getattr(response, 'incomplete_details', None)})")
        try:
            arguments = json.loads(call.arguments)
        except json.JSONDecodeError as error:
            raise ValueError(f"Argumen function_call bukan JSON valid (kemungkinan terpotong): {error}") from error
        usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        return arguments, usage


class MockClient:
    """Pengganti tanpa API: hanya menguji alur kode, bukan kualitas topik."""
    KEYWORDS = {"jobs": ["job", "jobs", "replace", "worker", "workers", "coder", "developer"],
                "scam": ["scam", "bubble", "hype", "profit", "bs"],
                "geo": ["china", "usa", "america", "war", "russia"]}

    def call(self, model, system, user, tool, max_tokens):
        usage = {"input_tokens": len(system + user) // 4, "output_tokens": 200}
        if tool["name"] == "propose_topics":
            ids = [line.split("]", 1)[0].lstrip("[") for line in user.splitlines() if line.startswith("[")]
            groups = {key: [i for i, line in zip(ids, [l for l in user.splitlines() if l.startswith("[")])
                            if any(w in line.lower() for w in words)] for key, words in self.KEYWORDS.items()}
            topics = [{"name": f"mock {key}", "definition": f"mock topic {key}", "supporting_ids": found[:5]}
                      for key, found in groups.items() if len(found) >= 3]
            return {"topics": topics}, usage
        if tool["name"] == "write_codebook":
            proposals = json.loads(user.split("PROPOSALS\n", 1)[1])
            seen, topics = set(), []
            for proposal in proposals:
                if proposal["name"] in seen:
                    continue
                seen.add(proposal["name"])
                topics.append({"name": proposal["name"], "definition": proposal["definition"],
                               "include": "mock", "exclude": "mock", "example_ids": proposal["supporting_ids"][:3]})
            return {"topics": topics}, usage
        names = tool["input_schema"]["properties"]["assignments"]["items"]["properties"]["topic"]["enum"]
        order = [n for n in names if n != OTHER]
        rows = []
        for line in user.splitlines():
            if not line.startswith("["):
                continue
            cid, text = line.split("]", 1)
            cid, text = cid.lstrip("["), text.lower()
            pick = OTHER
            for key, words in self.KEYWORDS.items():
                if any(w in text for w in words):
                    index = list(self.KEYWORDS).index(key)
                    pick = order[index] if index < len(order) else OTHER
                    break
            row = {"id": cid, "topic": pick, "confidence": "low"}
            if "reason" in tool["input_schema"]["properties"]["assignments"]["items"]["properties"]:
                row = {"id": cid, "reason": "mock", "topic": pick, "confidence": "low"}
            rows.append(row)
        return {"assignments": rows}, usage


class CachedCaller:
    def __init__(self, client, path, workers):
        self.client, self.path, self.workers = client, path, workers
        self.lock = threading.Lock()
        self.cache = {}
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cached": 0}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.cache[record["key"]] = record["result"]

    def call(self, model, system, user, tool, max_tokens):
        key = hashlib.sha256(json.dumps([model, system, user, tool["name"], tool["input_schema"]],
                                        sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.cache:
                self.usage["cached"] += 1
                return self.cache[key]
        result, usage = self.client.call(model, system, user, tool, max_tokens)
        with self.lock:
            self.cache[key] = result
            self.usage["calls"] += 1
            self.usage["input_tokens"] += usage["input_tokens"]
            self.usage["output_tokens"] += usage["output_tokens"]
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
        return result

    def map(self, jobs):
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda job: self.call(*job), jobs))


def load_corpus(args):
    corpus, lineage = load_dataset(args.input, args.validation, args.require_manual_audit,
                                   getattr(args, "keep_ids", None))
    if args.dry_run:
        return corpus
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "lineage.json").write_text(json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return corpus


def clip(text, limit=1200):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def make_caller(args, name):
    client = MockClient() if args.mock else RealClient(args.temperature, args.reasoning_effort)
    args.output.mkdir(parents=True, exist_ok=True)
    return CachedCaller(client, args.output / f"calls_{name}.jsonl", args.workers)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_settings(args, name, settings):
    """Tolak mengulang tahap di run yang sama dengan pengaturan berbeda (hasil lama akan tertimpa)."""
    path = args.output / "usage.json"
    if not path.is_file():
        return
    old = json.loads(path.read_text(encoding="utf-8")).get(name, {}).get("settings")
    if old is not None and old != settings:
        changed = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
        raise ValueError(f"Run {args.output.name} sudah punya hasil '{name}' dengan pengaturan lain ({', '.join(changed)}). "
                         f"Buat versi baru yang memakai ulang jawaban API lama: 09_llm_topics.py all --reuse-cache {args.output}")


def save_usage(args, name, caller, extra=None):
    path = args.output / "usage.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data[name] = {**caller.usage, **(extra or {}), "mock": args.mock}
    if getattr(args, "_settings", None):
        data[name]["settings"] = args._settings
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ discover
def stage_discover(args):
    corpus = load_corpus(args)
    rng = random.Random(SEED)
    per_video = args.discover_sample // corpus["video_id"].nunique()
    parts = [group.sample(n=min(per_video, len(group)), random_state=SEED)
             for _, group in corpus.groupby("video_id")]
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["did"] = [f"d{i}" for i in range(len(sample))]
    chunks = [sample.iloc[i:i + args.discover_chunk] for i in range(0, len(sample), args.discover_chunk)]
    args._settings = {"model": args.discover_model, "prompt_sha256": sha256_text(DISCOVER_SYSTEM.format(scope=SCOPE)),
                      "discover_sample": args.discover_sample, "discover_chunk": args.discover_chunk,
                      "keep_ids": str(args.keep_ids) if args.keep_ids else None, "mock": args.mock}
    check_settings(args, "discover", args._settings)
    jobs = []
    for chunk in chunks:
        body = "\n".join(f"[{row.did}] {clip(row.text_model)}" for row in chunk.itertuples())
        jobs.append((args.discover_model, DISCOVER_SYSTEM.format(scope=SCOPE), f"Comments:\n{body}", DISCOVER_TOOL, 4096))
    if args.dry_run:
        return dry_run_report(jobs, "discover")
    caller = make_caller(args, "discover")
    results = caller.map(jobs)
    valid = set(sample["did"])
    proposals = []
    for number, (chunk, result) in enumerate(zip(chunks, results)):
        for topic in result.get("topics", []):
            support = [i for i in topic.get("supporting_ids", []) if i in valid]
            if len(support) >= 3:
                proposals.append({"chunk": number, "name": topic["name"], "definition": topic["definition"],
                                  "supporting_ids": support})
    if not proposals:
        raise ValueError("Tidak ada usulan topik yang valid dari tahap discover")
    sample[["did", "comment_id", "video_id", "text_model"]].to_parquet(args.output / "discover_sample.parquet", index=False)
    (args.output / "discover_proposals.json").write_text(json.dumps(proposals, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_usage(args, "discover", caller, {"chunks": len(chunks), "proposals": len(proposals)})
    print(f"Discover selesai: {len(chunks)} batch, {len(proposals)} usulan topik. Panggilan baru: {caller.usage['calls']}")


# --------------------------------------------------------------- consolidate
def stage_consolidate(args):
    proposals = json.loads((args.output / "discover_proposals.json").read_text(encoding="utf-8"))
    sample = pd.read_parquet(args.output / "discover_sample.parquet").set_index("did")
    user = "PROPOSALS\n" + json.dumps(proposals, ensure_ascii=False)
    system = CONSOLIDATE_SYSTEM.format(scope=SCOPE)
    args._settings = {"model": args.consolidate_model, "prompt_sha256": sha256_text(system),
                      "proposals_sha256": sha256_text(json.dumps(proposals, ensure_ascii=False)), "mock": args.mock}
    check_settings(args, "consolidate", args._settings)
    jobs = [(args.consolidate_model, system, user, CONSOLIDATE_TOOL, 12000)]
    if args.dry_run:
        return dry_run_report(jobs, "consolidate")
    caller = make_caller(args, "consolidate")
    result = caller.map(jobs)[0]
    topics = result.get("topics", [])
    if not args.mock and not 5 <= len(topics) <= 40:
        raise ValueError(f"Jumlah topik kodebook tidak wajar: {len(topics)}")
    codebook = []
    for number, topic in enumerate(topics, start=1):
        examples = [{"id": i, "comment_id": sample.at[i, "comment_id"], "text": clip(sample.at[i, "text_model"], 400)}
                    for i in topic.get("example_ids", []) if i in sample.index][:3]
        codebook.append({"id": f"T{number:02d}", "name": topic["name"], "definition": topic["definition"],
                         "include": topic["include"], "exclude": topic["exclude"],
                         "examples": examples})
    (args.output / "codebook.json").write_text(json.dumps(codebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Kodebook topik (hasil LLM tahap consolidate)\n"]
    for item in codebook:
        lines.append(f"## {item['id']} {item['name']}\n{item['definition']}\n"
                     f"- Termasuk: {item['include']}\n- Bukan: {item['exclude']}\n")
    (args.output / "codebook.md").write_text("\n".join(lines), encoding="utf-8")
    save_usage(args, "consolidate", caller, {"topics": len(codebook), "model": args.consolidate_model,
                                             "prompt_sha256": sha256_text(system),
                                             "codebook_sha256": sha256_text(json.dumps(codebook, ensure_ascii=False))})
    print(f"Kodebook: {len(codebook)} topik -> {args.output / 'codebook.json'}")


# -------------------------------------------------------------------- assign
def format_codebook(codebook):
    return "\n".join(f"{t['id']} {t['name']}: {t['definition']} INCLUDE: {t['include']} EXCLUDE: {t['exclude']}"
                     for t in codebook)


def format_examples(codebook):
    rows = [f"{t['id']}: \"{e['text']}\"" for t in codebook for e in t.get("examples", [])]
    return ("\nEXAMPLES (one per line, topic id then comment)\n" + "\n".join(rows) + "\n") if rows else ""


def stage_assign(args):
    corpus = load_corpus(args)
    codebook = json.loads((args.codebook or args.output / "codebook.json").read_text(encoding="utf-8"))
    ids = [t["id"] for t in codebook]
    if len(set(ids)) != len(ids):
        raise ValueError("id topik ganda di kodebook")
    valid = ids + [OTHER]
    if args.sample:
        corpus = corpus.sample(n=min(args.sample, len(corpus)), random_state=SEED)
    corpus = corpus.sort_values("comment_id").reset_index(drop=True)
    system = ASSIGN_SYSTEM.format(
        other=OTHER, codebook=format_codebook(codebook),
        examples=format_examples(codebook) if args.variant == "fewshot" else "")
    tool = assign_tool(valid, reasoned=args.variant == "reasoned")
    stem = f"assignments_{args.variant}" + (f"_sample{args.sample}" if args.sample else "")
    args._settings = {"model": args.assign_model, "prompt_sha256": sha256_text(system),
                      "codebook_sha256": sha256_text(json.dumps(codebook, ensure_ascii=False)),
                      "batch_size": args.batch_size, "keep_ids": str(args.keep_ids) if args.keep_ids else None,
                      "mock": args.mock}
    check_settings(args, stem, args._settings)
    batches = [corpus.iloc[i:i + args.batch_size] for i in range(0, len(corpus), args.batch_size)]

    def render(keys, rows):
        lines = []
        for key, row in zip(keys, rows.itertuples()):
            if isinstance(row.parent_text_model, str) and row.parent_text_model:
                lines.append(f"[{key}] PARENT: {clip(row.parent_text_model, 400)} || REPLY: {clip(row.text_model)}")
            else:
                lines.append(f"[{key}] {clip(row.text_model)}")
        return "\n".join(lines)

    def build(batch):
        body = render([f"c{n + 1}" for n in range(len(batch))], batch)
        return (args.assign_model, system, f"Comments:\n{body}", tool, 4096)

    jobs = [build(batch) for batch in batches]
    if args.dry_run:
        print(jobs[0][1][:1500], "\n...\n", jobs[0][2][:600])
        return dry_run_report(jobs, "assign")
    caller = make_caller(args, f"assign_{args.variant}")

    def run_batch(batch):
        wanted = {f"c{n + 1}": cid for n, cid in enumerate(batch["comment_id"])}
        got, retries = {}, 0
        while True:
            pending = [k for k in wanted if k not in got]
            if not pending or retries > 1:
                break
            sub = batch.iloc[[int(k[1:]) - 1 for k in pending]]
            body = render(pending, sub)
            result = caller.call(args.assign_model, system, f"Comments:\n{body}", tool, 4096)
            for item in result.get("assignments", []):
                if item.get("id") in wanted and item.get("topic") in valid and item["id"] not in got:
                    got[item["id"]] = item
            retries += 1
        rows = []
        for key, cid in wanted.items():
            item = got.get(key, {})
            rows.append({"comment_id": cid, "llm_topic": item.get("topic", UNASSIGNED),
                         "llm_secondary": item.get("secondary") or None,
                         "llm_confidence": item.get("confidence"), "llm_reason": item.get("reason")})
        return rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_batch, batches))
    table = pd.DataFrame([row for rows in results for row in rows])
    names = {t["id"]: t["name"] for t in codebook} | {OTHER: OTHER, UNASSIGNED: UNASSIGNED}
    table["llm_topic_name"] = table["llm_topic"].map(names)
    table["llm_is_job_shift"] = ~table["llm_topic"].isin([OTHER, UNASSIGNED])
    table = corpus[["comment_id", "video_id", "comment_type", "published_at", "published_month_utc",
                    "text_model", "parent_text_model"]].merge(
        table, on="comment_id", validate="one_to_one")
    table.to_parquet(args.output / f"{stem}.parquet", index=False)
    table.to_csv(args.output / f"{stem}.csv", index=False, encoding="utf-8-sig")
    save_usage(args, stem, caller, {"batches": len(batches), "comments": len(table), "model": args.assign_model,
                                    "prompt_sha256": sha256_text(system),
                                    "codebook_sha256": sha256_text(json.dumps(codebook, ensure_ascii=False)),
                                    "unassigned": int(table["llm_topic"].eq(UNASSIGNED).sum())})
    print(table["llm_topic_name"].value_counts().head(12).to_string())
    print(f"Assign selesai: {len(table):,} komentar; UNASSIGNED {int(table['llm_topic'].eq(UNASSIGNED).sum())}; "
          f"panggilan baru {caller.usage['calls']}, dari cache {caller.usage['cached']}. Hasil: {stem}")


# ------------------------------------------------------------------- compare
def stage_compare(args):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    llm = pd.read_parquet(args.assignments or args.output / f"assignments_{args.variant}.parquet")
    bertopic = pd.read_parquet(args.bertopic / "doc_topics.parquet")[["comment_id", "topic"]]
    out = args.output / f"compare_{args.bertopic.name}"
    out.mkdir(exist_ok=True)
    merged = llm.merge(bertopic, on="comment_id", how="inner").rename(columns={"topic": "bertopic_topic"})
    usable = merged[~merged["llm_topic"].isin([UNASSIGNED]) & merged["bertopic_topic"].ne(-1)]
    report = {
        "bertopic_run": str(args.bertopic),
        "comments_compared": len(merged), "excluding_unassigned_and_bertopic_outliers": len(usable),
        "nmi": round(float(normalized_mutual_info_score(usable["llm_topic"], usable["bertopic_topic"])), 4),
        "ari": round(float(adjusted_rand_score(usable["llm_topic"], usable["bertopic_topic"])), 4),
        "llm_share_job_shift_topic": round(float(merged["llm_is_job_shift"].mean()), 4),
        "llm_share_other": round(float(merged["llm_topic"].eq(OTHER).mean()), 4),
        "bertopic_outlier_share": round(float(merged["bertopic_topic"].eq(-1).mean()), 4),
    }
    table = pd.crosstab(merged["bertopic_topic"], merged["llm_topic_name"])
    table.to_csv(out / "compare_bertopic_by_llm_topic.csv")
    purity = (table.max(axis=1) / table.sum(axis=1)).rename("dominant_llm_share")
    dominant = table.idxmax(axis=1).rename("dominant_llm_topic")
    pd.concat([table.sum(axis=1).rename("size"), dominant, purity.round(3)], axis=1).sort_values(
        "size", ascending=False).to_csv(out / "compare_bertopic_topic_summary.csv")
    month = pd.crosstab(merged["published_month_utc"], merged["llm_topic_name"])
    month.to_csv(args.output / "llm_topic_counts_by_month.csv")
    (out / "compare_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def dry_run_report(jobs, stage):
    chars = sum(len(job[1]) + len(job[2]) for job in jobs)
    print(f"[dry-run {stage}] panggilan: {len(jobs)}; perkiraan token input: {chars // 4:,} (kasar, 4 karakter per token). "
          "Tidak ada panggilan API yang dibuat.")


def main():
    parser = argparse.ArgumentParser(description="Pemodelan topik via LLM API.")
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "discover", "consolidate", "assign", "compare"],
                        help="Tahap yang dijalankan (bawaan: all).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder keluaran skrip 06.")
    parser.add_argument("--validation", type=Path, help="Laporan skrip 07 (bawaan <input>/hasil_validasi_tk3.json).")
    parser.add_argument("--require-manual-audit", action="store_true",
                        help="Gagal jika laporan 07 belum mencatat anotasi manual.")
    parser.add_argument("--output", type=Path, default=PROCESSED / "llm_tk3",
                        help="Nama dasar folder run; penanda waktu UTC ditambahkan untuk run baru.")
    parser.add_argument("--run", type=Path, help="Lanjutkan run tertentu (folder yang sudah ada).")
    parser.add_argument("--reuse-cache", type=Path, help="Run baru yang memakai ulang calls_*.jsonl dari folder ini.")
    parser.add_argument("--discover-model", default="gpt-5.6-terra")
    parser.add_argument("--consolidate-model", default="gpt-5.6-terra")
    parser.add_argument("--assign-model", default="gpt-5.6-luna")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                        help="Untuk model reasoning; diabaikan otomatis jika model tidak mendukung.")
    parser.add_argument("--discover-sample", type=int, default=600, help="Jumlah komentar untuk tahap discover.")
    parser.add_argument("--discover-chunk", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--sample", type=int, default=0, help="Untuk assign: hanya N komentar acak (uji prompt murah).")
    parser.add_argument("--variant", choices=VARIANTS, default="definitions")
    parser.add_argument("--codebook", type=Path)
    parser.add_argument("--bertopic", type=Path, default=PROCESSED / "bertopic_tk3",
                        help="Run skrip 08 (folder, atau nama dasar -> run terbaru).")
    parser.add_argument("--assignments", type=Path, help="Untuk compare: file assignments tertentu.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--keep-ids", type=Path, help="CSV dengan kolom comment_id; hanya komentar ini yang dipakai.")
    args = parser.parse_args()
    for name in ("input", "validation", "codebook", "assignments", "keep_ids", "run", "reuse_cache"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    if args.stage == "all" and args.dry_run:
        parser.error("--dry-run tidak bisa dipakai dengan 'all' (tahap berikutnya butuh hasil tahap sebelumnya); jalankan per tahap")
    if args.run and args.reuse_cache:
        parser.error("pilih salah satu: --run (lanjutkan run) atau --reuse-cache (run baru)")
    stages = {"discover": stage_discover, "consolidate": stage_consolidate,
              "assign": stage_assign, "compare": stage_compare}
    name = args.stage
    try:
        # run BERTopic pembanding
        try:
            args.bertopic = latest_run(args.bertopic, "SUCCESS")
        except ValueError:
            if args.stage == "compare":
                raise
            args.bertopic = None
        order = [args.stage] if args.stage != "all" else ["discover", "consolidate", "assign"] + (["compare"] if args.bertopic else [])
        # folder run: baru untuk all/discover, selain itu run terbaru yang punya hasil tahap sebelumnya
        if args.run:
            if not args.run.is_dir():
                raise ValueError(f"Folder run tidak ditemukan: {args.run}")
            args.output = args.run
        elif args.stage in ("all", "discover"):
            args.output = args.output.resolve() if args.dry_run else versioned_output(args.output)
            if args.reuse_cache and not args.dry_run:
                import shutil
                copied = [shutil.copy2(f, args.output / f.name) for f in sorted(args.reuse_cache.glob("calls_*.jsonl"))]
                print(f"Cache dipakai ulang dari {args.reuse_cache}: {len(copied)} file")
        else:
            needs = {"consolidate": "discover_proposals.json", "assign": "codebook.json",
                     "compare": f"assignments_{args.variant}.parquet"}[args.stage]
            args.output = latest_run(args.output, needs)
        print(f"Folder run: {args.output}")
        if args.stage == "all" and not args.bertopic:
            print("Run BERTopic (SUCCESS) tidak ditemukan; tahap compare dilewati.")
        for name in order:
            print(f"== tahap {name}")
            stages[name](args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Tahap {name} gagal: {error}\n")


if __name__ == "__main__":
    main()
