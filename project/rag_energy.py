"""Accuracy versus energy in retrieval-augmented question answering (ID2223 final project, Group 11, Rui Zhang).

One call of this script evaluates ONE reader model on the whole configuration grid and writes one JSON file:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
        python rag_energy.py --model Qwen/Qwen2.5-3B-Instruct-AWQ --label 3B-AWQ --out results/3B-AWQ.json

Grid (per reader): closed book, dense RAG with k = 1, 3, 5, 10 on SQuAD and HotpotQA, and an iterative
retriever on HotpotQA. Every configuration runs in three modes:
  * batch    all evaluation questions in one batched call to the reader (offline throughput setting)
  * batch50  the first 50 questions, batched
  * seq50    the same 50 questions one at a time (one request in flight, as in an interactive service)
Each configuration is repeated --repeats times. The repetitions are interleaved over the grid, in a different
order each time, so slow drifts (GPU temperature, clocks) are spread over all configurations.

Energy is read from NVML's cumulative energy counter of the GPU given by --gpu-index, before and after each run,
and covers the whole answer step (query embedding, vector search and LLM). Only the GPU is measured. The script
must run with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES equal to --gpu-index, so that the models and
the counter refer to the same GPU; the other GPUs' counters are stored as a check.

The data loading, prompts and answer metrics follow the Lab 2 starter notebook; the sentence chunker, the dense
retriever and the iterative retriever are my Lab 2 implementations (the iterative one now uses dense retrieval in
every round).
"""
import argparse
import collections
import ctypes
import json
import os
import platform
import random
import re
import string
import sys
import time
from dataclasses import dataclass

import numpy as np

if sys.platform == "win32":
    # On my Windows laptop, chromadb's native code crashes in collection.add() when torch is loaded and pandas
    # is not loaded before it (DLL load order). Loading pandas first avoids it; Linux (Kaggle) does not need this.
    import pandas  # noqa: F401

SEED = 42
MAX_CONTEXT_CHARS = 16000      # retrieved context is truncated to this many characters (~4k tokens), as in Lab 2
CHUNKING = {"squad": "sent3_ov1", "hotpot": "paragraph"}   # chosen in Lab 2 (best recall per dataset)


# ----------------------------------------------------------------------------------------------------------------
# GPU energy (NVML)
# ----------------------------------------------------------------------------------------------------------------
class NVML:
    """Reads the cumulative energy counter, power, temperature and SM clock of every GPU through NVML."""

    def __init__(self):
        self.lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        self._ok(self.lib.nvmlInit_v2(), "nvmlInit")
        n = ctypes.c_uint()
        self._ok(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)), "nvmlDeviceGetCount")
        self.handles = []
        for i in range(n.value):
            h = ctypes.c_void_p()
            self._ok(self.lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)), "nvmlDeviceGetHandleByIndex")
            self.handles.append(h)

    @staticmethod
    def _ok(rc, what):
        if rc != 0:
            raise RuntimeError(f"{what} failed with NVML return code {rc}")

    def energy_j(self):
        """Energy used by each GPU since the driver was loaded, in joules."""
        out = []
        for h in self.handles:
            e = ctypes.c_ulonglong()
            self._ok(self.lib.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(e)), "energy counter")
            out.append(e.value / 1000.0)          # millijoules -> joules
        return out

    def _uint(self, fn, i, *args):
        v = ctypes.c_uint()
        return v.value if fn(self.handles[i], *args, ctypes.byref(v)) == 0 else None

    def power_w(self, i):
        mw = self._uint(self.lib.nvmlDeviceGetPowerUsage, i)
        return None if mw is None else mw / 1000.0

    def power_limit_w(self, i):
        mw = self._uint(self.lib.nvmlDeviceGetEnforcedPowerLimit, i)
        return None if mw is None else mw / 1000.0

    def temperature_c(self, i):
        return self._uint(self.lib.nvmlDeviceGetTemperature, i, 0)       # 0 = NVML_TEMPERATURE_GPU

    def sm_clock_mhz(self, i):
        return self._uint(self.lib.nvmlDeviceGetClockInfo, i, 1)         # 1 = NVML_CLOCK_SM

    def name(self, i):
        buf = ctypes.create_string_buffer(96)
        self.lib.nvmlDeviceGetName(self.handles[i], buf, 96)
        return buf.value.decode()


def idle_power(nvml, gpu, seconds):
    """Mean power of every GPU over `seconds` of doing nothing (models loaded), from the energy counters."""
    e0, t0 = nvml.energy_j(), time.perf_counter()
    time.sleep(seconds)
    e1, dt = nvml.energy_j(), time.perf_counter() - t0
    return dict(seconds=round(dt, 2), watts=[round((b - a) / dt, 2) for a, b in zip(e0, e1)],
                temp_c=nvml.temperature_c(gpu))


# ----------------------------------------------------------------------------------------------------------------
# Data (as in the Lab 2 starter notebook: same sampling, so the same questions as in Lab 2)
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


@dataclass
class Question:
    qid: str
    question: str
    answers: list      # acceptable answer strings
    gold: list         # evidence groups: [[(doc_id, start, end), ...alternatives], ...]
    dataset: str
    qtype: str = ""


WHOLE_DOC = 10 ** 9    # 'end' offset meaning "until the end of the document"


def load_squad(n_questions, seed=SEED):
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="validation")
    articles = collections.OrderedDict()
    for title, ctx in zip(ds["title"], ds["context"]):
        paras = articles.setdefault(title, [])
        if not paras or paras[-1] != ctx:
            if ctx not in paras:
                paras.append(ctx)
    docs, para_pos = [], {}
    for i, (title, paras) in enumerate(articles.items()):
        doc_id, text = f"squad-{i}", ""
        for p in paras:
            if text:
                text += "\n\n"
            para_pos[p] = (doc_id, len(text))
            text += p
        docs.append(Doc(doc_id, title.replace("_", " "), text))
    questions = []
    for i in random.Random(seed).sample(range(len(ds)), n_questions):
        ex = ds[i]
        doc_id, off = para_pos[ex["context"]]
        spans = sorted({(doc_id, off + s, off + s + len(a))
                        for s, a in zip(ex["answers"]["answer_start"], ex["answers"]["text"])})
        questions.append(Question(ex["id"], ex["question"], list(dict.fromkeys(ex["answers"]["text"])),
                                  gold=[spans], dataset="squad"))
    return docs, questions


def load_hotpot(n_pool, n_questions, seed=SEED):
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    docs, title2id, questions = [], {}, []
    for j, i in enumerate(random.Random(seed).sample(range(len(ds)), n_pool)):
        ex = ds[i]
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if title not in title2id:
                title2id[title] = f"hotpot-{len(docs)}"
                docs.append(Doc(title2id[title], title, "".join(sents).strip()))
        if j < n_questions:
            gold_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
            spans = [(title2id[t], 0, WHOLE_DOC) for t in gold_titles]
            questions.append(Question(ex["id"], ex["question"], [ex["answer"]], gold=[[s] for s in spans],
                                      dataset="hotpot", qtype=ex["type"]))
    return docs, questions


# ----------------------------------------------------------------------------------------------------------------
# Chunking, embedding, index, dense retrieval
# ----------------------------------------------------------------------------------------------------------------
def chunk_paragraphs(text):
    """One chunk per paragraph (paragraphs are separated by blank lines)."""
    spans, start = [], 0
    for m in re.finditer(r"\n\s*\n", text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def sentence_spans(text):
    spans, start = [], 0
    for m in _SENT_BOUNDARY.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk_sentences(text, n_sentences=3, overlap=1):
    """Groups of `n_sentences` sentences; consecutive chunks share `overlap` sentences."""
    sents = sentence_spans(text)
    step, spans = n_sentences - overlap, []
    for i in range(0, len(sents), step):
        group = sents[i:i + n_sentences]
        spans.append((group[0][0], group[-1][1]))
        if i + n_sentences >= len(sents):
            break
    return spans


CHUNKERS = {"paragraph": chunk_paragraphs, "sent3_ov1": lambda t: chunk_sentences(t, 3, 1)}


class Embedder:
    QUERY_PREFIX = {"intfloat/e5-small-v2": "query: "}
    DOC_PREFIX = {"intfloat/e5-small-v2": "passage: "}

    def __init__(self, name, device):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.model = SentenceTransformer(name, device=device)

    def _encode(self, texts, prefix):
        return self.model.encode([prefix + t for t in texts], batch_size=128, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def embed_docs(self, texts):
        return self._encode(texts, self.DOC_PREFIX.get(self.name, ""))

    def embed_queries(self, texts):
        return self._encode(texts, self.QUERY_PREFIX.get(self.name, ""))


@dataclass
class Index:
    collection: object
    chunks: list
    by_id: dict
    embedder: Embedder


def build_index(client, name, docs, chunker, embedder):
    """Chunk `docs`, embed 'title + chunk' and store the vectors in an in-memory Chroma collection (cosine)."""
    chunks = []
    for d in docs:
        for i, (s, e) in enumerate(chunker(d.text)):
            chunks.append(dict(id=f"{d.doc_id}::{i}", doc_id=d.doc_id, title=d.title, start=s, end=e,
                               text=d.text[s:e]))
    emb = embedder.embed_docs([f"{c['title']}\n{c['text']}" for c in chunks])
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    for i in range(0, len(chunks), 5000):
        part = chunks[i:i + 5000]
        col.add(ids=[c["id"] for c in part], embeddings=emb[i:i + 5000],
                metadatas=[dict(doc_id=c["doc_id"]) for c in part])
    return Index(col, chunks, {c["id"]: c for c in chunks}, embedder)


def dense_retrieve(index, queries, k):
    """Top-k chunks (best first) for each query string."""
    if not queries:
        return []
    res = index.collection.query(query_embeddings=index.embedder.embed_queries(list(queries)),
                                 n_results=min(k, len(index.chunks)), include=["distances"])
    return [[index.by_id[i] for i in ids] for ids in res["ids"]]


def span_hit(chunk, span):
    doc_id, s, e = span
    return chunk["doc_id"] == doc_id and chunk["start"] < e and chunk["end"] > s


def groups_hit(q, chunks):
    return [any(span_hit(c, sp) for c in chunks for sp in group) for group in q.gold]


# ----------------------------------------------------------------------------------------------------------------
# Reader (vLLM on the T4; plain transformers only for local smoke tests)
# ----------------------------------------------------------------------------------------------------------------
class Reader:
    def __init__(self, model, backend, max_model_len, gpu_memory_utilization, device):
        self.backend, self.tokens = backend, collections.Counter()
        self.quantization = None
        if backend == "vllm":
            os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
            from vllm import LLM, SamplingParams
            self._sp = SamplingParams
            # Prefix caching is switched off: with it, the repetitions of a run (and batch50 after batch) would
            # reuse the KV cache of identical prompts and look cheaper than the first run.
            self.llm = LLM(model=model, dtype="half", max_model_len=max_model_len, seed=SEED,
                           gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=False)
            try:
                self.quantization = self.llm.llm_engine.model_config.quantization
            except AttributeError:
                self.quantization = "unknown"
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(
                model, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    def chat(self, prompts, system=None, max_tokens=32):
        """Greedy chat completion, one user message per prompt -> list of response strings."""
        if not prompts:
            return []
        convs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
                 for p in prompts]
        if self.backend == "vllm":
            outs = self.llm.chat(convs, self._sp(max_tokens=max_tokens, temperature=0.0, seed=SEED), use_tqdm=False)
            self.tokens["prompt"] += sum(len(o.prompt_token_ids) for o in outs)
            self.tokens["completion"] += sum(len(o.outputs[0].token_ids) for o in outs)
            return [o.outputs[0].text.strip() for o in outs]
        return [t.strip() for t in self._hf_chat(convs, max_tokens)]

    def _hf_chat(self, convs, max_tokens, batch_size=8):
        import torch
        pad = self.tok.pad_token_id or self.tok.eos_token_id
        outs = []
        for i in range(0, len(convs), batch_size):
            texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                     for c in convs[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                                          top_p=None, top_k=None, pad_token_id=pad)
            new = gen[:, enc["input_ids"].shape[1]:]
            self.tokens["prompt"] += int(enc["attention_mask"].sum())
            self.tokens["completion"] += int((new != pad).sum())
            outs += self.tok.batch_decode(new, skip_special_tokens=True)
        return outs


# ----------------------------------------------------------------------------------------------------------------
# Prompts and answer metrics (from the Lab 2 starter notebook)
# ----------------------------------------------------------------------------------------------------------------
SYSTEM_QA = ("You are a question answering system. Reply with the answer only: a short phrase (usually 1-5 words), "
             "no full sentence and no explanation.")
TRUNCATIONS = collections.Counter()


def format_context(chunks, max_chars=MAX_CONTEXT_CHARS):
    parts, total = [], 0
    for i, c in enumerate(chunks, 1):
        block = f"[{i}] {c['title']}\n{c['text']}"
        if total + len(block) > max_chars:
            TRUNCATIONS["contexts"] += 1
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts) if parts else "(no passages)"


def prompt_closed_book(question):
    return f"Question: {question}\nAnswer:"


def prompt_rag(question, chunks):
    return (f"Answer the question using the context passages below. If they are insufficient, give your best guess."
            f"\n\nContext:\n{format_context(chunks)}\n\nQuestion: {question}\nAnswer:")


FIRST_QUERY_PROMPT = """Question: {question}

Answering this question may require several facts from Wikipedia. Write a search query to find the FIRST fact you need.
Output only the query."""

HOP_PROMPT = """You are answering a multi-hop question step by step with a search engine.

Question: {question}

Notes so far:
{notes}

Newly retrieved passages:
{passages}

1. Update the notes: add the facts from the passages that help answer the question (be brief, keep earlier useful notes).
2. Write the next search query, for the information that is still missing.

Respond exactly in this format:
NOTES: <updated notes>
NEXT QUERY: <search query>"""

FINAL_PROMPT = """Answer the question using the notes and passages.

Question: {question}

Notes:
{notes}

Passages:
{passages}

Answer (short phrase only):"""


def clean_answer(text):
    lines = [l for l in text.strip().split("\n") if l.strip()]
    text = lines[0] if lines else ""
    text = re.sub(r"^\s*(final answer|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip().strip("*").strip().rstrip(".").strip()


def clean_line(text):
    line = next((l for l in text.strip().split("\n") if l.strip()), "")
    line = re.sub(r"^\s*(search query|query)\s*:\s*", "", line, flags=re.I)
    return line.strip().strip('"').strip()


def parse_fields(text, fields):
    pattern = r"(?im)^[\s*#]*(" + "|".join(re.escape(f) for f in fields) + r")[\s*]*:\s*"
    parts = re.split(pattern, text)
    return {parts[i].upper(): parts[i + 1].strip().strip("*").strip() for i in range(1, len(parts) - 1, 2)}


def add_unique(ctx, new):
    seen = {(c["doc_id"], c["start"], c["end"]) for c in ctx}
    for c in new:
        if (c["doc_id"], c["start"], c["end"]) not in seen:
            ctx.append(c)
            seen.add((c["doc_id"], c["start"], c["end"]))


def normalize_answer(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def exact_match(pred, golds):
    return float(any(normalize_answer(pred) == normalize_answer(g) for g in golds))


def f1_score(pred, golds):
    def f1(p, g):
        p, g = normalize_answer(p).split(), normalize_answer(g).split()
        common = sum((collections.Counter(p) & collections.Counter(g)).values())
        if common == 0:
            return 0.0
        prec, rec = common / len(p), common / len(g)
        return 2 * prec * rec / (prec + rec)
    return max(f1(pred, g) for g in golds)


def lenient_match(pred, golds):
    p = f" {normalize_answer(pred)} "
    return float(any(normalize_answer(g) and f" {normalize_answer(g)} " in p for g in golds))


# ----------------------------------------------------------------------------------------------------------------
# Systems: answer_fn(list[Question]) -> (predictions, contexts)
# ----------------------------------------------------------------------------------------------------------------
def closed_book_system(reader):
    def answer_fn(qs):
        preds = reader.chat([prompt_closed_book(q.question) for q in qs], system=SYSTEM_QA, max_tokens=32)
        return [clean_answer(p) for p in preds], [[] for _ in qs]
    return answer_fn


def rag_system(reader, index, k):
    def answer_fn(qs):
        ctxs = dense_retrieve(index, [q.question for q in qs], k)
        preds = reader.chat([prompt_rag(q.question, c) for q, c in zip(qs, ctxs)], system=SYSTEM_QA, max_tokens=32)
        return [clean_answer(p) for p in preds], ctxs
    return answer_fn


def iterative_system(reader, index, k, n_rounds):
    """Lab 2's multi-hop loop: first query -> retrieve -> (notes + next query -> retrieve) x (n_rounds - 1) -> answer.
    Every LLM step is one batched call over all questions; every round uses dense retrieval."""
    def answer_fn(qs):
        notes, ctx = ["(none yet)"] * len(qs), [[] for _ in qs]
        first = reader.chat([FIRST_QUERY_PROMPT.format(question=q.question) for q in qs], max_tokens=48)
        queries = [clean_line(o) or q.question for o, q in zip(first, qs)]
        for rnd in range(1, n_rounds + 1):
            new = dense_retrieve(index, queries, k)
            for i in range(len(qs)):
                add_unique(ctx[i], new[i])
            if rnd == n_rounds:
                break
            outs = reader.chat([HOP_PROMPT.format(question=q.question, notes=notes[i], passages=format_context(new[i]))
                                for i, q in enumerate(qs)], max_tokens=256)
            for i, (q, o) in enumerate(zip(qs, outs)):
                f = parse_fields(o, ["NOTES", "NEXT QUERY"])
                notes[i] = f.get("NOTES") or notes[i]
                queries[i] = clean_line(f.get("NEXT QUERY", "")) or q.question
        preds = reader.chat([FINAL_PROMPT.format(question=q.question, notes=notes[i], passages=format_context(ctx[i]))
                             for i, q in enumerate(qs)], system=SYSTEM_QA, max_tokens=32)
        return [clean_answer(p) for p in preds], ctx
    return answer_fn


# ----------------------------------------------------------------------------------------------------------------
# One measured run
# ----------------------------------------------------------------------------------------------------------------
def measured_run(answer_fn, qs, sequential, reader, nvml, gpu, sync, min_seconds):
    """Answer `qs` (batched, or one question at a time) and return quality, tokens, time and GPU energy.
    A run shorter than `min_seconds` is repeated until that time is reached (the same work each pass, since prefix
    caching is off) and time, energy and tokens are divided by the number of passes: the energy counter updates
    only every few tens of milliseconds and the GPU needs some time to reach its working clock, so a single run
    of a fraction of a second gives noisy energy readings. Quality is computed from the first pass."""
    latencies = []

    def work():
        if not sequential:
            return answer_fn(qs)[:2]
        preds, ctxs = [], []
        for q in qs:
            t = time.perf_counter()
            p, c = answer_fn([q])[:2]
            latencies.append(1000 * (time.perf_counter() - t))
            preds += p
            ctxs += c
        return preds, ctxs

    sync()
    tok0, trunc0 = reader.tokens.copy(), TRUNCATIONS["contexts"]
    temp0, clock0 = nvml.temperature_c(gpu), nvml.sm_clock_mhz(gpu)
    e0, t0 = nvml.energy_j(), time.perf_counter()
    preds, ctxs = work()
    passes = 1
    sync()
    while time.perf_counter() - t0 < min_seconds:
        work()
        passes += 1
        sync()
    seconds, e1 = (time.perf_counter() - t0) / passes, nvml.energy_j()

    rows = []
    for q, p, c in zip(qs, preds, ctxs):
        g = groups_hit(q, c)
        rows.append(dict(em=exact_match(p, q.answers), f1=f1_score(p, q.answers), acc=lenient_match(p, q.answers),
                         ret_recall=float(np.mean(g)) if c else np.nan, ret_all=float(all(g)) if c else np.nan,
                         n_ctx=len(c), ctx_chars=sum(len(x["text"]) for x in c)))
    mean = {key: (float(np.nanmean([r[key] for r in rows])) if any(r[key] == r[key] for r in rows) else None)
            for key in rows[0]}
    energy = [(b - a) / passes for a, b in zip(e0, e1)]
    out = dict(n=len(qs), passes=passes, seconds=seconds, energy_j=energy[gpu], energy_all_gpus_j=energy,
               prompt_tokens=(reader.tokens["prompt"] - tok0["prompt"]) / passes,
               completion_tokens=(reader.tokens["completion"] - tok0["completion"]) / passes,
               truncated_contexts=(TRUNCATIONS["contexts"] - trunc0) / passes,
               temp_start_c=temp0, temp_end_c=nvml.temperature_c(gpu),
               sm_clock_start_mhz=clock0, sm_clock_end_mhz=nvml.sm_clock_mhz(gpu),
               preds={q.qid: p for q, p in zip(qs, preds)}, **mean)
    if latencies:
        out.update(latency_p50_ms=float(np.median(latencies)), latency_p95_ms=float(np.percentile(latencies, 95)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face name or local folder of the reader")
    ap.add_argument("--label", default=None, help="short name of the reader in the results, e.g. 3B-AWQ")
    ap.add_argument("--out", required=True, help="JSON file; existing runs in it are kept and skipped")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--embedder", default="intfloat/e5-small-v2")
    ap.add_argument("--gpu-index", type=int, default=0, help="NVML index of the GPU that runs the models")
    ap.add_argument("--n-squad", type=int, default=300)
    ap.add_argument("--n-hotpot", type=int, default=200)
    ap.add_argument("--n-hotpot-pool", type=int, default=500, help="questions whose paragraphs form the corpus")
    ap.add_argument("--n-sequential", type=int, default=50)
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--iter-k", type=int, default=3)
    ap.add_argument("--iter-rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle-seconds", type=float, default=30)
    ap.add_argument("--min-seconds", type=float, default=5, help="shorter runs are repeated until this time")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    args = ap.parse_args(argv)

    import torch
    label = args.label or os.path.basename(args.model.rstrip("/\\"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible != str(args.gpu_index):
        sys.exit(f"CUDA_VISIBLE_DEVICES={visible} but --gpu-index {args.gpu_index}: energy would be read from "
                 f"another GPU than the one that runs the models")
    if visible is not None and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        sys.exit("set CUDA_DEVICE_ORDER=PCI_BUS_ID, so that CUDA and NVML number the GPUs in the same order")

    nvml = NVML()
    gpu = args.gpu_index
    results = {"meta": {}, "idle": [], "runs": []}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    done = {(r["dataset"], r["system"], r["k"], r["mode"], r["rep"]) for r in results["runs"]}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        os.replace(tmp, args.out)

    t_start = time.time()
    print(f"[{label}] loading data", flush=True)
    squad_docs, squad_qs = load_squad(args.n_squad)
    hotpot_docs, hotpot_qs = load_hotpot(args.n_hotpot_pool, args.n_hotpot)
    corpora = {"squad": squad_docs, "hotpot": hotpot_docs}
    eval_sets = {"squad": squad_qs, "hotpot": hotpot_qs}

    import chromadb
    client = chromadb.EphemeralClient(settings=chromadb.config.Settings(anonymized_telemetry=False))
    embedder = Embedder(args.embedder, device)
    index = {ds: build_index(client, f"{ds}-{CHUNKING[ds]}", corpora[ds], CHUNKERS[CHUNKING[ds]], embedder)
             for ds in corpora}
    print(f"[{label}] indexes: " + ", ".join(f"{ds} {len(ix.chunks)} chunks" for ds, ix in index.items()), flush=True)

    t0 = time.perf_counter()
    reader = Reader(args.model, args.backend, args.max_model_len, args.gpu_memory_utilization, device)
    load_seconds = time.perf_counter() - t0
    print(f"[{label}] reader loaded in {load_seconds:.0f} s, quantization={reader.quantization}", flush=True)

    ks = [int(x) for x in args.ks.split(",")]
    systems = []    # (dataset, system, k, answer_fn)
    for ds in ("squad", "hotpot"):
        systems.append((ds, "closed_book", 0, closed_book_system(reader)))
        systems += [(ds, "dense", k, rag_system(reader, index[ds], k)) for k in ks]
        if ds == "hotpot":
            systems.append((ds, f"iterative_r{args.iter_rounds}", args.iter_k,
                            iterative_system(reader, index[ds], args.iter_k, args.iter_rounds)))
    n_seq = args.n_sequential
    modes = [("batch", False, None), (f"batch{n_seq}", False, n_seq), (f"seq{n_seq}", True, n_seq)]
    if args.n_sequential >= min(len(q) for q in eval_sets.values()):
        modes = modes[:1] + modes[2:]      # tiny smoke test: batch50 would equal batch

    # Warm-up (not measured): kernels, CUDA graphs, allocator and the embedder see every kind of call once.
    for ds, name, k, fn in systems:
        fn(eval_sets[ds][:4])
        fn(eval_sets[ds][:1])

    results["meta"] = dict(
        label=label, model=args.model, backend=args.backend, quantization=reader.quantization,
        embedder=args.embedder, chunking=CHUNKING, gpu_index=gpu, gpu_name=nvml.name(gpu),
        gpu_power_limit_w=nvml.power_limit_w(gpu), n_gpus=len(nvml.handles),
        cuda_visible_devices=visible, n_questions={ds: len(q) for ds, q in eval_sets.items()},
        n_sequential=args.n_sequential, ks=ks, iter_k=args.iter_k, iter_rounds=args.iter_rounds,
        repeats=args.repeats, min_seconds=args.min_seconds, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, prefix_caching=False, max_context_chars=MAX_CONTEXT_CHARS,
        reader_load_seconds=load_seconds, python=platform.python_version(), torch=torch.__version__,
        versions={m: _version(m) for m in ("vllm", "transformers", "sentence-transformers", "chromadb", "datasets")})
    results["idle"].append(dict(when="start", **idle_power(nvml, gpu, args.idle_seconds)))
    print(f"[{label}] idle power {results['idle'][-1]['watts']} W", flush=True)
    save()

    for rep in range(args.repeats):
        order = list(range(len(systems)))
        random.Random(1000 + rep).shuffle(order)
        for si in order:
            ds, name, k, fn = systems[si]
            for mode, sequential, n in modes:
                key = (ds, name, k, mode, rep)
                if key in done:
                    continue
                qs = eval_sets[ds][:n] if n else eval_sets[ds]
                r = measured_run(fn, qs, sequential, reader, nvml, gpu, sync, args.min_seconds)
                results["runs"].append(dict(label=label, dataset=ds, system=name, k=k, mode=mode, rep=rep, **r))
                done.add(key)
                save()
                print(f"[{label}] rep {rep} {ds:6s} {name:13s} k={k:<2d} {mode:7s} n={r['n']:3d} x{r['passes']} "
                      f"acc={r['acc']:.3f} {r['seconds']:7.1f} s {r['energy_j']:8.1f} J "
                      f"({r['energy_j'] / r['n']:.2f} J/q, other GPUs {[round(x) for i, x in enumerate(r['energy_all_gpus_j']) if i != gpu]} J)",
                      flush=True)

    results["idle"].append(dict(when="end", **idle_power(nvml, gpu, args.idle_seconds)))
    results["meta"]["total_seconds"] = time.time() - t_start
    save()
    print(f"[{label}] done in {(time.time() - t_start) / 60:.1f} min -> {args.out}", flush=True)


def _version(module):
    try:
        from importlib.metadata import version
        return version(module)
    except Exception:
        return None


if __name__ == "__main__":
    main()
