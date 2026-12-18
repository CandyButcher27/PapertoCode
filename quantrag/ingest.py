import base64
import io
import json
import re
from pathlib import Path

import faiss
import numpy as np
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel

from quantrag.llm import chat

SECTION_CLASSES = ("ltx_section", "ltx_subsection", "ltx_subsubsection", "ltx_appendix", "ltx_paragraph")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
PARENT_CHARS = 6000
CHILD_CHARS = 1200


def kb_dir(arxiv_id):
    return Path("kb") / arxiv_id


def clean(text):
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()


def element_text(el):
    el = BeautifulSoup(str(el), "lxml")
    for m in el.find_all("math"):
        m.replace_with(f"${m.get('alttext', '')}$")
    for a in el.select("a[download]"):
        a.decompose()
    return clean(el.get_text(" "))


def listing_code(el):
    a = el.select_one("a[download]")
    if a and a.get("href", "").startswith("data:text/plain;base64,"):
        return base64.b64decode(a["href"].split(",", 1)[1]).decode("utf-8", "replace")
    return "\n".join(line.get_text() for line in el.select(".ltx_listingline"))


def block_type(el):
    cls = el.get("class") or []
    if el.name == "div" and "ltx_listing" in cls:
        return "algorithm"
    if el.name == "figure" and ("ltx_float_algorithm" in cls or el.select_one("div.ltx_listing")):
        return "algorithm"
    if el.name == "figure" and "ltx_table" in cls:
        return "table"
    if el.name == "figure":
        return "figure"
    if el.name == "table" and ("ltx_equation" in cls or "ltx_equationgroup" in cls):
        return "equation"
    if el.name == "div" and "ltx_para" in cls:
        return "text"
    return None


def nested_block(el, sec):
    for p in el.parents:
        if p is sec:
            return False
        if block_type(p):
            return True
    return False


def parse_html(html):
    soup = BeautifulSoup(html, "lxml")
    sections, elements = [], []
    for sec in soup.find_all("section", class_=SECTION_CLASSES):
        heading = sec.find(re.compile(r"h[1-6]"))
        parent = sec.find_parent("section", class_=SECTION_CLASSES)
        blocks = []
        for el in sec.find_all(["div", "figure", "table"]):
            if el.find_parent("section", class_=SECTION_CLASSES) is not sec:
                continue
            kind = block_type(el)
            if kind is None or nested_block(el, sec):
                continue
            if kind == "text" and el.select_one("table.ltx_equation, table.ltx_equationgroup"):
                kind = "equation"
            listings = [el] if "ltx_listing" in (el.get("class") or []) else el.select("div.ltx_listing")
            if kind == "algorithm" and listings:
                text = "\n\n".join(listing_code(x) for x in listings)
            else:
                text = element_text(el)
            if not text:
                continue
            eid = el.get("id") or f"{sec.get('id')}.b{len(blocks)}"
            refs = sorted({a["href"].split("#")[-1] for a in el.select("a.ltx_ref[href*='#']")})
            caption = el.find("figcaption")
            elements.append({
                "id": eid, "type": kind, "section": sec.get("id"), "text": text, "links": refs,
                "caption": element_text(caption) if caption else "",
            })
            blocks.append(eid)
        sections.append({
            "id": sec.get("id"), "title": clean(heading.get_text(" ")) if heading else "",
            "parent": parent.get("id") if parent else None, "elements": blocks,
        })
    for s in sections:
        s["children"] = [c["id"] for c in sections if c["parent"] == s["id"]]
        s["links"] = sorted({link for e in elements if e["section"] == s["id"] for link in e["links"]})
    return sections, elements


def parse_pdf(pdf_bytes):
    import pdfplumber

    sections, elements = [], []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            sid = f"P{i + 1}"
            text = clean(page.extract_text() or "")
            elements.append({"id": f"{sid}.b0", "type": "text", "section": sid, "text": text, "links": [], "caption": ""})
            for j, table in enumerate(page.extract_tables()):
                rows = "\n".join(" | ".join(c or "" for c in r) for r in table)
                elements.append({"id": f"{sid}.T{j}", "type": "table", "section": sid, "text": rows, "links": [], "caption": ""})
            sections.append({"id": sid, "title": f"Page {i + 1}", "parent": None, "children": [],
                             "links": [], "elements": [e["id"] for e in elements if e["section"] == sid]})
    return sections, elements


def fetch(arxiv_id):
    r = requests.get(f"https://arxiv.org/html/{arxiv_id}", timeout=120)
    if r.ok and "ltx_document" in r.text:
        return "latexml", parse_html(r.text)
    r = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=120)
    r.raise_for_status()
    return "pdf", parse_pdf(r.content)


class SectionSummary(BaseModel):
    summary: str
    key_terms: list[str]
    implementation_relevance: str


def semantic_map(sections, elements):
    by_id = {e["id"]: e for e in elements}
    prompts = []
    for s in sections:
        body = "\n\n".join(by_id[i]["text"] for i in s["elements"])[:12000]
        prompts.append(
            "Summarize this section of a quantitative finance paper for someone who must implement it. "
            "In implementation_relevance, name the concrete equations, parameters, data, or procedures it defines, "
            f"or say 'none'.\n\nSection {s['id']}: {s['title']}\n\n{body or '(only subsections)'}"
        )
    llm = chat().with_structured_output(SectionSummary)
    results = llm.batch(prompts, config={"max_concurrency": 4})
    return {s["id"]: r.model_dump() for s, r in zip(sections, results)}


def section_path(sections, sid):
    by_id = {s["id"]: s for s in sections}
    path = []
    while sid:
        path.append(by_id[sid]["title"])
        sid = by_id[sid]["parent"]
    return " > ".join(reversed(path))


def split(text, size):
    if len(text) <= size:
        return [text]
    out, cur = [], ""
    for line in text.split("\n"):
        if cur and len(cur) + len(line) > size:
            out.append(cur)
            cur = ""
        cur += line + "\n"
    return out + [cur] if cur else out


def chunk(sections, elements):
    by_id = {e["id"]: e for e in elements}
    parents, children = [], []
    for s in sections:
        path = section_path(sections, s["id"])
        group, size = [], 0
        groups = []
        for eid in s["elements"]:
            n = len(by_id[eid]["text"])
            if group and size + n > PARENT_CHARS:
                groups.append(group)
                group, size = [], 0
            group.append(eid)
            size += n
        if group:
            groups.append(group)
        for g in groups:
            pid = len(parents)
            parents.append({"id": pid, "section": s["id"], "path": path,
                            "text": f"[{path}]\n" + "\n\n".join(f"<{by_id[e]['type']} id={e}>\n{by_id[e]['text']}" for e in g)})
            for eid in g:
                e = by_id[eid]
                for piece in split(e["text"], CHILD_CHARS):
                    children.append({"id": len(children), "parent": pid, "element": eid, "type": e["type"],
                                     "text": f"[{path}] ({e['type']}) {e['caption']}\n{piece}"})
    return parents, children


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, device="cpu")


def build(arxiv_id):
    out = kb_dir(arxiv_id)
    out.mkdir(parents=True, exist_ok=True)
    source, (sections, elements) = fetch(arxiv_id)
    summaries = semantic_map(sections, elements)
    docmap = {
        "arxiv_id": arxiv_id, "source": source,
        "sections": [{k: v for k, v in s.items()} | {"semantic": summaries[s["id"]]} for s in sections],
        "elements": [{k: e[k] for k in ("id", "type", "section", "caption", "links")} for e in elements],
    }
    parents, children = chunk(sections, elements)
    vecs = embedder().encode([c["text"] for c in children], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(np.asarray(vecs, dtype="float32"))
    faiss.write_index(index, str(out / "dense.faiss"))
    (out / "docmap.json").write_text(json.dumps(docmap, indent=1), encoding="utf-8")
    (out / "chunks.json").write_text(json.dumps({"parents": parents, "children": children}), encoding="utf-8")
    (out / "bm25.json").write_text(json.dumps([tokenize(c["text"]) for c in children]), encoding="utf-8")
    meta = {"arxiv_id": arxiv_id, "source": source, "sections": len(sections), "elements": len(elements),
            "parents": len(parents), "children": len(children), "embed_model": EMBED_MODEL}
    (out / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta
