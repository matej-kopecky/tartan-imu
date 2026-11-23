"""Dump every discussion topic of the competition (post + all comments) to docs/discussions/.

The `kaggle competitions topics show` CLI drops the opening post in JSON mode and truncates
comments in table mode, so this calls the same SDK client directly.

Run with the Python that ships the kaggle CLI (it has the SDK):
    ~/.local/share/uv/tools/kaggle/bin/python scripts/fetch_discussions.py
"""

import html
import re
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "tartan-imu-challenge-iros2026"
OUT = Path(__file__).resolve().parent.parent / "docs" / "discussions"


def html_to_md(s: str) -> str:
    s = s or ""
    s = re.sub(
        r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>",
        lambda m: "\n```\n" + m.group(1) + "\n```\n",
        s,
        flags=re.DOTALL,
    )
    s = re.sub(r"<code[^>]*>(.*?)</code>", r"`\1`", s, flags=re.DOTALL)
    s = re.sub(r'<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>', r"[\2](\1)", s, flags=re.DOTALL)
    s = re.sub(r'<img [^>]*src="([^"]+)"[^>]*>', r"![](\1)", s)
    s = re.sub(r"<h([1-6])[^>]*>", lambda m: "\n" + "#" * int(m.group(1)) + " ", s)
    s = re.sub(r"</h[1-6]>", "\n", s)
    s = re.sub(r"<(strong|b)>(.*?)</\1>", r"**\2**", s, flags=re.DOTALL)
    s = re.sub(r"<li[^>]*>", "\n- ", s)
    s = re.sub(r"<br\s*/?>", "\n", s)
    s = re.sub(r"</(p|div|tr|ul|ol|table|blockquote)>", "\n\n", s)
    s = re.sub(r"</t[dh]>", " | ", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]


def render_comments(comments, depth=0):
    lines = []
    for c in comments or []:
        hdr = f"{'#' * min(3 + depth, 6)} {c.author_name or '?'} — {c.post_date} (+{c.votes})"
        lines += [hdr, "", html_to_md(c.content), ""]
        lines += render_comments(getattr(c, "replies", None), depth + 1)
    return lines


def main():
    api = KaggleApi()
    api.authenticate()
    OUT.mkdir(parents=True, exist_ok=True)
    topics, page = [], 1
    while True:
        batch = api.competition_list_topics(COMPETITION, page=page).topics or []
        if not batch:
            break
        topics += batch
        page += 1
    if not topics:
        sys.exit("no topics returned")
    index = [
        "# Discussion topics",
        "",
        f"Fetched with `scripts/fetch_discussions.py` from {COMPETITION}.",
        "",
    ]
    for t in sorted(topics, key=lambda t: str(t.post_date)):
        topic, comments, _ = api.forums_topic_show(t.id)
        name = f"{t.id}-{slug(topic.title)}.md"
        body = [
            f"# {topic.title}",
            "",
            f"- Author: {topic.author_name or '(host)'}",
            f"- Posted: {topic.post_date}  votes: {topic.votes}  comments: {topic.comment_count}",
            f"- URL: https://www.kaggle.com/competitions/{COMPETITION}/discussion/{t.id}",
            "",
            html_to_md(topic.content),
            "",
            "## Comments",
            "",
            *render_comments(comments),
        ]
        (OUT / name).write_text("\n".join(body) + "\n")
        index.append(
            f"- {str(topic.post_date)[:10]} [{topic.title}]({name}) — {topic.author_name or 'host'}, {topic.comment_count} comments"
        )
        print(name)
    (OUT / "README.md").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
