"""讀 BibTeX，產生作者年份引用與文末書目。"""
import html
import re

from pybtex.database import parse_file


def clean(s):
    s = re.sub(r"\\['`^\"~=.uvHcdb]\s*\{?\\?([A-Za-z])\}?", r"\1", s) if "\\" in s else s
    return re.sub(r"[{}]", "", s).replace("--", "–").replace("\\&", "&").replace("~", " ")


ACC = {r"\'a": "á", r"\'e": "é", r"\'i": "í", r"\'o": "ó", r"\'u": "ú", r"\"o": "ö", r"\"u": "ü",
       r"\"a": "ä", r"\~n": "ñ", r"\`e": "è", r"\v{c}": "č", r"\v{s}": "š", r"\o": "ø", r"\ss": "ß"}


def uni(s):
    s = re.sub(r"\{(\\['\"~`])\{?\\?([a-zA-Z])\}?\}", r"\1\2", s)
    s = re.sub(r"(\\['\"~`])\{\\?([a-zA-Z])\}", r"\1\2", s)
    for k, v in ACC.items():
        s = s.replace(k, v)
    return clean(s)


class Bibliography:
    def __init__(self, *files):
        self.db = {}
        for f in files:
            if f.exists():
                for k, e in parse_file(str(f)).entries.items():
                    self.db[k] = e

    def __contains__(self, k):
        return k in self.db

    def _people(self, k):
        e = self.db[k]
        return e.persons.get("author") or e.persons.get("editor") or []

    def _last(self, p):
        return uni(" ".join(p.prelast_names + p.last_names))

    def author(self, k):
        ps = self._people(k)
        if not ps:
            return html.escape(uni(self.db[k].fields.get("title", k)))
        names = [self._last(p) for p in ps]
        if len(names) == 1:
            return names[0]
        if len(names) == 2:
            return f"{names[0]} & {names[1]}"
        return f"{names[0]} et al."

    def year(self, k):
        return self.db[k].fields.get("year", "n.d.")

    def entry(self, k):
        f = {a.lower(): uni(b) for a, b in self.db[k].fields.items()}
        ps = [f"{self._last(p)}, {' '.join(x[0] + '.' for x in map(uni, p.first_names + p.middle_names) if x)}".rstrip(", ")
              for p in self._people(k)]
        if len(ps) > 8:
            ps = ps[:7] + ["…", ps[-1]]
        who = ", ".join(ps)
        venue = f.get("journal") or f.get("booktitle") or f.get("publisher") or f.get("school") or f.get("howpublished") or ""
        vol = f.get("volume", "") + (f"({f['number']})" if f.get("number") else "")
        tail = ", ".join(x for x in (f"<i>{html.escape(venue)}</i>" if venue else "", vol, f.get("pages", "")) if x)
        url = f"https://doi.org/{f['doi']}" if f.get("doi") else f.get("url", "")
        t = html.escape(f.get("title", ""))
        t = f'<a href="{html.escape(url)}">{t}</a>' if url else t
        note = f"　{html.escape(f['note'])}" if f.get("note") else ""
        return f"{html.escape(who)} ({self.year(k)}). {t}. {tail}.{note}"
