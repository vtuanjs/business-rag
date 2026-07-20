import { useEffect, useRef } from "react";
import { marked } from "marked";
import DOMPurify from "dompurify";
import renderMathInElement from "katex/contrib/auto-render";
import { fetchBlobUrl } from "../../lib/api";

// AI replies come back as Markdown with LaTeX math in either delimiter style:
// $...$ / $$...$$ or \(...\) / \[...\]. Markdown must NOT see that math first —
// marked treats \( and \[ as escaped punctuation and drops the backslashes, and
// it mangles $...$ internals (e.g. x_1 -> <em>). So we pull every math span out
// into a placeholder, run markdown -> sanitize on the rest, then splice the
// (HTML-escaped) math back in and let KaTeX render it.
//
// Order matters: display delimiters ($$, \[) are tried before their inline
// counterparts ($, \() so the greedy pair isn't split by the shorter one.
//
// The inline $...$ alternative follows Pandoc's tex_math_dollars heuristic to
// avoid swallowing bare currency amounts as math: the opening $ must not be
// followed by whitespace, the closing $ must not be preceded by whitespace,
// and the closing $ must not be immediately followed by a digit. That last
// rule is what stops "$10k (purchase) ... -> $2.8k/yr" from being read as one
// math span running from the first $ to the second — without it, the second
// $ (which actually opens its own currency figure) gets mistaken for the
// closing delimiter of the first.
const MATH_SPAN_RE =
  /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$(?!\s)[^$\n]+?(?<!\s)\$(?!\d)/g;

// Private-use codepoints never appear in model output or markdown syntax, so a
// placeholder framed by them survives marked untouched and can't collide with
// real content (a bare number would match real digits in the prose).
const PH_OPEN = String.fromCharCode(0xe000);
const PH_CLOSE = String.fromCharCode(0xe001);
const PLACEHOLDER = (i: number) => `${PH_OPEN}${i}${PH_CLOSE}`;
const PLACEHOLDER_RE = new RegExp(`${PH_OPEN}(\\d+)${PH_CLOSE}`, "g");

// Model replies are chat prose, not authored documents: a single "\n" is
// always an intentional line break (e.g. one citation per line in a Sources
// list), never a soft-wrap to be joined into the next line the way CommonMark
// assumes for prose. Without this, marked collapses every such newline into a
// space and citation lists run together into one paragraph.
marked.setOptions({ breaks: true });

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderContent(text: string): string {
  const math: string[] = [];
  const withoutMath = (text || "").replace(MATH_SPAN_RE, (span) => {
    math.push(span);
    return PLACEHOLDER(math.length - 1);
  });

  const html = DOMPurify.sanitize(marked.parse(withoutMath) as string);
  return html.replace(PLACEHOLDER_RE, (_, i) => escapeHtml(math[Number(i)]));
}

export default function Markdown({ text }: { text: string }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.innerHTML = renderContent(text);
    renderMathInElement(el, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });

    // <img src="/files/..."> can't carry our Bearer auth header, so
    // the raw path 401s — fetch it through the authenticated client and
    // swap in a blob URL instead. Revoke on the next render/unmount.
    const blobUrls: string[] = [];
    for (const img of el.querySelectorAll<HTMLImageElement>('img[src^="/files/"]')) {
      const path = img.getAttribute("src")!;
      fetchBlobUrl(path)
        .then((blobUrl) => {
          blobUrls.push(blobUrl);
          img.src = blobUrl;
        })
        .catch(() => {
          img.alt = `${img.alt || "image"} (failed to load)`;
        });
    }
    return () => blobUrls.forEach((url) => URL.revokeObjectURL(url));
  }, [text]);

  return <div ref={ref} className="markdown-body" />;
}
