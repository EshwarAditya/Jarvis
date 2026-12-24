import { useState } from "react";

interface MarkdownContentProps {
  content: string;
  role: "user" | "assistant";
}

export function MarkdownContent({ content, role }: MarkdownContentProps) {
  // User messages: plain text with preserved line breaks, no markdown
  if (role === "user") {
    return <span style={{ whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{content}</span>;
  }

  const blocks = splitMarkdown(content);
  return (
    <>
      {blocks.map((block, idx) => {
        if (block.type === "code") {
          return <CodeBlock key={idx} language={block.language} code={block.code} />;
        }
        return <TextBlock key={idx} text={block.text} />;
      })}
    </>
  );
}

interface CodeBlockData {
  type: "code";
  language: string;
  code: string;
}
interface TextBlockData {
  type: "text";
  text: string;
}
type Block = CodeBlockData | TextBlockData;

function splitMarkdown(input: string): Block[] {
  const blocks: Block[] = [];
  // Regex captures language and code content non-greedy
  const fenceRegex = /```(\w*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = fenceRegex.exec(input)) !== null) {
    const before = input.slice(lastIndex, match.index);
    if (before) {
      blocks.push({ type: "text", text: before });
    }
    const lang = (match[1] || "text").toLowerCase();
    const code = match[2].replace(/\n$/, "");
    // Treat ```text as plain markdown wrapper, not a code block — render inner as text
    if (lang === "text" && !code.trim().startsWith("text")) {
      // If this text block actually contains further fences, keep as text for re-split
      // Check if code itself looks like markdown with inner fence; keep as text
      // Heuristic: if code contains "```", treat as text to avoid hiding inner python block
      if (code.includes("```")) {
        blocks.push({ type: "text", text: code });
      } else if (code.trim().length > 0 && code.split("\n").length <= 3 && !code.includes("=") && !code.includes("import") && !code.includes("def ")) {
        // Short plain text intro like "Here is the Python code:" — render as text
        blocks.push({ type: "text", text: code });
      } else {
        blocks.push({ type: "text", text: code });
      }
    } else {
      blocks.push({ type: "code", language: lang === "text" ? "code" : lang, code });
    }
    lastIndex = fenceRegex.lastIndex;
  }

  const after = input.slice(lastIndex);
  if (after) {
    blocks.push({ type: "text", text: after });
  }

  if (blocks.length === 0) {
    blocks.push({ type: "text", text: input });
  }

  // Merge consecutive text blocks and re-split if text still contains fences (nested case)
  const merged: Block[] = [];
  for (const b of blocks) {
    if (b.type === "text" && merged.length > 0 && merged[merged.length - 1].type === "text") {
      (merged[merged.length - 1] as TextBlockData).text += b.text;
    } else {
      merged.push(b);
    }
  }

  // Second pass: if any text block still contains ```, re-split it
  const final: Block[] = [];
  for (const b of merged) {
    if (b.type === "text" && b.text.includes("```")) {
      // Re-run split on this text block's content
      const inner = splitMarkdownInner(b.text);
      final.push(...inner);
    } else {
      final.push(b);
    }
  }
  return final;
}

function splitMarkdownInner(input: string): Block[] {
  const blocks: Block[] = [];
  const fenceRegex = /```(\w*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = fenceRegex.exec(input)) !== null) {
    const before = input.slice(lastIndex, match.index);
    if (before) blocks.push({ type: "text", text: before });
    const lang = (match[1] || "text").toLowerCase();
    const code = match[2].replace(/\n$/, "");
    if (lang === "text") {
      blocks.push({ type: "text", text: code });
    } else {
      blocks.push({ type: "code", language: lang, code });
    }
    lastIndex = fenceRegex.lastIndex;
  }
  const after = input.slice(lastIndex);
  if (after) blocks.push({ type: "text", text: after });
  return blocks;
}

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // fallback
      setCopied(false);
    }
  };

  const langLabel = language === "text" ? "code" : language;

  return (
    <div className="md-code-block">
      <div className="md-code-header">
        <span>{langLabel}</span>
        <button type="button" onClick={handleCopy} aria-label="Copy code">
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

function TextBlock({ text }: { text: string }) {
  // Split into lines and handle basic markdown: headings, lists, blockquote, paragraphs
  const lines = text.split("\n");
  const elements: JSX.Element[] = [];
  let listBuffer: string[] = [];

  const flushList = () => {
    if (listBuffer.length === 0) return;
    elements.push(
      <ul key={`list-${elements.length}`} className="md-list">
        {listBuffer.map((item, i) => (
          <li key={i}>{renderInline(item)}</li>
        ))}
      </ul>
    );
    listBuffer = [];
  };

  lines.forEach((rawLine, lineIdx) => {
    const line = rawLine.trimEnd();

    // Blank line → paragraph break
    if (line.trim() === "") {
      flushList();
      return;
    }

    // Heading
    const headingMatch = line.match(/^(#{1,3})\s+(.*)$/);
    if (headingMatch) {
      flushList();
      const level = headingMatch[1].length;
      const headingText = headingMatch[2];
      if (level === 1) {
        elements.push(
          <h4 key={`h-${lineIdx}`} style={{ margin: "10px 0 6px", fontSize: "1rem", color: "#b8e8ff" }}>
            {renderInline(headingText)}
          </h4>
        );
      } else if (level === 2) {
        elements.push(
          <h5 key={`h-${lineIdx}`} style={{ margin: "8px 0 4px", fontSize: "0.92rem", color: "#b8e8ff" }}>
            {renderInline(headingText)}
          </h5>
        );
      } else {
        elements.push(
          <h6 key={`h-${lineIdx}`} style={{ margin: "6px 0 4px", fontSize: "0.85rem", color: "#b8e8ff" }}>
            {renderInline(headingText)}
          </h6>
        );
      }
      return;
    }

    // Blockquote
    if (line.trimStart().startsWith(">")) {
      flushList();
      const quoteText = line.replace(/^\s*>\s?/, "");
      elements.push(
        <blockquote key={`bq-${lineIdx}`}>{renderInline(quoteText)}</blockquote>
      );
      return;
    }

    // Unordered list
    const ulMatch = line.match(/^\s*[-*+]\s+(.*)$/);
    if (ulMatch) {
      listBuffer.push(ulMatch[1]);
      // Don't flush yet, accumulate consecutive list items
      // Check next line is not list to flush
      const nextLine = lines[lineIdx + 1];
      if (!nextLine || !nextLine.match(/^\s*[-*+]\s+/)) {
        flushList();
      }
      return;
    }

    // Ordered list
    const olMatch = line.match(/^\s*\d+\.\s+(.*)$/);
    if (olMatch) {
      listBuffer.push(olMatch[1]);
      const nextLine = lines[lineIdx + 1];
      if (!nextLine || !nextLine.match(/^\s*\d+\.\s+/)) {
        // For ordered, use same ul but could be ol; keep ul for simplicity
        flushList();
      }
      return;
    }

    flushList();
    // Paragraph
    elements.push(
      <p key={`p-${lineIdx}`} style={{ margin: "0 0 8px" }}>
        {renderInline(line)}
      </p>
    );
  });

  flushList();

  // If only whitespace, return empty
  if (elements.length === 0) return null as unknown as JSX.Element;

  return <>{elements}</>;
}

function renderInline(text: string): (string | JSX.Element)[] {
  // Handle **bold**, *italic*, `inline code`, and links [text](url)
  const parts: (string | JSX.Element)[] = [];
  // Split by inline code
  const codeSplit = text.split(/(`[^`]+`)/g);

  codeSplit.forEach((segment, segIdx) => {
    if (segment.startsWith("`") && segment.endsWith("`") && segment.length >= 2) {
      const codeContent = segment.slice(1, -1);
      parts.push(
        <code key={`code-${segIdx}`}>{codeContent}</code>
      );
      return;
    }

    // For non-code segments, handle bold/italic/links
    let subParts: (string | JSX.Element)[] = [segment];
    subParts = subParts.flatMap((part) => {
      if (typeof part !== "string") return [part];
      const boldSplit = part.split(/(\*\*[^*]+\*\*)/g);
      return boldSplit.flatMap((b, bi) => {
        if (b.startsWith("**") && b.endsWith("**")) {
          return [<strong key={`b-${segIdx}-${bi}`} style={{ color: "#e6f7ff" }}>{b.slice(2, -2)}</strong>];
        }
        const italicSplit = b.split(/(\*[^*]+\*)/g);
        return italicSplit.flatMap((it, ii) => {
          if (it.startsWith("*") && it.endsWith("*") && it.length > 2 && !it.startsWith("**")) {
            return [<em key={`i-${segIdx}-${bi}-${ii}`} style={{ color: "#b8e8ff" }}>{it.slice(1, -1)}</em>];
          }
          const linkParts: (string | JSX.Element)[] = [];
          const working = it;
          const linkSplit = working.split(/(\[[^\]]+\]\([^)]+\))/g);
          for (let li = 0; li < linkSplit.length; li++) {
            const chunk = linkSplit[li];
            const linkMatch = chunk.match(/\[([^\]]+)\]\(([^)]+)\)/);
            if (linkMatch) {
              linkParts.push(
                <a
                  key={`a-${segIdx}-${bi}-${ii}-${li}`}
                  href={linkMatch[2]}
                  target="_blank"
                  rel="noopener noreferrer"
                  style={{ color: "#00d4ff", textDecoration: "underline" }}
                >
                  {linkMatch[1]}
                </a>
              );
            } else if (chunk) {
              linkParts.push(chunk);
            }
          }
          return linkParts;
        });
      });
    });

    parts.push(...subParts);
  });

  // Filter empty strings
  return parts.filter((p) => p !== "");
}
