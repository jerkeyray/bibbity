"""Terminal styling for tools/chat.py: markdown and word wrapping for streamed text.

Text arrives a few characters at a time, so everything is decided as it streams instead of
re-drawing finished lines. Two stages:

- Markdown picks the styling. It holds back only the characters that could start a marker:
  a `*` (maybe `**`), and the first few characters of a line (maybe a heading, a list item or
  a code fence).
- Wrap breaks lines at word boundaries, with a left margin and a hanging indent for list items.
  It holds back the current word until a space shows where it ends. Escape codes take no width.

The output is the same however the text is split into pieces.

Handles **bold**, `inline code`, ``` code blocks ``` (drawn with a gutter, not wrapped),
# headings, - / * bullets and 1. numbered items. Everything else passes through unchanged.
"""

from __future__ import annotations

import os
import sys
import unicodedata

RESET = "\033[0m"
BOLD, NO_BOLD = "\033[1m", "\033[22m"
DIM = "\033[2m"
UNDERLINE = "\033[4m"
DEFAULT_FG = "\033[39m"
CODE = "\033[33m"  # yellow
CYAN, MAGENTA, GREEN = "\033[36m", "\033[35m", "\033[32m"


def use_color() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def char_width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class Wrap:
    """Word-wraps styled text to `width` columns (None: no wrapping) after a `margin`."""

    def __init__(self, width: int | None, margin: int):
        self.width = width
        self.margin = margin
        self.hang = 0         # extra indent for the wrapped rest of the current line
        self.wrap = True      # off inside code blocks
        self.col = 0          # columns used on the screen line, margin included
        self.fresh = True     # nothing written on this line yet, not even the margin
        self.text = False     # a word already sits on this screen line
        self.word = ""        # the word being held back, escape codes included
        self.word_w = 0
        self.spaces = 0       # spaces waiting to go before the word
        self.esc = False      # inside an escape code

    def write(self, s: str) -> str:
        return "".join(self._ch(c) for c in s)

    def finish(self) -> str:
        return self._flush()

    def _ch(self, c: str) -> str:
        if self.esc or c == "\033":
            self.esc = c != "m"
            self.word += c
            return ""
        if c == "\n":
            out = self._flush()
            self.col, self.hang, self.fresh, self.text, self.spaces = 0, 0, True, False, 0
            return out + "\n"
        if c == " ":
            out = self._flush()
            self.spaces += 1
            return out + (self._flush_spaces() if not self._wrapping() else "")
        self.word += c
        self.word_w += char_width(c)
        return "" if self._wrapping() else self._flush()

    def _wrapping(self) -> bool:
        return self.width is not None and self.wrap

    def _start(self) -> str:
        if not self.fresh:
            return ""
        self.fresh = False
        self.col = self.margin
        return " " * self.margin

    def _flush_spaces(self) -> str:
        out = self._start() + " " * self.spaces
        self.col += self.spaces
        self.spaces = 0
        return out

    def _flush(self) -> str:
        if not self.word:
            return ""
        out = self._start()
        if (self._wrapping() and self.text and self.word_w
                and self.col + self.spaces + self.word_w > self.width):
            indent = self.margin + self.hang
            out += "\n" + " " * indent
            self.col, self.spaces = indent, 0
        out += " " * self.spaces + self.word
        self.col += self.spaces + self.word_w
        self.text = self.text or self.word_w > 0
        self.word, self.word_w, self.spaces = "", 0, 0
        return out


class Markdown:
    """Feed streamed text in with feed(); write what it returns. Call finish() at the end."""

    def __init__(self, color: bool, wrap: Wrap | None = None):
        self.color = color
        self.out = wrap or Wrap(None, 0)
        self.line = ""          # start of the current line, until we know what kind it is
        self.decided = False    # whether the current line's kind is known
        self.skip_line = False  # inside a ``` fence line: swallow its language tag
        self.block = False      # inside a code block
        self.heading = False
        self.bold = False
        self.code = False
        self.star = False       # a `*` that may be the start of `**`
        self.trim = False       # after a list marker: drop the extra spaces before its text

    def _s(self, code: str) -> str:
        return code if self.color else ""

    def feed(self, text: str) -> str:
        return "".join(self.out.write(self._char(ch)) for ch in text)

    def finish(self) -> str:
        out = self._decide() if not self.decided and self.line else ""
        if self.star:
            out += "*"
            self.star = False
        return self.out.write(out) + self.out.finish() + self._s(RESET)

    # A new line starts undecided: hold its first characters until they show its kind.
    def _char(self, ch: str) -> str:
        if self.skip_line:
            if ch == "\n":
                self.skip_line = False
                self.decided = False
            return ""
        if not self.decided:
            if ch == "\n":
                out = self._decide()
                if self.skip_line:  # the whole line was a bare ``` fence: print nothing
                    self.skip_line = False
                    return out
                return out + self._end_line()
            self.line += ch
            if self._need_more():
                return ""
            return self._decide()
        if ch == "\n":
            return self._end_line()
        if self.block:
            return ch
        if self.trim:
            if ch == " ":
                return ""
            self.trim = False
        return self._inline(ch)

    def _need_more(self) -> bool:
        s = self.line.lstrip(" ")  # list items and fences may be indented
        if not s:
            return True
        if self.block:
            return "```".startswith(s)
        if "```".startswith(s):
            return True
        if s.startswith("#"):
            return set(s) == {"#"}
        if s[0].isdigit():  # maybe "12. "
            return s.isdigit() or (s.endswith(".") and s[:-1].isdigit())
        return s in ("-", "*")

    def _marker(self, lead: int, mark: str, rest: str) -> str:
        """A list item: an accented marker, then the text with a hanging indent under it."""
        rest = rest.lstrip(" ")
        self.trim = not rest
        indent = 2 + lead  # nested items keep the model's extra indent
        self.out.hang = indent + len(mark) + 1
        return (" " * indent + self._s(MAGENTA) + mark + self._s(DEFAULT_FG) + " "
                + "".join(self._inline(c) for c in rest))

    def _decide(self) -> str:
        s, self.line, self.decided = self.line, "", True
        t = s.lstrip(" ")
        lead = len(s) - len(t)
        if t.startswith("```"):
            self.block = not self.block
            self.out.wrap = not self.block
            self.skip_line = True
            self.decided = False
            return ""
        if self.block:
            return self._s(DIM) + "│ " + self._s(RESET + CYAN) + s
        if s.startswith("#"):
            self.heading = True
            return self._s(BOLD + UNDERLINE) + s.lstrip("#").lstrip(" ")
        if t.startswith(("- ", "* ")):
            return self._marker(lead, "◦" if lead else "•", t[2:])
        num = t.split(".", 1)[0]
        if num.isdigit() and t.startswith(num + ". "):
            return self._marker(lead, num + ".", t[len(num) + 2:])
        return "".join(self._inline(c) for c in s)

    def _end_line(self) -> str:
        out = ""
        if self.star:
            out += "*"
            self.star = False
        if self.block:
            out += self._s(RESET)
        if self.heading or self.bold or self.code:
            out += self._s(RESET)
            self.heading = self.bold = self.code = False
        self.decided = False
        self.trim = False
        self.line = ""
        return out + "\n"

    def _inline(self, ch: str) -> str:
        out = ""
        if self.star:
            self.star = False
            if ch == "*":
                self.bold = not self.bold
                return self._s(BOLD if self.bold else NO_BOLD)
            out += "*"
        if ch == "*":
            self.star = True
            return out
        if ch == "`":
            self.code = not self.code
            return out + self._s(CODE if self.code else DEFAULT_FG)
        return out + ch
