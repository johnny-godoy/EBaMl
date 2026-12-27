"""Find the numbers that a person typed into the text of a Typst file.

A Typst file mixes text and code. ``#percent(data.right.mean)`` reads a number from a result, and ``45 of 52`` is typed.
This module walks through a file and keeps the numbers of the text only. It knows the parts of Typst that the reports
use: an expression after ``#``, the blocks ``(...)``, ``{...}`` and ``[...]``, a string, raw text, a formula, a label, a
reference and a comment. Text inside ``[...]`` of an expression is text again.

It does not see a number in a string of the code or a number in words ("two of the plans"). A reviewer reads those.
"""

import re

import attrs

# a number that is no part of a name, such as the 4 of "GPT-4"
_NUMBER: re.Pattern[str] = re.compile(r"\d+(?:[.,]\d+)*")
# the parts of a text that hold no measured number: raw text, a formula, a reference, a label, a class or part by number
_SKIPPED: re.Pattern[str] = re.compile(
    r"```.*?```|`[^`]*`|\$[^$]*\$|//[^\n]*|/\*.*?\*/|@[\w-]+|<[a-z][\w-]*>|\\."
    r"|[Cc]lass \d\b|[Pp]arts? \d\b(?: and\s+\d\b)?",
    re.DOTALL,
)
_HEADING: re.Pattern[str] = re.compile(r"=+ [^\n]*")
_STATEMENT: re.Pattern[str] = re.compile(r"(?:let|show|set|import|include)\b")
_BRANCH: re.Pattern[str] = re.compile(r"(?:if|for|while)\b")
_ELSE: re.Pattern[str] = re.compile(r"\s*else\b")
_NAME: re.Pattern[str] = re.compile(r"[A-Za-z_][\w-]*")
_STRING: re.Pattern[str] = re.compile(r'"(?:\\.|[^"\\])*"')
_CODE_COMMENT: re.Pattern[str] = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_CLOSING = {"(": ")", "{": "}"}


@attrs.frozen
class TypedNumber:
    """A number in the text of a report.

    Attributes
    ----------
    line: int
        The line, from 1.
    position: int
        The position of its first character in the file.
    text: str
        The number as it is typed.

    """

    line: int
    position: int
    text: str


@attrs.define
class _Scanner:
    """Walk through a Typst file, and collect the numbers of its text."""

    source: str
    numbers: list[TypedNumber] = attrs.field(factory=list)

    def markup(self, start: int, *, nested: bool) -> int:
        """Read text up to its end, or up to the ``]`` that closes it.

        Returns
        -------
        int
            The position after the text.

        """
        position = start
        while position < len(self.source):
            character = self.source[position]
            if nested and character == "]":
                return position + 1
            position = self._markup_step(position, character)
        return position

    def _markup_step(self, position: int, character: str) -> int:
        at_line_start = position == 0 or self.source[position - 1] == "\n"
        if at_line_start and (heading := _HEADING.match(self.source, position)):
            return heading.end()
        if character == "#":
            return self._expression(position + 1)
        if character == "[":
            return self.markup(position + 1, nested=True)
        if skipped := _SKIPPED.match(self.source, position):
            return skipped.end()
        if number := _NUMBER.match(self.source, position):
            if not re.search(r"\w-?$", self.source[max(0, position - 2) : position]):
                line = self.source.count("\n", 0, position) + 1
                self.numbers.append(TypedNumber(line, position, number.group()))
            return number.end()
        # a whole word, so that the digits of a name such as "T5" are no number
        word = re.compile(r"[^\W\d]\w*").match(self.source, position)
        return word.end() if word else position + 1

    def _expression(self, position: int) -> int:
        """Read the expression after a ``#``.

        Returns
        -------
        int
            The position after the expression.

        """
        if _STATEMENT.match(self.source, position):
            return self._code(position, "\n")
        if _BRANCH.match(self.source, position):
            return self._branch(position)
        if name := _NAME.match(self.source, position):
            position = name.end()
        while position < len(self.source):
            character = self.source[position]
            member = _NAME.match(self.source, position + 1) if character == "." else None
            if member:
                position = member.end()
            elif character in "([{":
                position = self._block(position)
            else:
                break
        return position

    def _branch(self, position: int) -> int:
        """Read ``if``, ``for`` or ``while`` with its blocks, and each ``else`` after it.

        Returns
        -------
        int
            The position after the last block.

        """
        while self.source[position : position + 1] not in {"[", "{", ""}:
            position = self._code_step(position)
        position = self._block(position)
        following = _ELSE.match(self.source, position)
        return self._branch(following.end()) if following else position

    def _block(self, position: int) -> int:
        opening = self.source[position : position + 1]
        if opening == "[":
            return self.markup(position + 1, nested=True)
        return self._code(position + 1, _CLOSING.get(opening, "\n"))

    def _code(self, position: int, closing: str) -> int:
        """Read code up to a closing character.

        Returns
        -------
        int
            The position after that character.

        """
        while position < len(self.source) and self.source[position] != closing:
            position = self._code_step(position)
        return position + 1

    def _code_step(self, position: int) -> int:
        for pattern in (_STRING, _CODE_COMMENT):
            if skipped := pattern.match(self.source, position):
                return skipped.end()
        return self._block(position) if self.source[position] in "([{" else position + 1


def typed_numbers(source: str) -> list[TypedNumber]:
    """List the numbers that are typed into the text of a Typst file.

    Parameters
    ----------
    source: str
        The content of the file.

    Returns
    -------
    list[TypedNumber]
        The numbers in the order of the text.

    """
    scanner = _Scanner(source)
    scanner.markup(0, nested=False)
    return scanner.numbers
