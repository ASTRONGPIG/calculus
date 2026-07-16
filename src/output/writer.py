import subprocess
from pathlib import Path

from sympy import latex


class PdfWriter:
    def build_tex(self, content):
        lines = [
            "\\documentclass{article}",
            "\\usepackage{amsmath}",
            "\\begin{document}",
            "\\[",
            str(content),
            "\\]",
            "\\end{document}",
        ]
        return "\n".join(lines)

    def build_batch_tex(self, items):
        lines = [
            "\\documentclass{article}",
            "\\usepackage{amsmath}",
            "\\usepackage[margin=1in]{geometry}",
            "\\begin{document}",
            "\\section*{Output}",
        ]

        for item in items:
            title = f"Problem {item['index']}"
            if not item["success"]:
                title += " failure"

            lines.append(f"\\subsection*{{{title}}}")
            problem_tex = item.get("extracted_latex") or item.get("modeling_problem")
            if problem_tex:
                lines.append("\\noindent\\textbf{Problem}")
                lines.append(str(problem_tex))
                lines.append("\\par")

            if item["success"]:
                lines.append("\\noindent\\textbf{Answer}")
                lines.append("\\[")
                lines.append(latex(item["result"]))
                lines.append("\\]")
            else:
                lines.append("\\noindent\\textbf{Failed}")
                lines.append(self._error_line(item))

        lines.append("\\end{document}")
        return "\n".join(lines)

    def save_pdf(self, result, tex_path="output.tex"):
        tex_path = Path(tex_path)
        tex_path.parent.mkdir(parents=True, exist_ok=True)

        tex_expr = latex(result)
        tex = self.build_tex(tex_expr)
        self._write_and_compile(tex, tex_path)

    def save_batch_pdf(self, results, tex_path="output.tex"):
        tex_path = Path(tex_path)
        tex_path.parent.mkdir(parents=True, exist_ok=True)

        tex = self.build_batch_tex(results)
        self._write_and_compile(tex, tex_path)

    @staticmethod
    def _write_and_compile(tex, tex_path):
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex)

        subprocess.run(["latexmk", "-pdf", str(tex_path)], check=True)

    @staticmethod
    def _escape_tex(text):
        replacements = {
            "\\": "\\textbackslash{}",
            "&": "\\&",
            "%": "\\%",
            "$": "\\$",
            "#": "\\#",
            "_": "\\_",
            "{": "\\{",
            "}": "\\}",
            "~": "\\textasciitilde{}",
            "^": "\\textasciicircum{}",
        }
        return "".join(
            replacements.get(char, char) if ord(char) < 128 else "?"
            for char in str(text)
        )

    def _text_line(self, text):
        text = self._escape_tex(text)
        return "\\noindent\\texttt{" + text + "}\\par"

    def _error_line(self, item):
        error_type = item.get("error_type") or "Error"
        error = self._first_line(item.get("error") or "")
        message = f"{error_type}: {error}" if error else error_type
        return self._text_line(message)

    @staticmethod
    def _first_line(text):
        return str(text).replace("\r", "\n").split("\n", 1)[0]
