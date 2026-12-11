"""Generate the LaTeX report source from the reviewed Markdown report."""
import re
import subprocess
import tempfile
from pathlib import Path


DIAGRAM = r'''```{=latex}
\begin{center}
\begin{tikzpicture}[every node/.style={font=\small,align=center}, box/.style={draw,rounded corners,minimum width=27mm,minimum height=8mm}]
\node[box] (data) at (0,0) {GTSRB train};
\node[box] (split) at (0,-1) {Chia theo track};
\node[box] (train) at (-4,-2) {Train};
\node[box] (val) at (0,-2) {Validation};
\node[box] (defense) at (4,-2) {Defense sạch};
\node[box] (clean) at (-5,-3.3) {CNN sạch};
\node[box] (attack) at (-2,-3.3) {CNN backdoor};
\node[box] (fine) at (3,-4.5) {Fine-tuning};
\node[box] (select) at (0,-5.8) {Chọn checkpoint};
\node[box] (test) at (0,-7) {Test sạch / trigger: CA, ASR};
\draw[->] (data) -- (split); \draw[->] (split) -- (train); \draw[->] (split) -- (val); \draw[->] (split) -- (defense);
\draw[->] (train) -- (clean); \draw[->] (train) -- (attack); \draw[->] (attack) -- (fine); \draw[->] (defense) -- (fine);
\draw[->] (val) -- (select); \draw[->] (clean) -- (select); \draw[->] (attack) -- (select); \draw[->] (fine) -- (select); \draw[->] (select) -- (test);
\end{tikzpicture}
\end{center}
```'''


def main():
    root = Path(__file__).resolve().parents[1]
    report = root / 'reports' / 'draft.md'
    text = report.read_text(encoding='utf8')
    title = '# Nghiên cứu BadNets và clean fine-tuning trên GTSRB\n'
    if not text.startswith(title):
        raise ValueError('unexpected report title')
    text = text[len(title):]
    for figure in ('ca-asr-4x4', 'cnn-architecture', 'poisoning-schematic', 'e2-ratio',
                   'gtsrb-class-distribution', 'e2-asr-by-seed', 'gtsrb-split-42',
                   'training-validation-4x4', 'training-loss-4x4', 'defense-validation-4x4',
                   'split-class-distribution-42', 'metric-counts-example-42',
                   'metrics-by-seed-4x4', 'e2-poison-counts'):
        text = text.replace(f']({figure}.svg)', f']({figure}.pdf)')
    text = text.replace('−', '-')
    text, count = re.subn(r'```mermaid\n.*?\n```', lambda _: DIAGRAM, text, flags=re.S)
    if count != 1:
        raise ValueError('expected one research workflow diagram')
    with tempfile.TemporaryDirectory() as tmp:
        source, header = Path(tmp) / 'report.md', Path(tmp) / 'header.tex'
        source.write_text(text, encoding='utf8')
        header.write_text('\\usepackage{tikz}\n\\usetikzlibrary{positioning}\n'
                          '\\usepackage{float}\n\\floatplacement{figure}{H}\n'
                          '\\renewcommand{\\figurename}{Hình}\n'
                          '\\renewcommand{\\thefigure}{\\arabic{figure}}\n', encoding='utf8')
        subprocess.run([
            'pandoc', str(source), '-f', 'markdown+raw_tex+tex_math_dollars+autolink_bare_uris', '-t', 'latex', '-s',
            '--toc', '--toc-depth=3', '--shift-heading-level-by=-1', '--top-level-division=chapter',
            '--metadata', 'title=Nghiên cứu BadNets và clean fine-tuning trên GTSRB',
            '-V', 'mainfont=Latin Modern Roman', '-V', 'geometry:margin=2.5cm',
            '-V', 'fontsize=11pt', '-V', 'papersize=a4', '-V', 'classoption=oneside',
            '-H', str(header), '-o', str(root / 'reports' / 'baocao.tex')
        ], check=True, cwd=root)
    output = root / 'reports' / 'baocao.tex'
    generated = output.read_text(encoding='utf8')
    marker = '\\tableofcontents\n'
    if generated.count(marker) != 1:
        raise ValueError('expected exactly one table of contents')
    generated = generated.replace(
        marker,
        '\\renewcommand{\\contentsname}{Mục lục}\n'
        '\\renewcommand{\\listfigurename}{Danh mục hình}\n'
        + marker + '\\listoffigures\n',
        1,
    )
    titlepage = r'''\begin{titlepage}
\centering
{\large ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH\par}
{\large TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN\par}
\vspace{1cm}\rule{0.7\textwidth}{0.5pt}\par\vspace{2cm}
{\Large\bfseries BÁO CÁO ĐỒ ÁN MÔN HỌC IE105\par}
\vspace{1cm}
{\LARGE\bfseries Nghiên cứu BadNets và clean fine-tuning trên GTSRB\par}
\vfill
\begin{flushleft}
Giảng viên hướng dẫn: \dotfill\\[0.7cm]
Lớp: \dotfill\\[0.7cm]
Thành viên và MSSV: \dotfill\\[0.7cm]
\hspace*{4cm}\dotfill\\[0.7cm]
\hspace*{4cm}\dotfill
\end{flushleft}
\vfill
{Thành phố Hồ Chí Minh --- \the\year\par}
\end{titlepage}'''
    if generated.count('\\maketitle') != 1:
        raise ValueError('expected exactly one title page')
    output.write_text(generated.replace('\\maketitle', titlepage, 1), encoding='utf8')


if __name__ == '__main__':
    main()


