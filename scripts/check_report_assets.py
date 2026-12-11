"""Check that report image sources exist and the LaTeX uses the same figures."""
import re
from pathlib import Path


def validate(report_dir):
    markdown = (report_dir / 'draft.md').read_text(encoding='utf8')
    latex = (report_dir / 'baocao.tex').read_text(encoding='utf8')
    images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', markdown)
    if not images:
        raise ValueError('the report has no image references')
    for name in images:
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or not (report_dir / path).is_file():
            raise ValueError(f'missing or invalid image source: {name}')
    expected = [str(Path(name).with_suffix('.pdf')) if name.endswith('.svg') else name for name in images]
    commands = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', latex)
    if expected != commands:
        raise ValueError(f'Markdown/LaTeX figure mismatch: {expected!r} != {commands!r}')
    return len(images)


def main():
    root = Path(__file__).resolve().parents[1]
    count = validate(root / 'reports')
    print(f'{count} report figures have source files and matching LaTeX references')


if __name__ == '__main__':
    main()
