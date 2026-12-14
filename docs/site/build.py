"""Build the static reading site from a curated project snapshot."""
import argparse
import base64
import csv
import html
import json
import os
import posixpath
import re
import shutil
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

SITE = Path(__file__).resolve().parent
PROJECT = SITE.parents[1]
SNAPSHOT = SITE / "content"
DIST = SITE / "dist"
BOOK = Path("docs/book")
BOOK_HOME = BOOK / "README.md"
PROJECT_GUIDE = Path("docs/README.md")
REPORTS_INDEX = Path("reports/README.md")
REFERENCE_INDEX = Path("docs/reference/README.md")
SECTIONS_INDEX = Path("sections/README.md")
EXPERIMENTS = BOOK / "experiments.md"
CONTRIBUTING = BOOK / "contributing.md"
CHAPTERS = [
    ("01-data", "Как устроен бенчмарк и где возникает утечка.", "data"),
    ("02-baselines", "От ручных признаков до замороженных сетей.", "baseline"),
    ("03-training", "Что дали LoRA, полное дообучение и ковариация.", "training"),
    ("04-controls", "Проверки причин выигрыша и условия, в которых падает качество.", "controls"),
    ("05-frozen", "Выбор бэкбона, слоёв и классификатора.", "layers"),
    ("06-views", "Как объединять целый кадр и его фрагменты.", "views"),
    ("07-final", "Сравнение моделей, абляции и стоимость.", "test"),
    ("08-status", "Частичные результаты и открытые проверки.", "status"),
]
DOC_ROUTES = {BOOK / f"{stem}.md": f"{stem}.html" for stem, *_ in CHAPTERS}
DOC_ROUTES.update({
    BOOK_HOME: "index.html",
    EXPERIMENTS: "experiments.html",
    CONTRIBUTING: "contributing.html",
    PROJECT_GUIDE: "project.html",
})
FIGURES = ("png", "jpg", "jpeg", "webp", "svg")
REPORTS = {
    "data_audit": ("EDA_REPORT",),
    "baselines": ("BASELINE_REPORT", "CONCLUSIONS", "FULL_SUMMARY", "FINETUNE_SUMMARY", "VERIFICATION"),
    "training": ("TRAINING_RESULTS", "EFFECTS", "ROBUST_RESULTS", "I9_RESULTS"),
    "final_test": ("FINAL_EVALUATION",),
}
DOCS = [Path("docs/run.md"), *[Path("docs/reference") / name for name in
        ("README.md", "datasets.md", "research-log.md", "baseline-methods.md", "literature.md", "supervisor-notes.md")]] + [
    Path(folder) / "README.md" for folder in (
        "artifacts", "checkpoints", "data", "logs", "reports", "runs", "sections",
        "reports/data_audit", "reports/baselines", "reports/training", "reports/validation", "reports/final_test",
        "sections/01_data", "sections/02_baselines", "sections/03_training", "sections/04_frozen",
        "sections/05_final", "sections/06_open_checks", "shared", "splits", "docs/site",
    )
] + [
    Path(f"reports/{family}/{name}.md") for family, names in REPORTS.items() for name in names
]
SOURCE_DIRS = ["sections", "shared"]
CSV_DIRS = ["reports/validation", "reports/final_test", "reports/final_test/analysis",
            "reports/baselines/comparison", "reports/baselines/confidence_intervals",
            "reports/data_audit/conditions", "reports/data_audit/shortcut"]
DIRECTORY_TITLES = {
    Path("reports/data_audit/offline"): "Таблицы для офлайн-анализа",
    Path("reports/data_audit/shortcut"): "Проверки побочных признаков",
    Path("reports/final_test/analysis"): "Разбор результатов по классам",
    Path("sections/03_training/configs"): "Конфигурации дообучения",
    Path("shared/lt"): "Обучение и извлечение признаков",
    Path("shared/src"): "Анализ изображений и базовые методы",
    Path("shared/tools"): "Вспомогательные инструменты",
}
SOURCE_SUFFIXES = {".py", ".sh", ".txt", ".ipynb", ".log"}
ARTIFACT_SUFFIXES = {".csv", ".jsonl"}
REPORT_FIGURES = (
    "reports/data_audit/figures/02_class_balance.png",
    "reports/baselines/figures/12_baseline_accuracy.png",
    "reports/data_audit/figures/14_leather_shortcut.png",
)
EDA_NOTEBOOK = Path("sections/01_data/reference/01_eda_textures.ipynb")
NOTEBOOKS = {
    Path("sections/01_data/study.ipynb"): ("notebook-data.html", "Состав датасетов, группы, утечки и побочные признаки.", "01-data.html", "data"),
    Path("sections/02_baselines/study.ipynb"): ("notebook-baselines.html", "Ручные признаки, линейный зонд и первые CNN.", "02-baselines.html", "baseline"),
    Path("sections/03_training/study.ipynb"): ("notebook-training.html", "LoRA, головы, предобучение и устойчивость.", "03-training.html", "training"),
    Path("sections/04_frozen/study.ipynb"): ("notebook-frozen.html", "Бэкбоны, статистики, ridge и склейка признаков.", "05-frozen.html", "layers"),
    Path("sections/05_final/study.ipynb"): ("notebook-final.html", "Точность по датасетам, абляции, стоимость и ошибки.", "07-final.html", "test"),
    Path("sections/06_open_checks/study.ipynb"): ("notebook-status.html", "Частичные результаты и покрытие дополнительных проверок.", "08-status.html", "status"),
    EDA_NOTEBOOK: ("notebook.html", "Офлайн-анализ датасетов по опубликованным таблицам и графикам.", "01-data.html", "data"),
}
MD = MarkdownIt("gfm-like", {"html": False})
SEARCH = []
ESC = html.escape


def markdown_title(text, default):
    tokens = MD.parse(text)
    return next((tokens[index + 1].content for index, token in enumerate(tokens)
                 if token.type == "heading_open" and token.tag == "h1"), default)


@cache
def snapshot_title(file):
    return markdown_title(file.read_text(encoding="utf-8"), file.name)


def title_for(path):
    return snapshot_title(SNAPSHOT / path)


@cache
def read_notebook(file):
    return json.loads(file.read_text(encoding="utf-8"))


def notebook_title(path):
    cells = read_notebook(SNAPSHOT / path)["cells"]
    first_markdown = next(("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"), "")
    return markdown_title(first_markdown, path.name)


def copy_item(root, relative):
    source = root / relative
    destination = SNAPSHOT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def refresh(root):
    """Snapshot only published reference material, figures, and paper examples."""
    items = list(DOCS)
    items += list(DOC_ROUTES)
    items += [p.relative_to(root) for p in (root / BOOK / "figures").iterdir()
              if p.suffix.lower().lstrip(".") in FIGURES]
    items += [Path(name) for name in REPORT_FIGURES]
    items += list(NOTEBOOKS)
    items += [Path("reports/baselines/FULL_SUMMARY.csv"), Path("reports/validation/fbench_cost.csv"),
              Path("reports/baselines/finetune/weights_manifest.csv"), Path("splits/baseline_audit/manifest.csv"),
        Path("runs/e2_tune/metrics.jsonl"), Path("runs/e6_explain/metrics.jsonl"),
        Path("README.md"), Path("requirements.txt"), Path("requirements-reader.txt"), Path("requirements-lock.txt"),
        Path("reports/baselines/cnn_probe/results_C_sweep.csv"),
        Path("reports/baselines/cnn_probe/results_leather_transfer.csv"),
        Path("runs/e1_screen/metrics.jsonl"), Path("RELEASE_NOTES.md")]
    for directory in SOURCE_DIRS:
        items += [p.relative_to(root) for p in sorted((root / directory).rglob("*"))
                  if p.is_file() and not p.is_symlink() and p.suffix in SOURCE_SUFFIXES - {".ipynb", ".log"}]
    for directory in CSV_DIRS:
        items += [p.relative_to(root) for p in sorted((root / directory).glob("*.csv")) if p.is_file()]
    items += [p.relative_to(root) for p in (root / "reports/data_audit/offline").glob("meta_*.csv")]
    for item in items:
        copy_item(root, item)
    graph = markdown_graph(root)
    (SNAPSHOT / "documentation-map.json").write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")


def markdown_graph(root):
    """Index source Markdown and the actual Markdown copies in this snapshot."""
    snapshot_prefix = Path("docs/site/content")
    sources = {}
    for folder, directories, filenames in os.walk(root):
        relative = Path(folder).relative_to(root)
        if relative == Path("data"):
            directories.clear()
        directories[:] = [name for name in directories if not name.startswith(".")
                          and name not in {"__pycache__", "node_modules"}
                          and relative / name not in {snapshot_prefix, Path("docs/site/dist"), Path("backups")}]
        for name in filenames:
            path = relative / name
            if path.suffix.lower() == ".md":
                sources[path] = root / path
    for file in SNAPSHOT.rglob("*.md"):
        sources[snapshot_prefix / file.relative_to(SNAPSHOT)] = file

    nodes, edges = [], set()
    for path, file in sorted(sources.items()):
        tokens = MD.parse(file.read_text(encoding="utf-8"))
        title = next((tokens[i + 1].content for i, token in enumerate(tokens)
                      if token.type == "heading_open" and token.tag == "h1"), path.name)
        if path.is_relative_to(snapshot_prefix):
            layer = "snapshot"
            original = path.relative_to(snapshot_prefix)
        else:
            original = path
            layer = "archive" if path.parts[0] == "data" and len(path.parts) > 2 else "source"
        branch = original.parts[0] if original.parts[0] in {"docs", "reports"} else "project"
        route = source_route(original) if (SNAPSHOT / original).is_file() else None
        nodes.append({"path": path.as_posix(), "title": title, "layer": layer, "branch": branch, "route": route})
        for token in tokens:
            for child in token.children or []:
                if child.type != "link_open":
                    continue
                url = urlsplit(child.attrGet("href"))
                if not url.path or url.scheme or url.netloc:
                    continue
                destination = Path(posixpath.normpath((path.parent / unquote(url.path)).as_posix()))
                if destination not in sources:
                    destination /= "README.md"
                if destination in sources and destination != path:
                    edges.add((path.as_posix(), destination.as_posix()))
    return {"nodes": nodes, "edges": sorted(edges)}


def rel(route, target):
    return posixpath.relpath(target, posixpath.dirname(route) or ".")


def slug(text):
    return re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")


def source_route(path):
    if path in NOTEBOOKS:
        return NOTEBOOKS[path][0]
    if path in DOC_ROUTES:
        return DOC_ROUTES[path]
    if path in DIRECTORY_TITLES:
        return f"materials/{path.as_posix()}/index.html"
    if path.suffix == ".md":
        return f"materials/{path.with_suffix('.html').as_posix()}"
    if path.suffix in SOURCE_SUFFIXES | ARTIFACT_SUFFIXES:
        return f"materials/{path.as_posix()}.html"
    return f"assets/{path.as_posix()}"


def resolve(source, route, href):
    parsed = urlsplit(href)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return href
    path = Path(posixpath.normpath((source.parent / unquote(parsed.path)).as_posix()))
    if path in {Path("docs/site/dist/index.html"), Path("docs/site/dist/documentation-map.html")}:
        target = path.name
    elif (SNAPSHOT / path).is_file() or path in DOC_ROUTES or path in DIRECTORY_TITLES:
        target = source_route(path)
    elif (SNAPSHOT / path / "README.md").is_file():
        target = source_route(path / "README.md")
    else:
        return None
    dest = rel(route, target)
    return f"{dest}#{parsed.fragment}" if parsed.fragment else dest


def markdown(text, source, route, title, index=False, *, ids=None):
    tokens = MD.parse(text)
    headings = []
    sections = []
    if ids is None:
        ids = set()
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            label = tokens[i + 1].content
            ident = slug(label)
            suffix = 1
            base = ident
            while ident in ids:
                ident = f"{base}-{suffix}"
                suffix += 1
            ids.add(ident)
            token.attrSet("id", ident)
            if token.tag in ("h2", "h3"):
                if token.tag == "h2":
                    headings.append((label, ident))
                sections.append({"title": label, "group": title, "url": f"{route}#{ident}", "text": ""})
        for child in token.children or []:
            if child.type in ("link_open", "image"):
                attr = "href" if child.type == "link_open" else "src"
                target = resolve(source, route, child.attrGet(attr))
                if target is None:
                    child.attrs.pop(attr, None)
                    if child.type == "link_open":
                        child.attrSet("class", "unavailable-link")
                        child.attrSet("aria-disabled", "true")
                        child.attrSet("title", "Файл не входит в сборку сайта")
                else:
                    child.attrSet(attr, target)
                if child.type == "image":
                    child.attrSet("loading", "lazy")
            elif index and sections and child.type in ("text", "code_inline"):
                item = sections[-1]
                if len(item["text"]) < 900:
                    item["text"] += f" {child.content}"
    if index:
        SEARCH.extend(sections)
    if tokens and tokens[0].type == "heading_open" and tokens[0].tag == "h1":
        tokens = tokens[3:]
    if route in {f"{stem}.html" for stem, _, _ in CHAPTERS} and tokens and tokens[0].type == "paragraph_open" and "[Оглавление]" in tokens[1].content:
        tokens = tokens[3:]
    body = MD.renderer.render(tokens, MD.options, {})
    body = body.replace("<table>", '<div class="table-wrap" tabindex="0"><table>').replace("</table>", "</table></div>")
    return body, headings


def nav_links(route):
    links = [("index.html", "Главная", "home"),
             (source_route(REFERENCE_INDEX), title_for(REFERENCE_INDEX), "folder"),
             (source_route(REPORTS_INDEX), title_for(REPORTS_INDEX), "test"),
             ("notebooks.html", "Ноутбуки", "notes")]
    chapter_links = [(f"{stem}.html", title_for(BOOK / f"{stem}.md"), icon) for stem, _, icon in CHAPTERS]
    materials = [(source_route(EXPERIMENTS), title_for(EXPERIMENTS), "list"),
                 (source_route(SECTIONS_INDEX), title_for(SECTIONS_INDEX), "folder")]
    project = [(source_route(PROJECT_GUIDE), title_for(PROJECT_GUIDE), "folder"),
                 (source_route(Path("docs/run.md")), title_for(Path("docs/run.md")), "notes"),
                 ("documentation-map.html", "Граф документации", "folder"),
                 (source_route(CONTRIBUTING), title_for(CONTRIBUTING), "notes")]

    def render(entries):
        result = []
        for url, title, icon in entries:
            current = ' aria-current="page"' if route == url else ""
            if url == "notebooks.html" and route in {entry[0] for entry in NOTEBOOKS.values()}:
                current = ' aria-current="location"'
            elif url in {source_route(REFERENCE_INDEX), source_route(REPORTS_INDEX), source_route(SECTIONS_INDEX)}:
                if route.startswith(posixpath.dirname(url) + "/") and route != url:
                    current = ' aria-current="location"'
            result.append(f'<a href="{rel(route, url)}"{current}><i class="nav-icon {icon}" aria-hidden="true"></i>{ESC(title)}</a>')
        return "".join(result)

    return (render(links) + '<p class="nav-label">Главы</p>' + render(chapter_links)
            + '<p class="nav-label">Материалы</p>' + render(materials)
            + '<p class="nav-label">Проект</p>' + render(project))


def layout(route, title, content, toc="", class_name="reader"):
    root = rel(route, ".")
    home = rel(route, "index.html")
    document_title = f"{title} · Атлас текстур"
    return f"""<!doctype html>
<html lang="ru" data-root="{root}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Исследовательская книга по классификации текстур на лёгких моделях.">
  <meta name="theme-color" content="#181427">
  <title>{ESC(document_title)}</title>
  <link rel="stylesheet" href="{root}/ui/site.css">
  <script defer src="{root}/ui/search-index.js"></script>
  <script defer src="{root}/ui/site.js"></script>
</head>
<body>
  <a class="skip" href="#content">Перейти к содержанию</a>
  <header class="topbar">
    <div class="topbar-inner">
      <button class="menu-button" aria-label="Оглавление" aria-expanded="false" aria-controls="sidebar" type="button"><i aria-hidden="true"></i></button>
      <a class="brand" href="{home}"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>Атлас текстур</a>
      <nav class="top-links" aria-label="Быстрые переходы">
        <a href="{rel(route, source_route(REPORTS_INDEX))}">{ESC(title_for(REPORTS_INDEX))}</a>
        <a href="{rel(route, source_route(REFERENCE_INDEX))}">{ESC(title_for(REFERENCE_INDEX))}</a>
        <a href="{rel(route, 'notebooks.html')}">Ноутбуки</a>
      </nav>
      <button class="search-button" type="button" aria-label="Поиск"><i class="search-icon" aria-hidden="true"></i><span>Поиск</span><kbd>/</kbd></button>
    </div>
  </header>
  <button class="shade" type="button" aria-label="Закрыть оглавление" hidden></button>
  <div class="site-grid">
    <aside class="sidebar" id="sidebar"><nav aria-label="Оглавление">{nav_links(route)}</nav></aside>
    <main id="content" class="{class_name}">
      {content}
      <footer class="footer"><a href="{home}">Атлас текстур</a><a href="{rel(route, source_route(PROJECT_GUIDE))}">{ESC(title_for(PROJECT_GUIDE))}</a></footer>
    </main>
    {toc}
  </div>
  <dialog class="search-dialog" aria-label="Поиск по книге">
    <form method="dialog" class="search-form"><label class="sr-only" for="search-input">Запрос</label>
      <i class="search-icon" aria-hidden="true"></i>
      <input id="search-input" type="search" autocomplete="off" placeholder="Например, MINC или S13">
      <button class="close-search" type="submit" aria-label="Закрыть поиск">×</button>
    </form>
    <p class="search-note" aria-live="polite"></p>
    <ul class="search-results"></ul>
  </dialog>
</body>
</html>"""


def parent_pages(path):
    pages = []
    for folder in reversed(path.parents):
        if folder == Path("."):
            continue
        readme = folder / "README.md"
        if folder in DIRECTORY_TITLES:
            pages.append((source_route(folder), DIRECTORY_TITLES[folder]))
        elif readme != path and (SNAPSHOT / readme).is_file():
            pages.append((source_route(readme), title_for(readme)))
    return pages


def heading(title, route, category, intro="", parents=()):
    crumbs = [f'<a href="{rel(route, "index.html")}">Главная</a>']
    crumbs.extend(f'<a href="{rel(route, target)}">{ESC(label)}</a>' for target, label in parents)
    if not parents:
        crumbs.append(ESC(category))
    trail = '<span aria-hidden="true">/</span>'.join(crumbs)
    lead = f'<p class="page-intro">{ESC(intro)}</p>' if intro else ""
    return (f'<nav class="crumb" aria-label="Путь к странице">{trail}</nav>'
            f'<h1 class="page-title">{ESC(title)}</h1>{lead}')


def write(route, value):
    out = DIST / route
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(value, encoding="utf-8")


def on_page(headings):
    if not headings:
        return ""
    links = "".join(f'<a href="#{ident}">{ESC(text)}</a>' for text, ident in headings)
    return f'<aside class="toc"><nav aria-label="На этой странице"><p>На этой странице</p>{links}</nav></aside>'


def chapter_page(path, route, category, intro):
    text = (SNAPSHOT / path).read_text(encoding="utf-8")
    title = title_for(path)
    content, headings = markdown(text, path, route, title, index=True)
    SEARCH.append({"title": title, "group": category, "url": route, "text": intro})
    pager = ""
    if category == "Глава":
        paths = [BOOK / f"{stem}.md" for stem, _, _ in CHAPTERS]
        i = paths.index(path)
        previous = ("Предыдущая глава", paths[i - 1]) if i else ("Книга", BOOK_HOME)
        following = ("Следующая глава", paths[i + 1]) if i + 1 < len(paths) else ("Справочник", EXPERIMENTS)
        pager = '<nav class="pager" aria-label="Следующая и предыдущая глава">' + "".join(
            f'<a href="{source_route(target)}"><span>{label}</span>{ESC(title_for(target))}</a>'
            for label, target in (previous, following)
        ) + "</nav>"
    content = f'{heading(title, route, category, intro)}<article class="prose">{content}</article>{pager}'
    write(route, layout(route, title, content, on_page(headings)))


def material_page(path):
    route = source_route(path)
    source = SNAPSHOT / path
    parents = parent_pages(path)
    if path.suffix == ".md":
        text = source.read_text(encoding="utf-8")
        title = title_for(path)
        SEARCH.append({"title": title, "group": "Материалы", "url": route, "text": ""})
        body, headings = markdown(text, path, route, title, index=True)
        write(route, layout(route, title, heading(title, route, "Материалы", parents=parents) +
              f'<article class="prose">{body}</article>', on_page(headings)))
        return
    asset = rel(route, f"downloads/{path.as_posix()}")
    info = f'<p class="material-path"><code>{ESC(path.as_posix())}</code><a download href="{asset}">Скачать файл</a></p>'
    destination = DIST / "downloads" / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if path.suffix == ".csv":
        with source.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            columns = next(reader, [])
            rows = []
            count = 0
            for count, row in enumerate(reader, 1):
                if count <= 100:
                    rows.append(row)
        cells = lambda entries, tag: "".join(f"<{tag}>{ESC(item)}</{tag}>" for item in entries)
        header = f'<thead><tr>{cells(columns, "th")}</tr></thead>'
        table = "".join(f'<tr>{cells(row, "td")}</tr>' for row in rows)
        body = (f'<p class="file-note">Показано {min(count,100)} из {count} строк. Полная таблица доступна для скачивания.</p>'
                f'<div class="table-wrap" tabindex="0"><table>{header}<tbody>{table}</tbody></table></div>')
    else:
        text = source.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            lines = text.splitlines()
            shown = "\n\n".join(json.dumps(json.loads(line), indent=2, ensure_ascii=False) for line in lines[:3])
            body = f'<p class="file-note">Показано {min(len(lines),3)} из {len(lines)} записей.</p>'
        elif path.suffix == ".log":
            lines = text.splitlines()
            shown = "\n".join(lines[-100:])
            body = f'<p class="file-note">Последние {min(len(lines), 100)} из {len(lines)} строк. Полный журнал доступен для скачивания.</p>'
        else:
            shown, body = text, ""
        body += f'<pre><code>{ESC(shown)}</code></pre>'
    SEARCH.append({"title": path.name, "group": parents[-1][1] if parents else "Файлы", "url": route, "text": path.as_posix()})
    content = heading(path.name, route, "Материалы", parents=parents) + info + f'<article class="prose">{body}</article>'
    write(route, layout(route, path.name, content))


def directory_page(path, title):
    route = source_route(path)
    parents = parent_pages(path)
    files = sorted(file.relative_to(SNAPSHOT) for file in (SNAPSHOT / path).iterdir() if file.is_file())
    items = "".join(f'<li><a href="{rel(route, source_route(file))}">{ESC(file.name)}</a></li>' for file in files)
    SEARCH.append({"title": title, "group": "Файлы", "url": route, "text": path.as_posix()})
    content = heading(title, route, "Файлы", parents=parents)
    write(route, layout(route, title, content + f'<article class="prose"><ul class="file-list">{items}</ul></article>'))


def notebook_page(path):
    route, intro, chapter, _ = NOTEBOOKS[path]
    title = notebook_title(path)
    source = SNAPSHOT / path
    notebook = read_notebook(source)
    destination = DIST / "downloads" / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    sections, toc = [], []
    ids = set()
    caption = title
    asset_dir = Path("assets/notebook") / Path(route).stem
    (DIST / asset_dir).mkdir(parents=True, exist_ok=True)
    cells = notebook["cells"] if path == EDA_NOTEBOOK else notebook["cells"][1:]
    for cell_number, cell in enumerate(cells, 1):
        body = "".join(cell.get("source", []))
        if cell["cell_type"] == "markdown":
            rendered, headings = markdown(body, path, route, title, ids=ids)
            labels = re.findall(r"^#{2,6} (.+)$", body, re.M)
            if labels:
                caption = labels[-1]
            toc.extend(headings)
            sections.append(rendered)
        elif cell["cell_type"] == "code":
            sections.append(f"<details class='notebook-code'><summary>Код ячейки</summary><pre><code>{ESC(body)}</code></pre></details>")
            for index, output in enumerate(cell.get("outputs", []), 1):
                data = output.get("data", {})
                if "image/png" in data:
                    asset = asset_dir / f"cell-{cell_number}-{index}.png"
                    (DIST / asset).write_bytes(base64.b64decode("".join(data["image/png"])))
                    sections.append(f'<img src="{rel(route, asset.as_posix())}" alt="{ESC(caption)}" loading="lazy">')
                else:
                    value = "".join(data.get("text/plain", output.get("text", []))).strip()
                    if value:
                        sections.append(f"<pre class='notebook-output'><code>{ESC(value)}</code></pre>")
    SEARCH.append({"title": title, "group": "Ноутбук", "url": route, "text": intro})
    download = rel(route, f"downloads/{path.as_posix()}")
    actions = (f'<nav class="material-path" aria-label="Действия с ноутбуком">'
               f'<a download href="{download}">Скачать .ipynb</a>'
               f'<a href="{chapter}">Глава книги</a></nav>')
    content_html = (heading(title, route, "Ноутбук", intro, parents=(("notebooks.html", "Ноутбуки"),)) + actions
                    + '<article class="prose">' + "".join(sections) + "</article>")
    write(route, layout(route, title, content_html, on_page(toc)))


def notebooks_index():
    route, title = "notebooks.html", "Ноутбуки"
    intro = "Откройте расчёты и сохранённый вывод в браузере или скачайте .ipynb для Jupyter."
    cards = "".join(
        f'<a class="chapter-card" href="{target}"><div class="card-icon"><i class="nav-icon {icon}" aria-hidden="true"></i></div>'
        f'<div><h2>{ESC(notebook_title(path))}</h2><p>{ESC(summary)}</p></div><i class="chevron" aria-hidden="true"></i></a>'
        for path, (target, summary, _, icon) in NOTEBOOKS.items()
    )
    SEARCH.append({"title": title, "group": "Справочник", "url": route, "text": intro})
    write(route, layout(route, title, heading(title, route, "Справочник", intro)
          + f'<div class="chapter-grid notebook-grid">{cards}</div>'))


def home_page():
    card = "".join(
        f'<a class="chapter-card" href="{stem}.html"><div class="card-icon"><i class="nav-icon {icon}" aria-hidden="true"></i></div>'
        f'<div><h3>{ESC(title_for(BOOK / f"{stem}.md"))}</h3><p>{ESC(summary)}</p></div><i class="chevron" aria-hidden="true"></i></a>'
        for stem, summary, icon in CHAPTERS
    )
    template = (SITE / "ui" / "home.html").read_text(encoding="utf-8")
    title = title_for(BOOK_HOME)
    page = (template.replace("{{chapters}}", card)
            .replace("{{book_title}}", ESC(title)).replace("{{experiments_title}}", ESC(title_for(EXPERIMENTS))))
    SEARCH.append({"title": title, "group": "Книга", "url": "index.html", "text": ""})
    write("index.html", layout("index.html", title, page, class_name="overview"))


def build():
    DIST.mkdir(exist_ok=True)
    (DIST / ".nojekyll").touch()
    for file in ("site.css", "site.js", "documentation-map.js"):
        out = DIST / "ui" / file
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SITE / "ui" / file, out)
    for path in sorted(SNAPSHOT.rglob("*")):
        if not path.is_file():
            continue
        relpath = path.relative_to(SNAPSHOT)
        if path.suffix.lstrip(".") in FIGURES:
            out = DIST / source_route(relpath)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
        elif relpath not in DOC_ROUTES and relpath not in NOTEBOOKS and relpath.name != "documentation-map.json":
            material_page(relpath)
    home_page()
    for stem, summary, _ in CHAPTERS:
        path = BOOK / f"{stem}.md"
        chapter_page(path, DOC_ROUTES[path], "Глава", summary)
    for path in (EXPERIMENTS, PROJECT_GUIDE, CONTRIBUTING):
        chapter_page(path, DOC_ROUTES[path], "Справочник", "")
    for path, title in DIRECTORY_TITLES.items():
        directory_page(path, title)
    notebooks_index()
    documentation_map()
    for path in NOTEBOOKS:
        notebook_page(path)
    payload = json.dumps(SEARCH, ensure_ascii=False, separators=(",", ":"))
    write("ui/search-index.js", f"window.atlasSearchIndex = {payload};\n")


def documentation_map():
    route, title = "documentation-map.html", "Граф документации"
    graph = (SNAPSHOT / "documentation-map.json").read_text(encoding="utf-8")
    write("ui/documentation-map-data.js", f"window.atlasDocumentationGraph = {graph};\n")
    template = (SITE / "ui" / route).read_text(encoding="utf-8")
    content = heading(title, route, "Справочник") + template
    SEARCH.append({"title": title, "group": "Справочник", "url": route, "text": "Markdown, входящие и исходящие ссылки"})
    write(route, layout(route, title, content, class_name="documentation-map"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Refresh curated content from the project checkout")
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    args = parser.parse_args()
    if args.refresh:
        refresh(args.project_root.resolve())
    build()
