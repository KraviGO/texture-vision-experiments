const root = document.documentElement.dataset.root;
const dialog = document.querySelector(".search-dialog");
const input = document.querySelector("#search-input");
const resultList = document.querySelector(".search-results");
const note = document.querySelector(".search-note");
const searchButton = document.querySelector(".search-button");
const menuButton = document.querySelector(".menu-button");
const shade = document.querySelector(".shade");
const suggestions = [
  "materials/docs/reference/README.html",
  "materials/reports/README.html",
  "notebooks.html",
  "experiments.html"
].map((url) => (window.atlasSearchIndex ?? []).find((record) => record.url === url)).filter(Boolean);

function normalize(value) {
  return value.toLocaleLowerCase("ru").replaceAll("ё", "е").replaceAll("–", "-").trim();
}

function search(query) {
  const tokens = normalize(query).split(/\s+/).filter(Boolean);
  if (!tokens.length) return suggestions;
  return (window.atlasSearchIndex ?? []).flatMap((record) => {
    const title = normalize(record.title);
    const group = normalize(record.group);
    const excerpt = normalize(record.text);
    if (!tokens.every((token) => title.includes(token) || group.includes(token) || excerpt.includes(token))) return [];
    const score = tokens.reduce((sum, token) => sum + (title.includes(token) ? 5 : group.includes(token) ? 2 : 1), 0);
    return [{ record, score }];
  }).sort((a, b) => b.score - a.score).slice(0, 12).map(({ record }) => record);
}

function showResults() {
  const matches = search(input.value);
  const links = matches.map((record) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    const title = document.createElement("strong");
    const group = document.createElement("small");
    link.href = `${root}/${record.url}`;
    title.textContent = record.title;
    group.textContent = record.group;
    link.append(title, group);
    link.addEventListener("click", () => dialog.close());
    item.append(link);
    return item;
  });
  resultList.replaceChildren(...links);
  note.textContent = input.value.trim() ? (matches.length ? `Найдено: ${matches.length}` : "По этому запросу ничего не найдено.") : "Быстрые переходы";
}

function openSearch() {
  if (!dialog.open) dialog.showModal();
  showResults();
  input.focus();
}

function setMenu(open) {
  document.body.classList.toggle("menu-open", open);
  menuButton.setAttribute("aria-expanded", String(open));
  shade.hidden = !open;
}

input.addEventListener("input", showResults);
input.addEventListener("keydown", (event) => {
  const first = resultList.querySelector("a");
  if (first && event.key === "ArrowDown") {
    event.preventDefault();
    first.focus();
  } else if (first && event.key === "Enter") {
    event.preventDefault();
    first.click();
  }
});
searchButton.addEventListener("click", openSearch);
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});
menuButton.addEventListener("click", () => setMenu(menuButton.getAttribute("aria-expanded") !== "true"));
shade.addEventListener("click", () => { setMenu(false); menuButton.focus(); });
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && document.body.classList.contains("menu-open") && !dialog.open) {
    setMenu(false);
    menuButton.focus();
  }
  if ((event.key === "/" && !event.target.matches("input,textarea,[contenteditable]")) ||
      (event.key.toLowerCase() === "k" && (event.ctrlKey || event.metaKey))) {
    event.preventDefault();
    openSearch();
  }
});
window.matchMedia("(min-width: 851px)").addEventListener("change", (event) => {
  if (event.matches) setMenu(false);
});
const toc = document.querySelector(".toc nav");
if (toc) {
  const mobile = document.createElement("details");
  mobile.className = "mobile-toc";
  const label = document.createElement("summary");
  label.textContent = "На этой странице";
  mobile.append(label, ...Array.from(toc.querySelectorAll("a"), (link) => link.cloneNode(true)));
  mobile.addEventListener("click", (event) => {
    if (event.target.closest("a")) mobile.open = false;
  });
  document.querySelector(".prose").before(mobile);
  function highlightHeading() {
    const links = Array.from(toc.querySelectorAll("a"));
    const hash = decodeURIComponent(location.hash.slice(1));
    links.forEach((link) => {
      if (link.getAttribute("href") === `#${hash}`) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  highlightHeading();
  window.addEventListener("hashchange", highlightHeading);
}
