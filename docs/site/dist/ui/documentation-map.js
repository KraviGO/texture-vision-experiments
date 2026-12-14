(() => {
  'use strict';
  const { nodes, edges } = window.atlasDocumentationGraph;
  const svg = document.getElementById('doc-graph');
  const layer = document.getElementById('doc-layer');
  const filter = document.getElementById('doc-filter');
  const detail = document.getElementById('doc-detail');
  const byPath = new Map(nodes.map(node => [node.path, node]));
  const outgoing = new Map(nodes.map(node => [node.path, []]));
  const incoming = new Map(nodes.map(node => [node.path, []]));
  for (const [source, target] of edges) {
    outgoing.get(source).push(target);
    incoming.get(target).push(source);
  }
  const layerNames = { source: 'Основная документация', archive: 'Исходные документы датасетов', snapshot: 'Снимок сайта' };
  const branchNames = { project: 'README и разделы', docs: 'Книга и справочники', reports: 'Отчёты' };
  const layers = ['source', 'archive', 'snapshot'];
  let selected = '';

  function svgElement(tag, attributes = {}) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    return element;
  }

  function text(parent, tag, value) {
    const element = document.createElement(tag);
    element.textContent = value;
    parent.append(element);
    return element;
  }

  function matches(node) {
    const query = filter.value.trim().toLowerCase();
    return (layer.value === 'all' || node.layer === layer.value) &&
      (node.path.toLowerCase().includes(query) || node.title.toLowerCase().includes(query));
  }

  function choose(node) {
    if (!matches(node)) {
      layer.value = node.layer;
      filter.value = '';
    }
    selected = node.path;
    render();
    const active = [...svg.querySelectorAll('[data-path]')].find(item => item.dataset.path === selected);
    active?.focus({ preventScroll: true });
    active?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  function showLinks(label, paths) {
    text(detail, 'h3', `${label} · ${paths.length}`);
    if (!paths.length) return;
    const list = document.createElement('ul');
    for (const path of paths) {
      const row = document.createElement('li');
      const button = text(row, 'button', path);
      button.type = 'button';
      button.addEventListener('click', () => choose(byPath.get(path)));
      list.append(row);
    }
    detail.append(list);
  }

  function renderDetails() {
    detail.replaceChildren();
    const node = byPath.get(selected);
    if (!node) {
      text(detail, 'h2', 'Связи файла');
      text(detail, 'p', 'Выберите узел. Стрелка ведёт от файла со ссылкой к файлу назначения.');
      return;
    }
    text(detail, 'h2', node.title);
    text(detail, 'code', node.path);
    if (node.route) {
      const link = text(detail, 'a', 'Открыть страницу в Атласе');
      link.href = node.route;
    }
    showLinks('Ссылки на этот файл', incoming.get(selected));
    showLinks('Ссылки из этого файла', outgoing.get(selected));
  }

  function render() {
    const visible = nodes.filter(matches);
    if (selected && !visible.some(node => node.path === selected)) selected = '';
    svg.replaceChildren();
    const columns = [];
    for (const kind of layers) {
      for (const branch of Object.keys(branchNames)) {
        const members = visible.filter(node => node.layer === kind && node.branch === branch);
        if (!members.length) continue;
        const caption = kind === 'archive' ? layerNames[kind] :
          layer.value === 'all' ? `${layerNames[kind]} · ${branchNames[branch]}` : branchNames[branch];
        columns.push({ caption, members });
      }
    }
    const columnWidth = 272;
    const cardWidth = 234;
    const step = 46;
    const width = Math.max(400, columns.length * columnWidth + 18);
    const height = Math.max(125, ...columns.map(column => column.members.length * step + 56));
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', width);
    svg.setAttribute('height', height);
    const positions = new Map();
    const definitions = svgElement('defs');
    const arrow = svgElement('marker', { id: 'doc-arrow', viewBox: '0 0 8 8', refX: '7', refY: '4', markerWidth: '6', markerHeight: '6', orient: 'auto' });
    arrow.append(svgElement('path', { d: 'M 0 0 L 8 4 L 0 8 Z' }));
    definitions.append(arrow);
    svg.append(definitions);
    columns.forEach(({ caption, members }, index) => {
      const x = 16 + index * columnWidth;
      const title = svgElement('text', { x, y: 25, class: 'map-column' });
      title.textContent = caption;
      svg.append(title);
      members.forEach((node, row) => positions.set(node.path, { x, y: 38 + row * step }));
    });

    const visibleEdges = edges.filter(([source, target]) => positions.has(source) && positions.has(target));
    for (const [source, target] of visibleEdges) {
      const a = positions.get(source);
      const b = positions.get(target);
      const sameColumn = a.x === b.x;
      const start = a.x + (b.x >= a.x ? cardWidth : 0);
      const end = b.x + (a.x >= b.x ? cardWidth : 0);
      const bend = sameColumn ? start + 24 : (start + end) / 2;
      const related = source === selected || target === selected;
      svg.append(svgElement('path', {
        d: `M ${start} ${a.y + 20} C ${bend} ${a.y + 20}, ${bend} ${b.y + 20}, ${end} ${b.y + 20}`,
        class: related ? 'map-edge highlighted' : 'map-edge',
        ...(related ? { 'marker-end': 'url(#doc-arrow)' } : {}),
      }));
    }

    for (const node of visible) {
      const { x, y } = positions.get(node.path);
      const active = node.path === selected;
      const related = incoming.get(selected)?.includes(node.path) || outgoing.get(selected)?.includes(node.path);
      const group = svgElement('g', {
        tabindex: '0', role: 'button', 'aria-label': `${node.title}. ${node.path}`,
        'aria-pressed': active, class: 'map-node' + (active ? ' active' : related ? ' related' : ''),
        transform: `translate(${x} ${y})`,
      });
      group.dataset.path = node.path;
      const name = svgElement('title');
      name.textContent = `${node.title}\n${node.path}`;
      const path = node.path.replace(/^docs\/site\/content\//, '');
      const short = path.length > 33 ? `…${path.slice(-32)}` : path;
      const label = svgElement('text', { x: 8, y: 16 });
      label.textContent = node.title.length > 29 ? `${node.title.slice(0, 28)}…` : node.title;
      const subline = svgElement('text', { x: 8, y: 30, class: 'map-path' });
      subline.textContent = short;
      group.append(name, svgElement('rect', { width: cardWidth, height: 39, rx: 5 }), label, subline);
      group.addEventListener('click', () => choose(node));
      group.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          choose(node);
        }
      });
      svg.append(group);
    }

    const count = document.getElementById('doc-count');
    count.textContent = visible.length ?
      `На графе ${visible.length} из ${nodes.length} файлов · ${visibleEdges.length} из ${edges.length} связей` :
      'В выбранном слое файлы по этому запросу не найдены.';
    renderDetails();
  }

  layer.addEventListener('change', render);
  filter.addEventListener('input', render);
  document.getElementById('doc-reset').addEventListener('click', () => {
    selected = '';
    layer.value = 'source';
    filter.value = '';
    render();
    filter.focus();
  });
  render();
})();
