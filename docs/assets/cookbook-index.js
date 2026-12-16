// 过滤静态目录，禁用脚本时仍可阅读和下载。Filter the static catalog, keeping all links available offline.
(() => {
  const index = document.querySelector('[data-recipe-index]');
  if (!index) return;
  const form = index.querySelector('form');
  const controls = Array.from(form.querySelectorAll('select'));
  const status = form.querySelector('output');
  const rows = index.querySelectorAll('[data-recipe]');

  // 只还原已声明的筛选项，忽略过期值。Restore only valid, declared filters.
  const url = new URL(location.href);
  for (const field of controls) {
    const value = url.searchParams.get(field.name);
    if ([...field.options].some(o => o.value === value)) field.value = value;
  }

  function filter() {
    let visible = 0;
    for (const row of rows) {
      // 一份配方可能同时支持多类判断。One recipe can cover multiple tasks.
      row.hidden = controls.some(({name, value}) =>
        value && !row.dataset[name].split(' ').includes(value)
      );
      if (!row.hidden) visible++;
    }
    status.textContent = visible ? status.dataset.count.replace('{n}', visible) : status.dataset.empty;
  }

  function languageLinks(url) {
    for (const link of document.querySelectorAll("a[hreflang]")) {
      link.search = url.search;
      link.hash = url.hash;
    }
  }
  function update() {
    filter();
    const url = new URL(location.href);
    for (const {name, value} of controls) {
      if (value) url.searchParams.set(name, value);
      else url.searchParams.delete(name);
    }
    if (url.search) url.hash = "recipes";
    try { history.replaceState(null, "", url); }
    catch { /* 部分浏览器限制本地文件改写地址。Some browsers restrict local file URLs. */ }
    languageLinks(url);
  }
  if (url.hash === "#recipes") languageLinks(url);
  form.addEventListener('change', update);
  // 浏览器完成表单重置后再读取字段。Read native control values after reset.
  form.addEventListener('reset', () => requestAnimationFrame(update));
  window.addEventListener('pageshow', filter);
  filter();
  form.hidden = false;
})();
