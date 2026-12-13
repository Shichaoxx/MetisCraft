// 过滤静态目录，禁用脚本时仍可阅读和下载。Filter the static catalog, keeping all links available offline.
(() => {
  const index = document.querySelector('[data-recipe-index]');
  if (!index) return;
  const form = index.querySelector('form');
  const controls = Array.from(form.querySelectorAll('select'));
  const status = form.querySelector('output');
  const rows = index.querySelectorAll('[data-recipe]');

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

  form.addEventListener('change', filter);
  // 浏览器完成表单重置后再读取字段。Read native control values after reset.
  form.addEventListener('reset', () => requestAnimationFrame(filter));
  window.addEventListener('pageshow', filter);
  filter();
  form.hidden = false;
})();
