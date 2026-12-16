(function () {
  "use strict";
  const brandDirectory = new URL("docs/visuals/figures/", document.currentScript.src);
  function isDarkTheme() {
    const scheme = document.body?.getAttribute("data-md-color-scheme") || document.documentElement.getAttribute("data-md-color-scheme");
    if (scheme) return scheme === "slate";
    const theme = document.documentElement.getAttribute("data-theme") || document.body?.getAttribute("data-theme");
    if (theme === "dark" || theme === "light") return theme === "dark";
    if (document.documentElement.classList.contains("dark")) return true;
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function syncBrand() {
    const dark = isDarkTheme();
    const src = new URL(dark ? "mark-dark.svg" : "mark-light.svg", brandDirectory).href;
    document.querySelectorAll(".md-logo img").forEach(function (img) { img.src = src; });
    document.querySelectorAll('link[rel~="icon"]').forEach(function (icon) { icon.href = src; });
  }
  function syncPortraits() {
    const theme = isDarkTheme() ? "dark" : "light";
    document.querySelectorAll("[data-metis-theme]").forEach(function (guide) {
      const src = guide.getAttribute("data-metis-" + theme + "-src");
      const alt = guide.getAttribute("data-metis-" + theme + "-alt");
      if (!src || !alt) return;
      guide.dataset.metisTheme = theme;
      guide.querySelectorAll("img[data-metis-portrait]").forEach(function (portrait) {
        if (portrait.getAttribute("src") !== src) portrait.setAttribute("src", src);
        portrait.alt = alt;
      });
      guide.querySelectorAll("a[data-metis-full]").forEach(function (link) { link.setAttribute("href", guide.getAttribute("data-metis-" + theme + "-full-src") || src); });
    });
  }
  function syncAppearance() { syncBrand(); syncPortraits(); window.MetisFigures?.sync(document, isDarkTheme()); }
  function syncNavigation() {
    const nav = document.querySelector('.md-sidebar--primary .md-nav--primary');
    if (!nav) return;
    const current = nav.querySelector('a.md-nav__link--active[href]');
    nav.querySelectorAll('a[aria-current="page"]').forEach(function (link) {
      if (link !== current) link.removeAttribute('aria-current');
    });
    if (current) current.setAttribute('aria-current', 'page');
    nav.querySelectorAll(':scope > .md-nav__list > .md-nav__item').forEach(function (section) {
      const heading = section.querySelector(':scope > label.md-nav__link');
      const text = heading?.querySelector('.md-ellipsis');
      if (!text) return;
      if (!text.querySelector('.metis-nav-number')) {
        const parts = text.textContent.trim().replace(/\s+/g, ' ').match(/^(\d+)\.\s+(.+)$/);
        if (!parts) return;
        const number = document.createElement('span');
        number.className = 'metis-nav-number';
        number.textContent = parts[1] + '.';
        const title = document.createElement('span');
        title.className = 'metis-nav-title';
        title.textContent = parts[2];
        text.replaceChildren(number, title);
        section.dataset.metisSection = parts[1];
      }
      section.classList.add('metis-nav-section');
      heading.classList.add('metis-nav-heading');
      section.classList.toggle('metis-nav-current', Boolean(current && section.contains(current)));
    });
    nav.dataset.metisNavigation = 'ready';
  }
  // 译文标题不同，优先匹配稳定锚点，再按章内比例恢复位置。
  // Match shared anchors first, otherwise keep the relative position in the chapter.
  function readingPosition(restore) {
    const titles = [...document.querySelectorAll(".md-content h2[id]")];
    if (!titles.length) return;
    const top = (el) => el ? el.getBoundingClientRect().top + scrollY : document.body.scrollHeight;
    if (restore) {
      const i = titles.findIndex(h => h.id === restore.id);
      const index = i >= 0 ? i : restore.index;
      if (titles[index]) {
        const start = top(titles[index]);
        window.scrollTo(0, start + restore.offset * (top(titles[index + 1]) - start) - 90);
      } else window.scrollTo(0, document.body.scrollHeight * restore.fraction);
      return;
    }
    const index = titles.filter(h => top(h) <= scrollY + 90).length - 1;
    if (index < 0) return;
    const start = top(titles[index]);
    return {index, id: titles[index].id, fraction: scrollY / document.body.scrollHeight,
      offset: Math.min(1, (scrollY + 90 - start) / Math.max(1, top(titles[index + 1]) - start))};
  }
  function hydrate() {
    syncAppearance();
    syncNavigation();
    const links = (window.METIS_DOCUMENTATION_LANGUAGES || {})[location.pathname];
    if (links) {
      document.querySelectorAll(".md-select a, a[hreflang]").forEach(function (anchor) {
        const lang = anchor.getAttribute("hreflang") || (anchor.getAttribute("href") || "").match(/\/(en|zh)\//)?.[1];
        if (links[lang]) {
          const paired = new URL(links[lang], location.href);
          // 只保留配方目录筛选。Preserve only recipe filters.
          for (const key of ["task", "readout", "evidence"]) {
            const value = new URLSearchParams(location.search).get(key);
            if (value) paired.searchParams.set(key, value);
          }
          if (location.hash === "#recipes") paired.hash = "recipes";
          anchor.href = paired;
          // The policy already resolves the exact paired page. Native navigation
          // avoids Zensical interpreting this page URL as a language-site root.
          anchor.setAttribute("target", "_self");
          anchor.onclick = (event) => {
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            try {
              sessionStorage.setItem("metis-reading", JSON.stringify({
                path: links[lang], at: Date.now(), position: readingPosition()
              }));
            } catch { /* 隐私模式下正常跳转。Navigation still works without storage. */ }
          };
        }
      });
    }
    try {
      const state = JSON.parse(sessionStorage.getItem("metis-reading"));
      sessionStorage.removeItem("metis-reading");
      if (state?.path === location.pathname && state.position && !location.hash && Date.now() - state.at < 30000) {
        const restore = () => requestAnimationFrame(() => readingPosition(state.position));
        if (document.readyState === "complete") restore();
        else window.addEventListener("load", restore, {once: true});
      }
    } catch { /* 忽略过期记录。Ignore invalid saved state. */ }
    if (window.renderMetisMath) window.renderMetisMath();
    document.querySelectorAll(".md-typeset img[src$='.svg'], .md-typeset img[src*='/tensor-analysis/']").forEach(function (img) {
      if (img.dataset.figureReady) return;
      img.dataset.figureReady = "true";
      img.tabIndex = 0;
      img.setAttribute("role", "button");
      const zh = document.documentElement.lang.startsWith("zh");
      img.setAttribute("aria-label", (zh ? "放大图示：" : "Enlarge figure: ") + img.alt);
      img.addEventListener("click", function () { showFigure(img); });
      img.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); showFigure(img); }
      });
      // 在窄屏下为可缩放矢量图追加轻量提示，不干扰图片居中对齐 / Subtle mobile tap-to-enlarge cue
      const anchor = img.closest("picture") || img;
      if (!anchor.nextElementSibling?.classList.contains("metis-figure-hint")) {
        const hint = document.createElement("span");
        hint.className = "metis-figure-hint";
        hint.setAttribute("aria-hidden", "true");
        hint.textContent = zh ? "点击图示可放大查看细节" : "Tap figure to enlarge";
        anchor.insertAdjacentElement("afterend", hint);
      }
    });
    // 移动端点击目录项后自动收起本页目录 / Collapse mobile in-flow TOC after choosing a heading
    const tocToggle = document.getElementById("__toc");
    if (tocToggle && !tocToggle.dataset.metisTocBound) {
      tocToggle.dataset.metisTocBound = "true";
      document.querySelectorAll(".md-nav--secondary a[href]").forEach(function (link) {
        link.addEventListener("click", function () { tocToggle.checked = false; });
      });
    }
  }
  function showFigure(img) {
    let dialog = document.getElementById("metis-figure-dialog");
    const zh = document.documentElement.lang.startsWith("zh");
    if (!dialog) {
      dialog = document.createElement("dialog");
      dialog.id = "metis-figure-dialog";
      dialog.innerHTML = '<div class="figure-toolbar"><strong></strong><button type="button"></button></div><div class="figure-canvas"><img alt=""></div><a target="_blank" rel="noopener"></a>';
      dialog.querySelector("button").onclick = function () { dialog.close(); };
      dialog.addEventListener("click", function (event) { if (event.target === dialog) dialog.close(); });
      document.body.appendChild(dialog);
    }
    dialog.querySelector("strong").textContent = img.alt;
    const close = dialog.querySelector("button");
    close.textContent = zh ? "关闭 ×" : "Close ×";
    const enlarged = dialog.querySelector("img");
    enlarged.src = img.currentSrc || img.src;
    enlarged.alt = img.alt;
    enlarged.dataset.figureTheme = img.dataset.figureTheme || (isDarkTheme() ? "dark" : "light");
    const original = dialog.querySelector("a");
    original.dataset.figureOriginal = "true";
    original.href = enlarged.src;
    original.textContent = zh ? "在新标签页查看原尺寸 ↗" : "Open original size in a new tab ↗";
    dialog.showModal();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", hydrate); else hydrate();
  if (typeof document$ !== "undefined") document$.subscribe(hydrate);
  const themeObserver = new MutationObserver(syncAppearance);
  const themeAttributes = {attributes: true, attributeFilter: ["data-md-color-scheme", "data-theme", "class"]};
  themeObserver.observe(document.documentElement, themeAttributes);
  if (document.body) themeObserver.observe(document.body, themeAttributes);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncAppearance);
}());
