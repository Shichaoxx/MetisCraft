(() => {
  const actions = document.querySelector(".home-actions");
  if (!actions) return;
  // 滚动时仍可直达三栏，链接沿用正文地址。Keep all three section links within reach.
  const shortcuts = document.createElement("nav");
  shortcuts.setAttribute("aria-label", actions.getAttribute("aria-label"));
  shortcuts.className = "home-shortcuts";
  for (const section of actions.children) {
    const link = document.createElement("a");
    link.href = section.href;
    link.textContent = section.querySelector("strong").textContent;
    link.title = section.querySelector("span").textContent;
    shortcuts.append(link);
  }
  document.querySelector(".md-header__title").after(shortcuts);

  // 配对比较直接读取构建时的实验计数。Use archived counts embedded by the site builder.
  const study = document.querySelector("[data-paired-results]");
  if (!study?.dataset.pairedResults) return;
  const zh = document.documentElement.lang.startsWith("zh");
  const data = JSON.parse(study.dataset.pairedResults);
  const names = zh ? ["原题", "重排", "换干扰项", "扩充", "改写", "说明互换"]
                   : ["Original", "Reorder", "Replace", "Expand", "Reword", "Swap meanings"];
  const choices = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = zh ? "选择对照条件" : "Change the options";
  choices.append(legend);
  const plot = document.createElement("div");
  plot.setAttribute("aria-live", "polite");
  plot.setAttribute("aria-atomic", "true");
  function show(index) {
    plot.replaceChildren();
    for (const [id, name] of Object.entries({tev1: "Tev1", jevforge: "JevForge", kev: "Kev"})) {
      const row = document.createElement("div");
      row.className = "paired-row";
      const label = document.createElement("strong");
      label.textContent = name;
      const count = data[id][index];
      const delta = count - data[id][0];
      const bar = document.createElement("span");
      bar.style.setProperty("--correct", count / 959 * 100 + "%");
      bar.style.setProperty("--baseline", data[id][0] / 959 * 100 + "%");
      const score = document.createElement("span");
      score.textContent = count + " / 959";
      const diff = document.createElement("b");
      diff.textContent = (delta > 0 ? "+" : "") + delta;
      row.append(label, bar, score, diff);
      plot.append(row);
    }
  }
  names.forEach((name, index) => {
    const label = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "home-variant";
    radio.value = index;
    radio.checked = index === 4;
    radio.addEventListener("change", () => show(index));
    label.append(radio, name);
    choices.append(label);
  });
  const key = document.createElement("small");
  key.textContent = zh ? "横条表示答对比例，竖线标出原题成绩。末列为答对题数的变化。"
                       : "Bars show accuracy. Ticks mark the original score. The final column gives the change in correct answers.";
  study.append(choices, plot, key);
  show(4);
  study.hidden = false;
})();
