// 页面只做教学算术，真实预测见链接的实验记录。Teaching arithmetic only, archived predictions are linked separately.
(() => {
  "use strict";

  function initLab(lab) {
    const copy = (zh, en) => lab.lang === "zh" ? zh : en;
    const queues = {
      security: { label: copy("安全", "Security"), x: 2 },
      payments: { label: copy("支付", "Payments"), x: 1 },
      cards: { label: copy("卡务", "Cards"), x: 0.5 }
    };
    const get = selector => lab.querySelector(selector);
    const temperature = get("#so-temperature");
    const number = value => value.toFixed(3).replace(/0$/, "");
    // 行表示待打分的候选，列按当前顺序编号。Rows are scores, columns follow the current option order.
    function showMatrix(options, visible) {
      const matrix = get(".so-matrix");
      matrix.replaceChildren();
      matrix.style.setProperty("--so-count", options.length);
      function row(label, values, id) {
        const line = document.createElement("div");
        line.setAttribute("role", "row");
        if (id) line.dataset.score = id;
        [label, ...values].forEach((text, i) => {
          const cell = document.createElement("span");
          cell.setAttribute("role", !id ? "columnheader" : i ? "cell" : "rowheader");
          cell.textContent = text;
          if (id && i) cell.dataset.visible = text;
          line.append(cell);
        });
        matrix.append(line);
      }
      row(copy("候选", "Option"), options.map((_, i) => i + 1));
      options.forEach((id, i) => {
        row(`${i + 1} · ${queues[id].label}`, options.map((_, j) => Number(visible(j, i))), id);
      });
    }
    function render() {
      const mode = get("input[name=so-mode]:checked").value;
      // 直接跳到相同读出的配方。Open the cookbook with this readout selected.
      const recipes = get("[data-so-recipes]");
      const modeLabel = get("input[name=so-mode]:checked + span").textContent;
      recipes.textContent = copy("查找「" + modeLabel + "」配方 →", modeLabel + " recipes →");
      const target = new URL(recipes.href);
      target.searchParams.set("readout", mode === "token" ? "answer_token" : mode);
      recipes.href = target;
      const options = ["security", "payments"];
      if (get("#so-swap").checked) options.reverse();
      if (get("#so-add").checked) options.push("cards");

      // 候选身份不随位置变化。Track the queue by ID through reordering.
      const focus = options.indexOf("security");
      const xs = options.map(key => queues[key].x);
      const sum = values => values.reduce((a, b) => a + b, 0);
      const total = sum(xs);
      const count = options.length;
      const paths = {
        token: {
          visible: () => true,
          score: (x, i) => i === 0 ? x + total / 4 : x,
          step: focus === 0 ? `2 + ${total}/4` : "2",
          shape: `H [1,T,D] → LM [1,V] → z [1,${count}]`,
          note: copy(`题末能读到所有候选。这里给第一个答案码加上特征总和的四分之一，即 ${total}/4。`,
            `The last position sees every option. Here the first code gets a quarter of the feature sum, ${total}/4.`)
        },
        list: {
          visible: (column, row) => column <= row,
          score: (x, i) => x + sum(xs.slice(0, i)) / 4,
          step: `2 + ${sum(xs.slice(0, focus))}/4`,
          shape: `H [1,T,D] → gather [1,${count},D] → MLP → z [1,${count}]`,
          note: copy("候选末位只能读到自己和前面的候选。这里加上前面各项特征之和的四分之一。",
            "Each option ends with a view of itself and earlier options. Add a quarter of the earlier feature sum.")
        },
        pairs: {
          visible: (column, row) => column === row,
          score: x => x,
          step: "2",
          shape: `H [${count},T,D] → MLP [${count},1] → z [1,${count}]`,
          note: copy("安全单独成行。其他候选只通过归一化影响它的概率。", "Security has its own row. The other options affect its probability through normalization alone.")
        },
        pointer: {
          visible: () => true,
          score: x => x * total / 2,
          step: `2 × (${total}/2)`,
          shape: `Q [1,1,1] × Kᵀ [1,1,${count}] → z [1,${count}]`,
          note: copy(
            `题末查询看得到所有候选。这里使用一维键和查询，查询值为 ${total / 2}。`,
            `The final query sees all options. The keys and query are one-dimensional, with query ${total / 2}.`
          )
        }
      };
      const path = paths[mode];
      const scores = xs.map(path.score);
      const tau = Number(temperature.value);
      const max = Math.max(...scores);
      const weights = scores.map(z => Math.exp((z - max) / tau));
      const denominator = sum(weights);

      // 分数和概率分栏显示，只有有效候选进入分母。Separate scores from probabilities over valid options.
      get("output").value = tau.toFixed(2);
      get("[data-so-explain]").textContent = path.note;
      get("[data-so-shape]").textContent = path.shape;
      showMatrix(options, path.visible);
      const rows = get("[data-so-rows]");
      rows.replaceChildren();
      options.forEach((id, index) => {
        const label = queues[id].label;
        const row = document.createElement("div");
        row.className = "so-row";
        row.dataset.option = id;
        const p = (100 * weights[index] / denominator).toFixed(1) + "%";
        for (const [key, text] of Object.entries({ label, x: xs[index], logit: number(scores[index]), p })) {
          const cell = document.createElement("span");
          cell.dataset[key] = "";
          cell.textContent = text;
          row.append(cell);
        }
        row.style.setProperty("--so-p", p);
        rows.append(row);
      });
      const visible = options.filter((_, i) => path.visible(i, focus)).map(key => queues[key].label);
      const context = visible.join(copy("、", ", "));
      get("[data-so-step]").textContent = copy(`安全能读到 · ${context}`, `Visible to Security · ${context}`);
      get("[data-so-calc]").textContent = `z(${queues.security.label}) = ${path.step}` +
        (path.step === "2" ? "" : " = " + scores[focus]);
      const terms = weights.map(w => w.toFixed(3));
      const percent = (100 * weights[focus] / denominator).toFixed(1);
      get("[data-so-probability]").textContent =
        `P(${queues.security.label}) ≈ ${terms[focus]} / (${terms.join(" + ")}) ≈ ${percent}%`;
    }

    lab.addEventListener("input", render);
    render();
    lab.hidden = false;
    // 关闭脚本时保留手算表。Keep the worked example open without JavaScript.
    const formulas = document.querySelector(".so-formulas");
    if (formulas) formulas.open = false;
  }

  function initIndex(index) {
    const select = index.querySelector("select");
    const entries = Array.from(index.querySelectorAll("li[data-match]"));
    function update() {
      for (const row of entries) {
        row.hidden = select.value !== "all" && !row.dataset.match.split(" ").includes(select.value);
      }
      index.querySelector("output").value = entries.filter(row => !row.hidden).length + " / " + entries.length;
    }
    select.addEventListener("change", update);
    update();
    index.querySelector(".so-filter").hidden = false;
  }

  function hydrate() {
    const lab = document.querySelector(".systemone-lab[hidden]");
    if (lab) initLab(lab);
    const filter = document.querySelector(".so-index .so-filter[hidden]");
    if (filter) initIndex(filter.closest(".so-index"));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", hydrate);
  else hydrate();
  if (typeof document$ !== "undefined") document$.subscribe(hydrate);
})();
