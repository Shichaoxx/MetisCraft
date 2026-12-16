// 只生成可复制的命令，不在浏览器执行。Generate copyable commands without running them.
(() => {
  const box = document.querySelector("[data-commands]");
  if (!box) return;
  const zh = document.documentElement.lang.startsWith("zh");
  const copy = (cn, en) => zh ? cn : en;
  const steps = [
    [copy("检查配方", "Check"), "metiscraft config check recipe.yaml",
      copy("先导入数据并准备基座。检查通过后会显示数据版本和基座哈希。",
           "Import the data and prepare the base first. Check the dataset version and base hash.")],
    [copy("批量预测", "Predict"), 'metiscraft predict "$RUN/artifact" records.jsonl',
      copy("将 RUN 设为运行目录。结果按输入顺序写入 predictions.jsonl。",
           "Set RUN to your run directory. Results keep input order in predictions.jsonl.")],
    [copy("分析误判", "Report"), 'metiscraft report "$RUN/eval/dev.predictions.jsonl" \\\n  --output classes.json',
      copy("将 RUN 设为运行目录。从开发集逐题记录统计误判，无需加载模型。",
           "Set RUN to your run directory. Inspect dev errors without loading a model.")]
  ];
  const action = copy("复制命令", "Copy command");
  box.innerHTML = `
    <fieldset aria-label="${copy("选择操作", "Choose an action")}">
      ${steps.map(([name], i) => `<label><input type="radio" name="operation" value="${i}"
        ${i === 1 ? "checked" : ""}><span>${name}</span></label>`).join("")}
    </fieldset>
    <div class="command-screen">
      <div><span>MetisCraft · 0.2.0rc1</span><button type="button">${action}</button></div>
      <code aria-live="polite"></code>
    </div>
    <label class="command-batch">${copy("每批题数", "Questions per batch")}
      <select>${[1, 2, 4, 8, 16, 32].map(n => `<option ${n === 8 ? "selected" : ""}>${n}</option>`).join("")}</select>
    </label>
    <p></p>`;
  const button = box.querySelector("button");
  const code = box.querySelector("code");
  const size = box.querySelector("select");
  function render() {
    const i = Number(box.querySelector("input:checked").value);
    const suffix = i === 1 ? ` \\\n  --batch-size ${size.value} --output predictions.jsonl` : "";
    code.textContent = steps[i][1] + suffix;
    size.parentElement.hidden = i !== 1;
    box.querySelector("p").textContent = steps[i][2];
    button.textContent = action;
  }
  box.addEventListener("change", render);
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = copy("已复制", "Copied");
    } catch {
      window.getSelection().selectAllChildren(code);
      button.textContent = copy("请手动复制", "Copy selection");
    }
  });
  render();
  box.hidden = false;
})();
