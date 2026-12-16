/* Browser acceptance for the built community documentation. Requires Playwright. */
'use strict';
const fs = require('fs');
const path = require('path');
const http = require('http');
const args = Object.fromEntries(process.argv.slice(2).reduce((out, item, i, all) => {
  if (item.startsWith('--')) out.push([item.slice(2), all[i + 1]]);
  return out;
}, []));
if (!args.module || !args.browser || !args.site || !args.output) {
  throw new Error('Required: --module PLAYWRIGHT --browser CHROMIUM --site SITE --output DIRECTORY');
}
const { chromium } = require(path.resolve(args.module));
const prefix = process.env.METIS_SITE_PREFIX || '/MetisCraft/';
const site = path.resolve(args.site), output = path.resolve(args.output);
fs.mkdirSync(output, { recursive: true });
const types = {'.html':'text/html', '.js':'application/javascript', '.css':'text/css', '.svg':'image/svg+xml', '.png':'image/png', '.webp':'image/webp', '.woff2':'font/woff2', '.woff':'font/woff', '.ttf':'font/ttf', '.json':'application/json', '.pdf':'application/pdf', '.tex':'text/plain'};
const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (!url.pathname.startsWith(prefix)) { res.writeHead(404).end(); return; }
  let target = path.resolve(site, decodeURIComponent(url.pathname.slice(prefix.length)));
  if (!target.startsWith(site + path.sep) && target !== site) {res.writeHead(403).end();return;}
  if (fs.existsSync(target) && fs.statSync(target).isDirectory()) target = path.join(target,'index.html');
  if (!fs.existsSync(target)) {res.writeHead(404).end();return;}
  res.writeHead(200, {'Content-Type': types[path.extname(target)] || 'application/octet-stream'});
  fs.createReadStream(target).pipe(res);
});
const report = { pages: [], layouts: [], interactions: [], failures: [], externalRequests: [] };
const widths = [1440, 768, 390];
function ensure(ok, detail) { if (!ok) report.failures.push(detail); }
(async () => {
  let browser;
  try {
    await new Promise(resolve => server.listen(0,'127.0.0.1',resolve));
    const origin = 'http://127.0.0.1:' + server.address().port;
    browser = await chromium.launch({executablePath:path.resolve(args.browser),args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu']});
    const context = await browser.newContext({viewport:{width:1440,height:1080},permissions:['clipboard-read','clipboard-write']});
    await context.route('**/*', route => {
      const url = route.request().url();
      if (url.startsWith(origin) || url.startsWith('data:') || url.startsWith('blob:')) return route.continue();
      report.externalRequests.push(url); return route.abort();
    });
    const page = await context.newPage();
    page.on('pageerror', e => report.failures.push('pageerror: '+e.message));
    const mapText = fs.readFileSync(path.join(site,'assets/language-map.js'),'utf8');
    const mapping = JSON.parse(mapText.slice(mapText.indexOf('=')+1).trim().replace(/;$/,''));
    async function go(route) {
      const response=await page.goto(origin+route,{waitUntil:'load'});
      ensure(response.status()===200,route+' HTTP '+response.status());
      await page.waitForFunction(()=>window.renderMetisMath && document.querySelector('.md-content'));
      await page.evaluate(()=>window.renderMetisMath());
      await page.evaluate(()=>document.fonts.ready);
    }
    async function selectPalette(scheme) {
      const palette = page.locator('form[data-md-component="palette"]');
      const current = palette.locator('label:not([hidden])');
      // The visible control advances to the next native radio (System, Dark, Light).
      for (let i = 0; i < 3; i++) {
        const selected = await current.evaluate(label => label.previousElementSibling.dataset.mdColorScheme);
        if (selected === scheme) return;
        await current.click();
        await page.waitForFunction(last =>
          document.querySelector('[data-md-component="palette"] label:not([hidden])')
            ?.previousElementSibling.dataset.mdColorScheme !== last, selected);
      }
      throw new Error('Failed to select palette ' + scheme);
    }
    async function theme(mode) {
      await selectPalette(mode);
      await page.waitForFunction(m => document.body.dataset.mdColorScheme === m, mode);
      await page.waitForFunction(m =>
        document.querySelector('link[rel="icon"]').href.includes(m === 'slate' ? 'mark-dark.svg' : 'mark-light.svg'), mode);
    }
    // 用归档数据独立核对首页题数、分母和差值。Check home counts against archived runs.
    const models = JSON.parse(fs.readFileSync(
      path.join(site, 'assets/recipes/banking77_jevlike/results.json'), 'utf8'
    )).models;
    async function checkHome(lang) {
      const study = page.locator('[data-paired-results]');
      const variants = ['original', 'reordered', 'new_distractors', 'expanded', 'paraphrased', 'criteria_swapped'];
      const radios = study.locator('input[name="home-variant"]');
      const label = lang + ' home';
      ensure(await page.locator('.home-hero .home-specimen').isVisible() &&
        await page.locator('.home-hero + .home-actions a').count() === 3,
        label + ' opens with the case followed by three sections');
      ensure(await page.locator('.home-views, [data-commands]').count() === 0,
        label + ' no design switcher or command picker');
      ensure(await study.isVisible() && await radios.count() === variants.length &&
        await radios.nth(4).isChecked(), label + ' default paraphrase chart');
      for (const i of [4, 0, 1, 2, 3, 5]) {
        if (i !== 4) await radios.nth(i).press('Space');
        const rows = await study.locator('.paired-row').evaluateAll(nodes =>
          nodes.map(row => Array.from(row.children, cell => cell.textContent.trim())));
        ensure(rows.length === 3 && ['tev1', 'jevforge', 'kev'].every((name, j) => {
          const { messages, variants: results } = models[name];
          const count = results[variants[i]].correct;
          const delta = count - results.original.correct;
          return rows[j][0].toLowerCase() === name && rows[j][2] === count + ' / ' + messages &&
            rows[j][3] === (delta > 0 ? '+' : '') + delta;
        }), label + ' counts and deltas for ' + variants[i]);
      }
    }
    // 保持候选身份，逐步改变候选集、顺序、读出和温度。Follow one queue through all four readouts.
    async function checkReadouts(lang) {
      const lab = page.locator('.systemone-lab');
      const security = lab.locator('[data-option="security"]');
      async function verify(scores, tau = 1) {
        const expected = 100 / scores.reduce((sum, z) => sum + Math.exp((z - scores[0]) / tau), 0);
        const mode = await lab.locator('input[name="so-mode"]:checked').inputValue();
        const order = await lab.locator('[data-option]').evaluateAll(rows => rows.map(r => r.dataset.option));
        const matrix = await lab.locator('[data-score]').evaluateAll(rows => rows.map(r => [
          r.dataset.score, ...Array.from(r.querySelectorAll('[role="cell"]'), c => c.textContent)
        ]));
        // 逐行检查可见性，换位后仍按身份对齐。Check each mask row by identity after a swap.
        const mask = order.map((id, i) => [id, ...order.map((_, j) =>
          (mode === 'pairs' ? i === j : mode !== 'list' || j <= i) ? '1' : '0'
        )]);
        ensure(JSON.stringify(matrix) === JSON.stringify(mask), lang + ' visibility for ' + mode);
        const weights = scores.map(z => Math.exp((z - Math.max(...scores)) / tau).toFixed(3));
        const terms = order.map(id => weights[['security', 'payments', 'cards'].indexOf(id)]);
        const expression = await lab.locator('[data-so-probability]').textContent();
        ensure(expression.endsWith(weights[0] + ' / (' + terms.join(' + ') + ') ≈ ' + expected.toFixed(1) + '%'),
          lang + ' weight order and normalization for ' + mode);
        ensure(await lab.locator('[data-option]').count() === scores.length &&
          Number(await security.locator('[data-logit]').textContent()) === scores[0] &&
          await security.locator('[data-p]').textContent() === expected.toFixed(1) + '%',
          lang + ' Security score and probability for ' + mode + ', K=' + scores.length + ', T=' + tau);
      }
      ensure(await lab.isVisible(), lang + ' readout lab visible');
      await verify([2, 1]);
      await lab.locator('#so-add').press('Space');
      await verify([2, 1, 0.5]);
      await lab.locator('#so-swap').press('Space');
      ensure(await lab.locator('[data-option]').first().getAttribute('data-option') === 'payments',
        lang + ' candidate order changes');
      await verify([2, 1, 0.5]);
      await lab.locator('input[value="list"]').press('Space');
      await verify([2.25, 1, 1.25]);
      await lab.locator('input[value="token"]').press('Space');
      await verify([2, 1.875, 0.5]);
      await lab.locator('input[value="pointer"]').press('Space');
      await verify([3.5, 1.75, 0.875]);
      await lab.locator('#so-temperature').press('End');
      await verify([3.5, 1.75, 0.875], 2);
      const projects = page.locator('.so-index li:visible a');
      const total = await projects.count();
      await page.locator('#so-filter').selectOption('pointer');
      ensure((await projects.allTextContents()).sort().join(',') === 'JevAny,Kev',
        lang + ' pointer implementations');
      await page.locator('#so-filter').selectOption('all');
      ensure(total > 2 && await projects.count() === total, lang + ' clear project filter');
    }
    // 先组合三项筛选，再检查空态与浏览器的原生重置。Combine filters, test empty state and native reset.
    async function checkRecipes(lang) {
      const index = page.locator('[data-recipe-index]');
      const visible = index.locator('[data-recipe]:visible');
      const task = index.locator('select[name="task"]');
      ensure(await visible.count() === 12, lang + ' twelve training recipes');
      await task.selectOption('choice');
      await index.locator('select[name="readout"]').selectOption('pointer');
      await index.locator('select[name="evidence"]').selectOption('paired');
      ensure(await visible.count() === 1 && await visible.locator('a[download][href$="/kev.yaml"]').count() === 1,
        lang + ' only the paired Kev recipe matches');
      await task.selectOption('noul');
      ensure(await visible.count() === 0 &&
        await index.locator('output').evaluate(el => el.textContent === el.dataset.empty && !!el.textContent),
        lang + ' empty state for noul with pointer');
      await index.locator('button[type="reset"]').click();
      await visible.first().waitFor();
      ensure(await visible.count() === 12 && await index.locator('select').evaluateAll(
        fields => fields.every(field => field.value === '')), lang + ' reset restores all recipes');
    }
    await page.emulateMedia({colorScheme: 'dark'});
    await go(prefix + 'en/cookbook/');
    await page.waitForFunction(() => document.body.dataset.mdColorScheme === 'slate');
    await page.emulateMedia({colorScheme: 'light'});
    await page.waitForFunction(() => document.body.dataset.mdColorScheme === 'default');
    const automatic = page.locator('input[name="__palette"][data-md-color-scheme="auto"]');
    await automatic.focus();
    await automatic.press('Enter');
    await page.waitForFunction(() => document.body.dataset.mdColorScheme === 'slate');
    await page.reload();
    await page.waitForFunction(() => document.body.dataset.mdColorScheme === 'slate');
    await page.getByRole('button', {name: 'Select language'}).hover();
    await page.locator('a[hreflang="zh"]').click();
    await page.waitForURL(url => url.pathname === prefix + 'zh/cookbook/');
    await page.waitForFunction(() => document.body.dataset.mdColorScheme === 'slate');
    await selectPalette('auto');
    await page.waitForFunction(() => document.body.dataset.mdColorScheme === 'default');
    report.interactions.push('System preference changes, keyboard selection, shared choice on reload and language switch, return to system');
    for (const lang of ['zh', 'en']) {
      const root = prefix + lang + '/';
      await go(root);
      const entrances = await page.locator('.home-actions a').evaluateAll(
        links => links.map(link => new URL(link.href).pathname)
      );
      ensure(JSON.stringify(entrances) === JSON.stringify(
        ['jevlike/', 'metiscraft/', 'cookbook/'].map(section => root + section)
      ), lang + ' home links to the three section entrances in order');
      const shortcuts = await page.locator('.home-shortcuts a').evaluateAll(
        links => links.map(link => new URL(link.href).pathname)
      );
      ensure(JSON.stringify(shortcuts) === JSON.stringify(entrances), lang + ' matching header links');
      const answers = page.locator('.specimen-decisions dd');
      ensure(await answers.count() === 2 && await answers.first().isVisible() &&
        await answers.last().isVisible(), lang + ' both routing decisions are visible');
      await checkHome(lang);
      await page.locator('.md-content a[href*="/jevlike/tev1/#"]').click();
      await page.waitForURL(url => url.pathname === root + 'jevlike/tev1/' && Boolean(url.hash));
      ensure(await page.evaluate(() => Boolean(location.hash &&
        document.getElementById(decodeURIComponent(location.hash.slice(1))))),
        lang + ' Tev1 home link opens the item-level comparison');

      // 从案例首页进入手册选择命令。Open the command picker from the case homepage.
      await go(root);
      await page.locator('.md-content a[href$="metiscraft/#commands"]').click();
      await page.waitForURL(url => url.pathname === root + 'metiscraft/' && url.hash === '#commands');
      const commands = page.locator('[data-commands]');
      ensure(await commands.isVisible(), lang + ' manual commands');
      await commands.locator('select').selectOption('4');
      const code = commands.locator('code');
      ensure((await code.textContent()).includes('--batch-size 4'), lang + ' change batch size');
      await commands.locator('input[value="2"]').press('Space');
      ensure((await code.textContent()).includes('metiscraft report "$RUN/eval/dev.predictions.jsonl"')
        && !(await commands.locator('select').isVisible()), lang + ' report saved predictions');
      await commands.locator('button').click();
      const clip = await page.evaluate(() => navigator.clipboard.readText());
      ensure(clip === await code.textContent(), lang + ' copy command');
      await commands.locator('input[value="0"]').press('Space');
      ensure(await code.textContent() === 'metiscraft config check recipe.yaml', lang + ' check recipe');

      await go(root + 'jevlike/#readout-lab');
      await checkReadouts(lang);
      await page.locator('[data-so-recipes]').click();
      await page.waitForURL(url => url.pathname === root + 'cookbook/' && url.hash === '#recipes');
      ensure(await page.locator('[data-recipe]:visible').count() === 1 &&
        await page.locator('select[name="readout"]').inputValue() === 'pointer',
        lang + ' readout links to matching recipes');
      await page.locator('select[name="task"]').selectOption('choice');
      await page.reload();
      ensure(await page.locator('select[name="task"]').inputValue() === 'choice' &&
        await page.locator('select[name="readout"]').inputValue() === 'pointer',
        lang + ' cookbook filters survive reload');
      await go(root + 'cookbook/');
      await checkRecipes(lang);

      await go(root + 'tensor-analysis/readout-comparison/#candidate-edit');
      const experiment = page.locator('.candidate-edit');
      const recorded = JSON.parse(fs.readFileSync(
        path.join(site, 'assets/docs/examples/candidate-edit.json'), 'utf8'
      ));
      for (const name of ['scalar_pairs', 'scalar_list', 'answer_token']) {
        const radio = experiment.locator('input[value="' + name + '"]');
        await radio.focus();
        await radio.press('Space');
        const displayed = await experiment.locator('[data-score]').allTextContents();
        const expected = recorded.scores[name].delta.map(value => Number(value.toFixed(6)));
        ensure(displayed.length === expected.length && displayed.every((value, i) =>
          Number(value.trim().replace('−', '-')) === expected[i]), lang + ' recorded scores for ' + name);
      }

      await go(root + 'jevlike/candidate-scores/');
      const example = page.locator('.score-experiment');
      const choice = example.locator('[data-probability="choice"]');
      const independent = example.locator('dd').last();
      ensure(await example.isVisible() && await choice.textContent() === '75.0%',
        lang + ' initial choice probability');
      await example.getByRole('slider').press('End');
      ensure(await choice.textContent() === '13.0%' && (await independent.textContent()).trim() === '75.0%',
        lang + ' changing B affects choice A but leaves the independent label fixed');
    }
    report.interactions.push('Three direct section links and interactive score example in both languages');
    report.interactions.push('Home to manual, command selection, batch size, clipboard and recipe check');
    report.interactions.push('Readout lab to filtered recipes and shareable filter state');
    report.interactions.push('Case homepage matches six archived variants and three readouts in each language');
    report.interactions.push('Four teaching readouts, reordered options, temperature and community filter');
    report.interactions.push('Cookbook combined filters, empty results and reset for twelve recipes');
    report.interactions.push('Visible support decisions, Tev1 comparison anchor and keyboard readout selection in both languages');
    for (const route of Object.keys(mapping)) {
      if(['themes','candidate'].includes(args.mode)) continue;
      if(args.mode==='interactions' && !route.includes('/recipes/tev1/')) continue;
      await go(route);
      // Images inside closed notes and below the fold start loading on demand.
      await page.evaluate(async () => {
        const images = [...document.querySelectorAll('.md-content img')];
        for (const image of images) image.loading = 'eager';
        await Promise.allSettled(images.map(image => image.decode()));
      });
      const facts=await page.evaluate(()=>({
        math:document.querySelectorAll('.arithmatex').length,
        failedMath:[...document.querySelectorAll('.arithmatex')].filter(n=>n.dataset.mathRendered!=='true').length,
        missingImages:[...document.querySelectorAll('.md-content img')].filter(n=>!n.complete||!n.naturalWidth).map(n=>n.src),
        language:[...document.querySelectorAll('a[hreflang]')].map(n=>({lang:n.hreflang,path:new URL(n.href).pathname})),
        suffix:/（中文）|\(Chinese\)|\(中文\)/.test(document.querySelector('.md-sidebar--primary').textContent)
      }));
      ensure(!facts.failedMath,route+' failed math '+facts.failedMath);
      ensure(!facts.missingImages.length,route+' missing images '+facts.missingImages.join(','));
      ensure(!facts.suffix,route+' language suffix in navigation');
      for (const [lang, partner] of Object.entries(mapping[route])) ensure(facts.language.some(n=>n.lang===lang&&n.path===partner),route+' missing static language partner '+lang);
      report.pages.push({route,...facts});
    }
    const slugs = ['', 'jevlike/', 'metiscraft/', 'cookbook/', 'tensor-analysis/introduction/'];
    if(args.mode==='candidate') slugs.push('cookbook/first-model/','tensor-analysis/architectures/','tensor-analysis/architectures-token/','tensor-analysis/architectures-structured/','tensor-analysis/architectures-encoders/','reproductions/tev1/');
    else slugs.push('tensor-analysis/','tensor-analysis/answer-token/','tensor-analysis/scalar-heads/','tensor-analysis/training-calibration/','tensor-analysis/readout-comparison/','tensor-analysis/notation/','tensor-analysis/walkthrough/');
    if(!['interactions','themes'].includes(args.mode)) {
    for (const lang of ['en','zh']) for (const width of widths) for (const mode of ['default','slate']) {
      await page.setViewportSize({width,height:1080});
      for (const slug of slugs) {
        const route=prefix+lang+'/'+slug;
        await go(route);await theme(mode);
        await page.evaluate(async()=>{await Promise.all([...document.querySelectorAll('.md-content img')].map(i=>{i.loading='eager';return i.decode();}));});
        const facts=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,images:[...document.querySelectorAll('.md-content img')].every(n=>n.complete&&n.naturalWidth),mathErrors:document.querySelectorAll('.math-render-error').length,logo:document.querySelector('.md-logo img')?.src,favicon:document.querySelector('link[rel="icon"]').href}));
        ensure(facts.scroll<=width+1,route+' horizontal overflow '+width+' '+mode+': '+facts.scroll);
        ensure(facts.images&&!facts.mathErrors,route+' layout image/math failure');
        const file=lang+'-'+(slug.replaceAll('/','-')||'home')+'-'+width+'-'+mode+'.png';
        await page.screenshot({path:path.join(output,file)});
        report.layouts.push({route,width,mode,file,...facts});
      }
    }
    }
    // A stale manual preference must never override the page's actual theme.
    await go(prefix + 'en/cookbook/');
    await page.evaluate(()=>localStorage.setItem('metiscraft.metis-outfit','gown'));
    for(const lang of ['en','zh']) for(const width of widths) {
      await page.setViewportSize({width,height:1080});
      for(const slug of (args.mode==='candidate'?['','first-model/']:['','decision/','first-model/','own-task/'])) {
        const route=prefix+lang+'/cookbook/'+slug;
        let lightGeometry;
        for(const mode of ['default','slate']) {
          await go(route);await theme(mode);
          const expected=mode==='slate'?'dark':'light';
          await page.waitForFunction(t=>[...document.querySelectorAll('[data-metis-theme]')].every(n=>n.dataset.metisTheme===t),expected);
          await page.evaluate(async () => {
            for (const img of document.querySelectorAll('img[data-metis-portrait]')) {
              img.loading = 'eager';
              await img.decode();
            }
          });
          const facts=await page.evaluate(()=>({
            controls:document.querySelectorAll('[data-metis-outfit-choice],.metis-wardrobe-controls').length,
            scroll:document.documentElement.scrollWidth,
            guides:[...document.querySelectorAll('[data-metis-theme]')].map(n=>{
              const img=n.querySelector('img[data-metis-portrait]'),box=img?.getBoundingClientRect(),css=img&&getComputedStyle(img);
              return{theme:n.dataset.metisTheme,src:img?.src,alt:img?.alt,width:box?.width,height:box?.height,fit:css?.objectFit,transform:css?.transform,full:n.querySelector('a[data-metis-full]')?.href};
            })
          }));
          ensure(facts.controls===0,route+' independent outfit control remains');
          ensure(facts.scroll<=width+1,route+' guide overflows '+width+' '+mode);
          ensure(facts.guides.length===1,route+' expected one reading guide');
          const expectedSize=slug?(width<=600?100:120):160;
          for(const guide of facts.guides) {
            ensure(guide.src.endsWith(expected==='dark'?'metis-guide-night.webp':'metis-guide-chibi.webp'),route+' wrong themed portrait');
            ensure(guide.width===expectedSize&&guide.height===expectedSize,route+' unexpected portrait size '+guide.width+'x'+guide.height);
            ensure(guide.fit==='contain'&&guide.transform==='none',route+' portrait crop or scale');
            ensure(guide.full===guide.src.replace(/\.webp$/,'.png')&&Boolean(guide.alt),route+' original link or alt missing');
          }
          const geometry=facts.guides.map(g=>[g.width,g.height]);
          if(mode==='default')lightGeometry=geometry;
          else ensure(JSON.stringify(lightGeometry)===JSON.stringify(geometry),route+' day/night geometry differs');
          const file=lang+'-theme-guide-'+(slug.replaceAll('/','')||'index')+'-'+width+'-'+mode+'.png';
          await page.screenshot({path:path.join(output,file)});
          report.layouts.push({route,width,mode,file,...facts});
        }
      }
    }
    await page.reload({waitUntil:'load'});
    await page.waitForFunction(()=>document.querySelector('[data-metis-theme]')?.dataset.metisTheme==='dark');
    ensure((await page.locator('img[data-metis-portrait]').getAttribute('src')).endsWith('metis-guide-night.webp'),'Theme-only portrait after reload');
    report.interactions.push('Theme-only portraits preserve size at ' + widths.join(', ') + 'px');
    await page.setViewportSize({width:1440,height:1080});
    await go(prefix + 'en/tensor-analysis/scalar-heads/');await theme('default');
    const figure=page.locator('.md-content img[data-figure-ready]').first();
    await figure.scrollIntoViewIfNeeded();await figure.press('Enter');
    ensure(await page.locator('#metis-figure-dialog').evaluate(n=>n.open),'Figure keyboard open');
    for(const mode of ['default','slate']) {
      await page.keyboard.press('Escape');
      await theme(mode);
      await figure.press('Enter');
      const contrast=await page.locator('#metis-figure-dialog button').evaluate(n=>{
        const css=getComputedStyle(n),dialog=getComputedStyle(n.closest('dialog'));
        const rgb=value=>value.match(/[\d.]+/g).slice(0,3).map(Number);
        const luminance=value=>rgb(value).map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((sum,x,i)=>sum+x*[.2126,.7152,.0722][i],0);
        const background=css.backgroundColor==='rgba(0, 0, 0, 0)'?dialog.backgroundColor:css.backgroundColor;
        const a=luminance(css.color),b=luminance(background);
        return(Math.max(a,b)+.05)/(Math.min(a,b)+.05);
      });
      ensure(contrast>=4.5,'Figure close text contrast '+mode+': '+contrast);
    }
    await page.evaluate(()=>document.body.setAttribute('data-md-color-scheme','default'));
    await page.waitForFunction(()=>!document.querySelector('#metis-figure-dialog img').src.includes('.dark.svg'));
    ensure(!(await page.locator('#metis-figure-dialog img').getAttribute('src')).includes('.dark.svg'),'Open figure follows light theme');
    await page.evaluate(()=>document.body.setAttribute('data-md-color-scheme','slate'));
    await page.waitForFunction(()=>document.querySelector('#metis-figure-dialog img').src.includes('.dark.svg'));
    ensure((await page.locator('#metis-figure-dialog img').getAttribute('src')).includes('.dark.svg'),'Open figure follows dark theme');
    const aligned=await figure.evaluate(img=>{const a=img.getBoundingClientRect(),b=img.closest('.md-content__inner').getBoundingClientRect();return Math.abs((a.left+a.width/2)-(b.left+b.width/2))<2;});
    ensure(aligned,'Vector centered in the reading column');
    report.interactions.push('Vector centering and open-modal live theme switch');
    report.interactions.push('Figure close button text is readable in light and dark themes');
    const figUrl=await page.locator('#metis-figure-dialog > a').getAttribute('href');
    ensure((await context.request.get(figUrl)).status()===200,'Figure original resource');
    await page.screenshot({path:path.join(output,'figure-zoom.png')});
    await page.keyboard.press('Escape');
    ensure(!(await page.locator('#metis-figure-dialog').evaluate(n=>n.open)),'Figure Escape close');
    report.interactions.push('Keyboard figure zoom, original SVG, Escape close');
    for (const suffix of ['.svg','.pdf','.tex']) {
      const href=await page.locator('.md-content a[href$="'+suffix+'"]').first().getAttribute('href');
      const response=await context.request.get(new URL(href,page.url()).href);
      ensure(response.status()===200,'Download '+suffix);report.interactions.push('Download '+suffix);
    }
    const copy=page.locator('.md-code__button[data-md-type="copy"]').first();
    await copy.click();
    const copiedTarget=await copy.getAttribute('data-clipboard-target');
    const expectedCode=await page.locator(copiedTarget).textContent();
    const clip=await page.evaluate(()=>navigator.clipboard.readText());ensure(clip.trim()===expectedCode.trim(),'Copy code clipboard');report.interactions.push('Copy code clipboard');
    await page.evaluate(()=>window.scrollTo(0,0));
    await page.getByRole('button',{name:'Select language'}).hover();
    await page.locator('a[hreflang="zh"]').click();
    await page.waitForURL(url=>url.pathname===prefix + 'zh/tensor-analysis/scalar-heads/');report.interactions.push('Same-page language switch');
    for(const anchor of ['记号','①-lm-head-答案-token','③-逐候选标量头','未完成']) {
      await page.goto(origin+prefix + 'zh/readouts/#'+encodeURIComponent(anchor),{waitUntil:'load'});
      await page.waitForURL(url=>url.pathname===prefix + 'zh/tensor-analysis/readout-comparison/');
      ensure(decodeURIComponent(new URL(page.url()).hash.slice(1))===anchor,'Legacy fragment retained '+anchor);
      ensure(await page.evaluate(id=>Boolean(document.getElementById(id)),anchor),'Legacy anchor exists '+anchor);
      report.interactions.push('Legacy anchor '+anchor);
    }
    await go(prefix + 'en/tensor-analysis/answer-token/');
    const search=page.locator('.md-search__button');
    if(await search.count()) await search.click(); else await page.keyboard.press('Control+k');
    await page.waitForTimeout(250);
    const input=page.locator('input[type="search"], .md-search input, dialog input, [role="dialog"] input').first();
    if(await input.count()) {await input.fill('scalar');await page.waitForTimeout(400);await page.waitForTimeout(750);
      const searchFacts=await page.evaluate(()=>{
        function dialogs(root) {let found=[...root.querySelectorAll('dialog,[role=dialog],.md-search')];for(const node of root.querySelectorAll('*'))if(node.shadowRoot)found.push(...dialogs(node.shadowRoot));return found;}
        return {dialogs:dialogs(document).map(n=>({tag:n.tagName,text:n.textContent.slice(0,6000)}))};
      });
      fs.writeFileSync(path.join(output,'search-inspection.json'),JSON.stringify(searchFacts,null,2));
      ensure(searchFacts.dialogs.some(n=>n.text.toLowerCase().includes('scalar')),'Search scalar results');report.interactions.push('Search scalar results');await page.keyboard.press('Escape');}
    else ensure(false,'Search input missing');
    await page.setViewportSize({width:320,height:900});await go(prefix + 'zh/tensor-analysis/scalar-heads/');
    ensure(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'320px overflow');report.interactions.push('320px narrow layout');
    const retina=await browser.newContext({viewport:{width:1440,height:1080},deviceScaleFactor:2});
    await retina.route('**/*',route=>route.request().url().startsWith(origin)?route.continue():route.abort());
    const rp=await retina.newPage();
    await rp.goto(origin+prefix + 'zh/tensor-analysis/answer-token/');
    await rp.waitForFunction(()=>window.renderMetisMath && document.querySelector('.md-content img[data-figure-ready]'));
    const ri=rp.locator('.md-content img[data-figure-ready]').first();await ri.scrollIntoViewIfNeeded();await ri.click();
    ensure(await rp.locator('#metis-figure-dialog').evaluate(n=>n.open),'2x vector enlargement');
    await rp.screenshot({path:path.join(output,'vector-retina-2x.png')});
    report.interactions.push('2x display vector enlargement');await retina.close();
    await context.close();
    report.status=report.failures.length?'fail':'pass';
  } catch(error) {report.status='fail';report.failures.push(error.stack||String(error));}
  finally {if(browser) await browser.close();await new Promise(resolve=>server.close(resolve));fs.writeFileSync(path.join(output,'validation.json'),JSON.stringify(report,null,2)+'\n');}
  console.log(JSON.stringify({status:report.status,pages:report.pages.length,layouts:report.layouts.length,interactions:report.interactions.length,failures:report.failures},null,2));
  if(report.status!=='pass')process.exitCode=1;
})();
