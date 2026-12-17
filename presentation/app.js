const $ = (selector) => document.querySelector(selector);
const set = (selector, value) => { $(selector).textContent = value; };
const pct = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const num = (value) => Number(value).toLocaleString("en-US");
const auc = (value) => Number(value).toFixed(3);
const cents = (value) => `${(Number(value) * 100).toFixed(1)}¢`;
const dollars = (value) => `$${Number(value).toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
const cap = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const ptext = (value) => (Number(value) < 0.001 ? "p<0.001" : `p=${Number(value).toFixed(3)}`);
const ALPHA = 0.05;
const MODEL_NAMES = {
  consensus: "Consensus (2 of 3)",
  isolation: "Isolation Forest",
  gmm: "Gaussian mixture",
  statistical: "Percentile score",
  logistic: "Logistic regression",
  random_forest: "Random forest",
  xgboost: "XGBoost",
};

function el(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, value));
  if (text !== undefined) node.textContent = text;
  return node;
}

function niceMax(value) {
  const power = 10 ** Math.floor(Math.log10(value));
  const lead = value / power;
  const step = [1, 1.2, 1.6, 2, 2.4, 3.2, 4, 6, 8, 10].find((candidate) => lead <= candidate);
  return step * power;
}

function legend(items) {
  const box = document.createElement("div");
  box.className = "legend";
  items.forEach(([color, label]) => {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = color;
    item.append(swatch, label);
    box.append(item);
  });
  return box;
}

// Vertical grouped bars. series: [{name, color, data, colors?, format?}]
function bars(container, options) {
  const { categories, series, yMax } = options;
  const format = options.format || ((value) => String(value));
  const width = 720;
  const left = 44;
  const right = 10;
  const top = 22;
  const lines = Math.max(1, ...categories.map((name) => String(name).split("\n").length));
  const bottom = 14 + lines * 15;
  const plotH = options.plotH || 270;
  const height = top + plotH + bottom;
  const plotW = width - left - right;
  const scale = (value) => top + plotH - (value / yMax) * plotH;
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  svg.append(el("title", {}, options.title || ""));
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = (yMax * tick) / 4;
    const y = scale(value);
    svg.append(el("line", { x1: left, x2: width - right, y1: y, y2: y, class: tick === 0 ? "axis" : "gridline" }));
    svg.append(el("text", { x: left - 8, y: y + 4, "text-anchor": "end" }, yMax <= 2 ? value.toFixed(2) : String(Math.round(value * 10) / 10)));
  }
  const group = plotW / categories.length;
  const bar = Math.min(38, (group - 20) / series.length);
  series.forEach((item, seriesIndex) => {
    item.data.forEach((value, index) => {
      const x = left + index * group + (group - series.length * bar) / 2 + seriesIndex * bar;
      const y = scale(value);
      const shown = (item.format || format)(value);
      const rect = el("rect", {
        x: x + 1.5,
        y,
        width: bar - 3,
        height: Math.max(0, top + plotH - y),
        rx: 3,
        class: (item.colors && item.colors[index]) || item.color,
      });
      rect.append(el("title", {}, `${String(categories[index]).replace("\n", " ")} · ${item.name}: ${shown}`));
      svg.append(rect);
      svg.append(el("text", { x: x + bar / 2, y: y - 5, "text-anchor": "middle", class: "val" }, shown));
    });
  });
  if (options.ref) {
    const y = scale(options.ref.value);
    svg.append(el("line", { x1: left, x2: width - right, y1: y, y2: y, class: "ref" }));
  }
  categories.forEach((name, index) => {
    String(name).split("\n").forEach((line, lineIndex) => {
      svg.append(el("text", {
        x: left + index * group + group / 2,
        y: top + plotH + 18 + lineIndex * 15,
        "text-anchor": "middle",
        class: "cat",
      }, line));
    });
  });
  const keys = options.legend || series.map((item) => [item.color, item.name]);
  if (options.ref) keys.push(["dash", options.ref.label]);
  container.replaceChildren(svg, legend(keys));
}

// Horizontal bars around zero. rows: [{label, value}]
function divergingBars(container, rows, positive, negative) {
  const width = 720;
  const labelW = 230;
  const right = 60;
  const rowH = 26;
  const top = 6;
  const height = top + rows.length * rowH + 8;
  const span = Math.max(...rows.map((row) => Math.abs(row.value)));
  const plotW = width - labelW - right;
  const zero = labelW + plotW * (span / (2 * span));
  const unit = plotW / (2 * span);
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  rows.forEach((row, index) => {
    const y = top + index * rowH;
    const length = Math.abs(row.value) * unit;
    const up = row.value >= 0;
    svg.append(el("text", { x: labelW - 12, y: y + 17, "text-anchor": "end", class: "feat" }, row.label));
    svg.append(el("rect", { x: up ? zero : zero - length, y: y + 5, width: length, height: rowH - 10, rx: 3, class: up ? "amber" : "slate" }));
    svg.append(el("text", {
      x: up ? zero + length + 6 : zero - length - 6,
      y: y + 17,
      "text-anchor": up ? "start" : "end",
      class: "val",
    }, `${up ? "+" : "−"}${Math.abs(row.value).toFixed(2)}`));
  });
  svg.append(el("line", { x1: zero, x2: zero, y1: top, y2: height - 8, class: "axis" }));
  container.replaceChildren(svg, legend([["amber", positive], ["slate", negative]]));
}

// A field of dots. segments: [{n, cls}]
function dots(container, segments, cols) {
  const total = segments.reduce((sum, segment) => sum + segment.n, 0);
  const cell = 8;
  const rows = Math.ceil(total / cols);
  const svg = el("svg", { viewBox: `0 0 ${cols * cell} ${rows * cell}`, role: "img" });
  svg.style.maxWidth = `${cols * 18}px`;
  let index = 0;
  segments.forEach((segment) => {
    for (let count = 0; count < segment.n; count += 1) {
      svg.append(el("circle", {
        cx: (index % cols) * cell + cell / 2,
        cy: Math.floor(index / cols) * cell + cell / 2,
        r: segment.cls === "off" ? 2.1 : 3,
        class: segment.cls,
      }));
      index += 1;
    }
  });
  container.replaceChildren(svg);
}

function cellNode(tag, value, numeric) {
  const cell = document.createElement(tag);
  if (numeric) cell.classList.add("num");
  if (value !== null && typeof value === "object") {
    if (value.cls) cell.classList.add(...value.cls.split(" ").filter(Boolean));
    if (value.title) cell.title = value.title;
    if (value.pill) {
      const pill = document.createElement("span");
      pill.className = `pill ${value.pill}`;
      pill.textContent = value.text;
      cell.append(pill);
    } else {
      cell.append(value.text);
    }
    if (value.sub) {
      const sub = document.createElement("small");
      sub.textContent = value.sub;
      cell.append(sub);
    }
  } else {
    cell.textContent = value;
  }
  return cell;
}

function fillTable(table, headers, rows, numeric) {
  const thead = document.createElement("thead");
  const head = document.createElement("tr");
  headers.forEach((header, index) => head.append(cellNode("th", header, numeric.includes(index))));
  thead.append(head);
  const body = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    row.forEach((value, index) => tr.append(cellNode("td", value, numeric.includes(index))));
    body.append(tr);
  });
  table.replaceChildren(thead, body);
}

function shortWallet(name, wallet) {
  const text = name || wallet;
  if (/^0x[0-9a-fA-F]{20,}/.test(text)) return { text: `${text.slice(0, 6)}…${text.slice(38, 42)}`, title: text, cls: "mono" };
  return { text, title: wallet, cls: "clip" };
}

function render(report) {
  const categories = report.categories;
  const names = categories.map((row) => cap(row.category));
  const total = (key) => categories.reduce((sum, row) => sum + row[key], 0);
  set("#status", "");

  // Data
  set("#market-count", num(total("listed_markets")));
  set("#fill-count", num(total("buy_fills")));
  set("#scored-count", num(total("scored_purchases")));
  set("#flag-count", num(total("consensus_flags")));
  bars($("#corpus-chart"), {
    categories: names,
    series: [{ name: "Scored purchases, thousands", color: "blue", data: categories.map((row) => row.scored_purchases / 1000) }],
    yMax: niceMax(Math.max(...categories.map((row) => row.scored_purchases / 1000))),
    format: (value) => `${Math.round(value)}k`,
  });
  fillTable(
    $("#corpus"),
    ["Category", "Markets", "Buy fills", "Scored purchases", "Consensus flags"],
    categories.map((row, index) => [names[index], num(row.listed_markets), num(row.buy_fills), num(row.scored_purchases), num(row.consensus_flags)]),
    [1, 2, 3, 4],
  );

  // 1. Named wallets: frozen holdout
  const holdout = report.named_wallets.holdout;
  const train = holdout.train.metrics;
  const test = holdout.test.metrics;
  const signed = holdout.signed_off ? "signed off" : "not signed off";
  set("#card-train", auc(train.roc_auc));
  set("#card-test", auc(test.roc_auc));
  set("#holdout-train-auc", auc(train.roc_auc));
  set("#holdout-test-auc", auc(test.roc_auc));
  set("#holdout-train-ba", auc(train.balanced_accuracy));
  set("#holdout-test-ba", auc(test.balanced_accuracy));
  set("#holdout-recall", `${test.tp} of ${test.n_pos}`);
  set("#signed", signed);
  set("#take-signed", signed);
  set("#fisher-p", ptext(holdout.test_fisher_greater.one_sided_p).replace("p=", "").replace("p<", "<"));
  set("#score-pos", test.score_pos_mean.toFixed(4));
  set("#score-neg", test.score_neg_mean.toFixed(4));
  set("#holdout-acc", test.accuracy.toFixed(4));
  bars($("#holdout-chart"), {
    categories: ["ROC-AUC", "Balanced accuracy"],
    series: [
      { name: `Train · ${train.n_pos} named, ${num(train.n_neg)} other`, color: "slate", data: [train.roc_auc, train.balanced_accuracy] },
      { name: `Test · ${test.n_pos} named, ${num(test.n_neg)} other`, color: "blue", data: [test.roc_auc, test.balanced_accuracy] },
    ],
    yMax: 1,
    format: auc,
    ref: { value: 0.5, label: "Chance, 0.5" },
  });
  dots($("#caught-dots"), [{ n: test.tp, cls: "green" }, { n: test.fn, cls: "off" }], 26);
  set("#caught-cap", `${test.tp} of ${test.n_pos} held-out purchases caught`);
  dots($("#alarm-dots"), [{ n: test.tp, cls: "green" }, { n: test.fp, cls: "red" }], 26);
  set("#alarm-cap", `${test.tp + test.fp} alarms raised: ${test.tp} right, ${test.fp} wrong`);
  divergingBars(
    $("#coef-chart"),
    holdout.coefficients.map((row) => ({ label: row.feature, value: row.coef })),
    "Pushes the score up",
    "Pushes the score down",
  );

  // 1. Named wallets: three models
  const compare = report.named_wallets.model_compare.models;
  const order = ["logistic", "random_forest", "xgboost"].filter((name) => compare[name]);
  bars($("#compare-chart"), {
    categories: order.map((name) => MODEL_NAMES[name]),
    series: [
      { name: "Train", color: "slate", data: order.map((name) => compare[name].train_raw_roc_auc) },
      { name: "Test", color: "blue", data: order.map((name) => compare[name]["test_at_0.5"].roc_auc) },
    ],
    yMax: 1,
    format: auc,
    ref: { value: 0.5, label: "Chance, 0.5" },
  });
  $("#compare-points").replaceChildren(...order.map((name) => {
    const at = compare[name]["test_at_0.5"];
    const item = document.createElement("li");
    const strong = document.createElement("b");
    strong.textContent = MODEL_NAMES[name];
    item.append(strong, ` · test ROC-AUC ${auc(at.roc_auc)} · catches ${at.tp} of ${at.n_pos} at 0.5`);
    return item;
  }));
  fillTable(
    $("#compare"),
    ["Model", "Train ROC-AUC", "Test ROC-AUC", "Caught at 0.5", "Balanced acc. at 0.5", "Tuned cutoff", "Caught at tuned"],
    order.map((name) => {
      const model = compare[name];
      const at = model["test_at_0.5"];
      const tuned = model.test_at_tuned_threshold;
      return [
        MODEL_NAMES[name],
        auc(model.train_raw_roc_auc),
        auc(at.roc_auc),
        `${at.tp} of ${at.n_pos}`,
        auc(at.balanced_accuracy),
        Number(model.threshold_max_balanced_acc_on_train_val).toFixed(3),
        `${tuned.tp} of ${tuned.n_pos}`,
      ];
    }),
    [1, 2, 3, 4, 5, 6],
  );

  // 1. Named wallets: regularization and features
  const improve = report.named_wallets.improve;
  const selected = improve.selected;
  const spec = (row) => `${row.features}, ${String(row.penalty).toUpperCase()}, C=${row.C}`;
  const arms = [
    ["Default", selected.default],
    ["Regularization\npick", selected.regularization],
    ["Feature search\npick", selected.feature_engineering],
    ["Combination\npick", selected.combination],
  ];
  set("#dropped-pos", num(improve.frozen_rows_dropped.positives));
  set("#dropped-neg", num(improve.frozen_rows_dropped.negatives));
  set("#improve-n-pos", num(selected.default.test.n_pos));
  set("#improve-n-neg", num(selected.default.test.n_neg));
  set("#feature-pick", spec(selected.feature_engineering));
  const best = arms.reduce((left, right) => (left[1].test.roc_auc >= right[1].test.roc_auc ? left : right));
  set("#improve-best", `${best[0].replace("\n", " ")} (${auc(best[1].test.roc_auc)})`);
  const hits = arms.map((row) => row[1].test.tp);
  set("#improve-hits", hits.every((hit) => hit === hits[0]) ? `${hits[0]} of ${selected.default.test.n_pos}` : hits.join(", "));
  bars($("#improve-chart"), {
    categories: arms.map((row) => row[0]),
    series: [
      { name: "Validation, other named wallets", color: "slate", data: arms.map((row) => row[1].val_roc_auc) },
      { name: "Frozen test", color: "blue", data: arms.map((row) => row[1].test.roc_auc) },
    ],
    yMax: 1,
    format: auc,
    ref: { value: 0.5, label: "Chance, 0.5" },
  });
  fillTable(
    $("#improve"),
    ["Setting", "Validation ROC-AUC", "Test ROC-AUC", "Test balanced acc.", "Caught at 0.5"],
    arms.map(([label, row]) => [
      { text: label.replace("\n", " "), sub: spec(row) },
      auc(row.val_roc_auc),
      auc(row.test.roc_auc),
      auc(row.test.balanced_accuracy),
      `${row.test.tp} of ${row.test.n_pos}`,
    ]),
    [1, 2, 3, 4],
  );

  // 1. Named wallets: false alarms
  const why = report.named_wallets.false_positives;
  const means = why.group_means;
  const groups = [
    ["Caught", means.true_positive, "green"],
    ["False alarm", means.false_positive, "red"],
    ["Missed", means.false_negative, "slate"],
    ["Left alone", means.true_negative, "slate"],
  ];
  bars($("#longshot-chart"), {
    categories: groups.map((row) => `${row[0]}\nn=${row[1].n}`),
    series: [{ name: "Mean long-shot distance", color: "slate", colors: groups.map((row) => row[2]), data: groups.map((row) => row[1].longshotness) }],
    yMax: niceMax(Math.max(...groups.map((row) => row[1].longshotness))),
    format: (value) => value.toFixed(2),
    legend: [["green", "Named, caught"], ["red", "Not named, flagged"], ["slate", "Not flagged"]],
  });
  set("#prior-trades", groups.map((row) => `${row[0].toLowerCase()} ${row[1].log_wallet_prior_trades.toFixed(2)}`).join(" · "));
  const calls = why.purchases;
  set("#fp-count", num(calls.length));
  set("#fp-wallets", num(why.wallet_count));
  set("#fp-cheap", `${calls.filter((row) => row.driver === "longshotness").length} of ${calls.length}`);
  set("#fp-wins", `${calls.filter((row) => row.won).length} of ${calls.length}`);
  fillTable(
    $("#fp"),
    ["Score", "Entry", "Size", "Won", "Largest push", "Wallet", "Market"],
    calls.map((row) => [
      Number(row.score).toFixed(3),
      cents(row.entry_price),
      dollars(row.dollars),
      { text: row.won ? "Yes" : "No", pill: row.won ? "up" : "down" },
      { text: row.driver, cls: "mono" },
      shortWallet(row.user_name, row.wallet),
      row.question,
    ]),
    [0, 1, 2],
  );

  // 2. Unusual purchases
  const gold = report.unsupervised_gold_check;
  const scores = Object.keys(gold.models);
  set("#gold-n", num(gold.n_scored));
  set("#gold-pos", num(gold.n_gold));
  set("#gold-rate", `${(gold.prevalence * 100).toFixed(4)}%`);
  set("#take-ranking", num(gold.n_scored));
  set("#take-summaries", num(total("scored_purchases")));
  set("#take-logit", num(report.named_wallets.population.scored_purchases));
  set("#card-auc", auc(gold.models.consensus.roc_auc));
  set("#card-hits", String(gold.models.consensus.precision_at_1000.hits));
  bars($("#gold-chart"), {
    categories: scores.map((name) => MODEL_NAMES[name].replace(" (2 of 3)", "").replace(" ", "\n")),
    series: [{ name: "ROC-AUC against named-wallet purchases", color: "blue", data: scores.map((name) => gold.models[name].roc_auc) }],
    yMax: 1,
    format: auc,
    ref: { value: 0.5, label: "Chance, 0.5" },
  });
  $("#gold-strips").replaceChildren(...scores.map((name) => {
    const hit = gold.models[name].precision_at_1000.hits;
    const row = document.createElement("div");
    row.className = "strip";
    const label = document.createElement("span");
    const count = document.createElement("b");
    count.textContent = `${hit} of 1,000`;
    label.append(count, MODEL_NAMES[name]);
    const field = document.createElement("div");
    field.className = "dots";
    dots(field, [{ n: hit, cls: "amber" }, { n: 1000 - hit, cls: "off" }], 100);
    field.firstChild.style.maxWidth = "none";
    row.append(label, field);
    return row;
  }));
  fillTable(
    $("#gold-rank"),
    ["Score", "ROC-AUC", "Precision in top 1,000", "Named in top 1,000", "Named in top 9,543"],
    scores.map((name) => [
      MODEL_NAMES[name],
      auc(gold.models[name].roc_auc),
      gold.models[name].precision_at_1000.precision.toFixed(4),
      String(gold.models[name].precision_at_1000.hits),
      String(gold.models[name].precision_at_9543.hits),
    ]),
    [1, 2, 3, 4],
  );
  bars($("#rates-chart"), {
    categories: names,
    series: [
      { name: "Isolation Forest", color: "blue", data: categories.map((row) => row.isolation_flag_rate * 100) },
      { name: "Gaussian mixture", color: "violet", data: categories.map((row) => row.gmm_flag_rate * 100) },
    ],
    yMax: niceMax(Math.max(...categories.map((row) => Math.max(row.isolation_flag_rate, row.gmm_flag_rate) * 100))),
    format: (value) => `${value.toFixed(1)}%`,
    ref: { value: categories[0].expected_flag_rate * 100, label: `Expected, ${pct(categories[0].expected_flag_rate)}` },
  });
  fillTable(
    $("#holdout-rates"),
    ["Category", "Held-out trades", "Isolation Forest", "Gaussian mixture"],
    categories.map((row, index) => [names[index], num(row.held_out_trades), pct(row.isolation_flag_rate), pct(row.gmm_flag_rate)]),
    [1, 2, 3],
  );
  bars($("#underdog-chart"), {
    categories: names,
    series: [
      { name: "Wins", color: "amber", data: categories.map((row) => row.underdog_consensus.wins), format: (value) => String(value) },
      { name: "Wins implied by price", color: "slate", data: categories.map((row) => row.underdog_consensus.implied_wins), format: (value) => value.toFixed(1) },
    ],
    yMax: niceMax(Math.max(...categories.map((row) => Math.max(row.underdog_consensus.wins, row.underdog_consensus.implied_wins)))),
  });
  fillTable(
    $("#underdog"),
    ["Category", "Consensus wins", "Of", "Implied", "All scored wins", "Of", "Implied"],
    categories.map((row, index) => [
      names[index],
      num(row.underdog_consensus.wins),
      num(row.underdog_consensus.purchases),
      row.underdog_consensus.implied_wins.toFixed(1),
      num(row.underdog_all_scored.wins),
      num(row.underdog_all_scored.purchases),
      row.underdog_all_scored.implied_wins.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
    ]),
    [1, 2, 3, 4, 5, 6],
  );

  // 3. Volume and price
  const kinds = {
    favorable_price_jump: ["Price jump", "Favorable price jump within 24 hours"],
    event_volume_spike: ["Event volume", "Event-volume surge within 24 hours"],
    market_volume_spike: ["Market volume", "Market-volume surge within 24 hours"],
  };
  const leadModels = ["consensus", "isolation", "gmm", "statistical"];
  const leads = (model, kind) => categories.filter((row) => row.lead[model][kind].p_value < ALPHA).length;
  const tone = (count) => (count === 0 ? "down" : count === categories.length ? "up" : "mid");
  const of = (count) => `${count} of ${categories.length}`;
  set("#lead-n", String(categories.length));
  fillTable(
    $("#lead-matrix"),
    ["Score", ...Object.values(kinds).map((kind) => ({ text: kind[0], cls: "center" }))],
    leadModels.map((model) => [
      MODEL_NAMES[model],
      ...Object.keys(kinds).map((kind) => ({ text: `${leads(model, kind)} / ${categories.length}`, pill: tone(leads(model, kind)), cls: "center" })),
    ]),
    [],
  );
  const priceLeads = leads("consensus", "favorable_price_jump");
  const volumeLeads = leads("consensus", "event_volume_spike");
  set("#card-price", `${priceLeads} / ${categories.length}`);
  set("#card-volume", `${volumeLeads} / ${categories.length}`);
  $("#card-price-box").classList.add(tone(priceLeads));
  $("#card-volume-box").classList.add(tone(volumeLeads));
  set("#take-price", of(priceLeads));
  set("#take-volume", of(volumeLeads));
  set("#take-stat-price", of(leads("statistical", "favorable_price_jump")));
  set("#take-stat-volume", of(leads("statistical", "event_volume_spike")));

  const buttons = $("#lead-controls");
  function drawLead(kind) {
    buttons.querySelectorAll("button").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.kind === kind)));
    set("#lead-title", `${kinds[kind][1]} · consensus flags`);
    const flagged = categories.map((row) => row.lead.consensus[kind].flagged_rate * 100);
    const matched = categories.map((row) => row.lead.consensus[kind].matched_rate * 100);
    bars($("#lead-chart"), {
      categories: names,
      series: [
        { name: "Flagged purchases", color: "amber", data: flagged },
        { name: "Matched purchases", color: "slate", data: matched },
      ],
      yMax: niceMax(Math.max(...flagged, ...matched)),
      format: (value) => `${value.toFixed(1)}%`,
    });
    fillTable(
      $("#lead-table"),
      ["Category", ...leadModels.map((model) => MODEL_NAMES[model])],
      categories.map((row, index) => [
        names[index],
        ...leadModels.map((model) => {
          const cell = row.lead[model][kind];
          return { text: `${pct(cell.flagged_rate)} vs ${pct(cell.matched_rate)}`, sub: ptext(cell.p_value), cls: cell.p_value < ALPHA ? "hit" : "" };
        }),
      ]),
      [],
    );
  }
  buttons.querySelectorAll("button").forEach((button) => button.addEventListener("click", () => drawLead(button.dataset.kind)));
  drawLead("favorable_price_jump");
}

// Walk-through: one result per screen
const slideNodes = () => [...document.querySelectorAll(".slide")];

function markNav(id) {
  document.querySelectorAll("nav a").forEach((link) => link.classList.toggle("on", link.getAttribute("href") === `#${id}`));
}

function showSlide(index) {
  const slides = slideNodes();
  const current = Math.max(0, Math.min(slides.length - 1, index));
  document.body.classList.add("speaking");
  document.body.dataset.slide = String(current);
  slides.forEach((slide, position) => slide.classList.toggle("active", position === current));
  $("#speaker-bar").hidden = false;
  set("#speaker-pos", `${current + 1} / ${slides.length} · ${slides[current].dataset.label || ""}`);
  $("#speaker-progress i").style.width = `${((current + 1) / slides.length) * 100}%`;
  const section = slides[current].closest("section");
  markNav(section ? section.id : "");
  window.scrollTo(0, 0);
}

function exitSpeaker() {
  document.body.classList.remove("speaking");
  slideNodes().forEach((slide) => slide.classList.remove("active"));
  $("#speaker-bar").hidden = true;
}

const step = (change) => showSlide(Number(document.body.dataset.slide || 0) + change);
$("#walk").addEventListener("click", () => showSlide(0));
$("#speaker-prev").addEventListener("click", () => step(-1));
$("#speaker-next").addEventListener("click", () => step(1));
$("#speaker-exit").addEventListener("click", exitSpeaker);
document.querySelectorAll("nav a, .market, .brand").forEach((link) => link.addEventListener("click", exitSpeaker));
document.addEventListener("keydown", (event) => {
  if (!document.body.classList.contains("speaking")) return;
  if (event.key === "ArrowRight" || event.key === "PageDown") {
    event.preventDefault();
    step(1);
  } else if (event.key === "ArrowLeft" || event.key === "PageUp") {
    event.preventDefault();
    step(-1);
  } else if (event.key === "Escape") {
    exitSpeaker();
  }
});

// Highlight the section in view
const spy = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (!entry.isIntersecting || document.body.classList.contains("speaking")) return;
    markNav(entry.target.id);
  });
}, { rootMargin: "-45% 0px -50% 0px" });
["data", "named", "unusual", "lead", "limits"].forEach((id) => spy.observe(document.getElementById(id)));

fetch("/api/report")
  .then((response) => {
    if (!response.ok) throw new Error(`Report request failed (${response.status})`);
    return response.json();
  })
  .then(render)
  .catch((error) => {
    set("#status", `The demo could not read the saved results. ${error.message}`);
  });
