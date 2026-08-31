const CHAPTERS = [
  { id: 0, group: "先建立直觉", title: "KV Cache 到底是什么", kicker: "第 0 章 · 先建立直觉", lead: "先别急着看源码。这一章用一张「草稿纸」讲清楚：大模型推理为什么要把 KV 存下来，以及 GPU 显存为什么很快被撑爆。" },
  { id: 1, group: "先建立直觉", title: "两个问题，两把钥匙", kicker: "第 1 章 · 先建立直觉", lead: "HiCache 和 HiSparse 名字都带 Hi，但一个管「跨请求复用」，一个管「单请求瘦身」。先分清，后面才不会混。" },
  { id: 2, group: "HiCache", title: "HiCache 原理", kicker: "第 2 章 · HiCache", lead: "把 CPU 三级缓存的想法搬到 KV 上：GPU 是 L1，主机内存是 L2，分布式存储是 L3。前缀树负责找到该复用的那段。" },
  { id: 3, group: "HiCache", title: "HiCache 难点", kicker: "第 3 章 · HiCache", lead: "难的不是「再加一层缓存」，而是容量、延迟、多卡一致、内存布局和写回正确性要同时成立。" },
  { id: 4, group: "HiCache", title: "HiCache 设计", kicker: "第 4 章 · HiCache", lead: "三条主路径：本地 match、L3 prefetch、写回。策略和 layout 都是在这三条路上做取舍。" },
  { id: 5, group: "HiCache", title: "HiCache 实现", kicker: "第 5 章 · HiCache", lead: "认门牌：HiRadixCache 管树，HiCacheController 管调度，HiCacheStorage 管 L3，jit_kernel 管搬运。" },
  { id: 6, group: "HiCache", title: "HiCache 运行流程", kicker: "第 6 章 · HiCache", lead: "跟着一条带共享前缀的请求，从进调度器走到写回 L3。每一步都能对上源码函数。" },
  { id: 7, group: "HiSparse", title: "HiSparse 原理", kicker: "第 7 章 · HiSparse", lead: "DSA 模型本来就只看 top-k。GPU 没必要为每个 decode 请求保存完整历史，完整 KV 可以住在 host。" },
  { id: 8, group: "HiSparse", title: "HiSparse 难点", kicker: "第 8 章 · HiSparse", lead: "两套地址、CUDA Graph、两条入场通道、DeepSeek V4 的分层 KV，都是实现时真正难的地方。" },
  { id: 9, group: "HiSparse", title: "HiSparse 设计", kicker: "第 9 章 · HiSparse", lead: "Host 全量池 + 每请求 GPU 热缓冲 + Coordinator。用一次 decode 的 swap-in 把 LRU 看清楚。" },
  { id: 10, group: "HiSparse", title: "HiSparse 实现", kicker: "第 10 章 · HiSparse", lead: "Coordinator、allocator、device pool、swap-in kernel、启动参数校验，五份文件构成主干。" },
  { id: 11, group: "HiSparse", title: "HiSparse 运行流程", kicker: "第 11 章 · HiSparse", lead: "从 PD 直写 host，到 top-k swap-in，再到 eager backup，按真实时序走一遍。" },
  { id: 12, group: "收官", title: "对比与选型", kicker: "第 12 章 · 收官", lead: "图书馆 vs 书桌。用三个问题判断你的 workload 该开谁。" },
  { id: 13, group: "收官", title: "动手启动", kicker: "第 13 章 · 收官", lead: "最小可运行命令。先单机 HiCache，再看 PD + HiSparse。参数以仓库文档为准。" },
  { id: 14, group: "收官", title: "自测毕业", kicker: "第 14 章 · 收官", lead: "三道题卡住的地方，就是你该回到对应章节再走一遍步进器的地方。" },
];

const STORAGE_KEY = "sglang-hicache-hisparse-lab-v1";
const state = {
  chapter: 0,
  done: {},
  hcStep: 0,
  hfStep: 0,
  hs: null,
};

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    state.done = parsed.done || {};
    if (Number.isInteger(parsed.chapter)) state.chapter = parsed.chapter;
  } catch {
    /* ignore broken local progress */
  }
}

function saveState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ chapter: state.chapter, done: state.done }));
}

function renderNav() {
  const nav = document.getElementById("nav");
  nav.innerHTML = "";
  let currentGroup = "";
  CHAPTERS.forEach((ch) => {
    if (ch.group !== currentGroup) {
      currentGroup = ch.group;
      const h = document.createElement("div");
      h.className = "nav-group";
      h.innerHTML = `<h3>${ch.group}</h3>`;
      nav.appendChild(h);
    }
    const group = nav.lastElementChild;
    const btn = document.createElement("button");
    btn.className = "nav-btn" + (ch.id === state.chapter ? " active" : "") + (state.done[ch.id] ? " done" : "");
    btn.innerHTML = `<span class="idx">${ch.id}</span><span>${ch.title}</span>`;
    btn.addEventListener("click", () => gotoChapter(ch.id));
    group.appendChild(btn);
  });
  const doneCount = Object.values(state.done).filter(Boolean).length;
  document.getElementById("progress-text").textContent = `${doneCount} / ${CHAPTERS.length}`;
  document.getElementById("progress-bar").style.width = `${(doneCount / CHAPTERS.length) * 100}%`;
}

function gotoChapter(id) {
  state.chapter = Math.max(0, Math.min(CHAPTERS.length - 1, id));
  document.querySelectorAll(".chapter").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.chapter) === state.chapter);
  });
  const meta = CHAPTERS[state.chapter];
  document.getElementById("chapter-kicker").textContent = meta.kicker;
  document.getElementById("chapter-title").textContent = meta.title;
  document.getElementById("chapter-lead").textContent = meta.lead;
  document.getElementById("prev-btn").disabled = state.chapter === 0;
  document.getElementById("next-btn").textContent = state.chapter === CHAPTERS.length - 1 ? "回到开头" : "下一章";
  renderNav();
  saveState();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function markDone() {
  state.done[state.chapter] = true;
  saveState();
  renderNav();
}

function setupKvLab() {
  const len = document.getElementById("kv-len");
  const req = document.getElementById("kv-req");
  const update = () => {
    const tokens = Number(len.value);
    const n = Number(req.value);
    document.getElementById("kv-len-label").textContent = String(tokens);
    document.getElementById("kv-req-label").textContent = String(n);
    const singleGb = (tokens * 0.5) / 1024;
    const totalGb = singleGb * n;
    document.getElementById("kv-single").textContent = `${singleGb.toFixed(2)} GB`;
    document.getElementById("kv-total").textContent = `${totalGb.toFixed(1)} GB`;
    const verdict = document.getElementById("kv-verdict");
    if (totalGb > 60) {
      verdict.className = "callout warn";
      verdict.textContent = `${n} 路 × ${tokens} tokens ≈ ${totalGb.toFixed(0)} GB。已经接近甚至超过一张高端卡的 KV 预算。要么降并发，要么别让完整 KV 都住在 GPU 上。`;
    } else if (totalGb > 24) {
      verdict.className = "callout";
      verdict.textContent = `${n} 路一共约 ${totalGb.toFixed(1)} GB。还能塞进较大的 GPU，但再拉长上下文或加请求，显存会先于算力成为瓶颈。`;
    } else {
      verdict.className = "callout green";
      verdict.textContent = `现在大约 ${totalGb.toFixed(1)} GB，还算轻松。把滑条拉大，感受「线性膨胀」比背公式更有用。`;
    }
  };
  len.addEventListener("input", update);
  req.addEventListener("input", update);
  update();
}

const TREE = [
  { id: "root", indent: 0, text: "ROOT", loc: "anchor" },
  { id: "sys", indent: 1, text: "「你是一个助手」  (system, 8 tok)", loc: "l1", reqs: ["a", "b"] },
  { id: "doc", indent: 2, text: "「下面是产品手册…」  (shared doc, 24 tok)", loc: "l2", reqs: ["a", "b"] },
  { id: "qa", indent: 3, text: "「请解释缓存」  (user A)", loc: "l3", reqs: ["a"] },
  { id: "qb", indent: 3, text: "「请解释稀疏」  (user B)", loc: "miss", reqs: ["b"] },
  { id: "qc", indent: 1, text: "「今天天气」  (全新前缀)", loc: "miss", reqs: ["c"] },
];

function renderTree(req) {
  const box = document.getElementById("radix-tree");
  box.innerHTML = TREE.map((node) => {
    const hit = req && node.reqs && node.reqs.includes(req);
    return `<div class="tree-node indent-${node.indent} ${hit ? "hit" : ""}">
      <span class="tag ${node.loc === "l1" ? "l1" : node.loc === "l2" ? "l2" : node.loc === "l3" ? "l3" : "gpu"}">${node.loc}</span>
      <span>${node.text}</span>
    </div>`;
  }).join("");
  const result = document.getElementById("radix-result");
  if (req === "a") {
    result.className = "callout green";
    result.textContent = "请求 A：L1 命中 system，L2 命中手册，L3 还能接上历史问答。Prefill 几乎只补增量。";
  } else if (req === "b") {
    result.className = "callout";
    result.textContent = "请求 B：和 A 共享 system + 手册，但「请解释稀疏」是新叶子。先 match 本地，再考虑 prefetch 新后缀。";
  } else if (req === "c") {
    result.className = "callout warn";
    result.textContent = "请求 C：根下没有公共前缀。HiCache 帮不上忙，该老老实实 prefill。没有共享前缀时，分层缓存是空转。";
  }
}

function setupRadixLab() {
  renderTree(null);
  document.querySelectorAll("[data-req]").forEach((btn) => {
    btn.addEventListener("click", () => renderTree(btn.dataset.req));
  });
}

function renderPolicy() {
  const prefetch = document.getElementById("prefetch-policy").value;
  const write = document.getElementById("write-policy").value;
  const prefetchText = {
    best_effort: "GPU 一能算 prefill 就停。不等 L3。延迟最稳，命中最随机。适合「宁可重算，不能排队」。",
    timeout: "timeout = min(30s, 2s + 0.1s × tokens/1024)。生产默认思路：给 I/O 一个预算，到期就带着已经拉到的前缀走。",
    wait_complete: "必须等这次 prefetch 全部完成。命中最高，尾延迟也最高。共享前缀极长、且存储很快时才值得。",
  };
  const writeText = {
    write_through: "每次访问立刻写下一层。带宽够时缓存最满，跨请求复用最快出现。",
    write_through_selective: "命中次数过阈值才备份。只保护热数据，少写冷数据。",
    write_back: "只有被上层淘汰时才往下写。省 I/O，但下一请求更可能 miss。",
  };
  document.getElementById("policy-view").innerHTML = `
    <p><b>Prefetch / ${prefetch}</b>：${prefetchText[prefetch]}</p>
    <p><b>Write / ${write}</b>：${writeText[write]}</p>
    <p class="callout">组合建议：生产先 <code>timeout + write_through</code>；存储很慢再改 selective / write_back；只有当你能量测「等完一定更赚」时才上 wait_complete。</p>
  `;
}

function cell(label, kind) {
  return `<div class="cell ${kind}">${label}</div>`;
}

function renderLayout(name) {
  let rows = "";
  let note = "";
  if (name === "layer_first") {
    note = "按层排：同一层的所有 token 连续。GPU 算第 N 层时读起来最顺，但交给 L3 时很难把「一页」当成一块零拷贝对象。";
    rows = ["L0", "L1"].map((layer, li) => {
      const kind = li === 0 ? "layer0" : "layer1";
      const cells = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]
        .map((tok) => cell(`${layer}-${tok}`, kind))
        .join("");
      return `<div class="layout-row"><div>${layer}</div>${cells}</div>`;
    }).join("");
  } else if (name === "page_first") {
    note = "按页排，页内按 token 交错层：L0-t0, L1-t0, L0-t1… 整页可以零拷贝给 L3，但搬回 GPU 时是「每层每个 token」的细碎访问。只和 <code>kernel</code> I/O backend 兼容。";
    const page0 = ["L0-t0", "L1-t0", "L0-t1", "L1-t1", "L0-t2", "L1-t2", "L0-t3", "L1-t3"];
    const page1 = ["L0-t4", "L1-t4", "L0-t5", "L1-t5", "L0-t6", "L1-t6", "L0-t7", "L1-t7"];
    rows = `<div class="layout-row"><div>page0</div>${page0.map((x) => cell(x, x.startsWith("L0") ? "page layer0" : "page layer1")).join("")}</div>
            <div class="layout-row"><div>page1</div>${page1.map((x) => cell(x, x.startsWith("L0") ? "page layer0" : "page layer1")).join("")}</div>`;
  } else {
    note = "折中：一页之内先排完一层的全部 token，再排下一层。L2→GPU 可以按「页 × 层」聚合传输。给 <code>direct</code> backend 用，也兼容 FA3。";
    const page0 = ["L0-t0", "L0-t1", "L0-t2", "L0-t3", "L1-t0", "L1-t1", "L1-t2", "L1-t3"];
    const page1 = ["L0-t4", "L0-t5", "L0-t6", "L0-t7", "L1-t4", "L1-t5", "L1-t6", "L1-t7"];
    rows = `<div class="layout-row"><div>page0</div>${page0.map((x) => cell(x, x.startsWith("L0") ? "page layer0" : "page layer1")).join("")}</div>
            <div class="layout-row"><div>page1</div>${page1.map((x) => cell(x, x.startsWith("L0") ? "page layer0" : "page layer1")).join("")}</div>`;
  }
  document.getElementById("layout-view").innerHTML = `
    <div class="layout-grid">${rows}</div>
    <p class="callout" style="margin-top:12px">${note}</p>
    <p class="legend"><span>橙色 = L0</span><span>青色 = L1</span><span>page_first ↔ kernel</span><span>page_first_direct ↔ direct</span></p>
  `;
}

const HC_STEPS = [
  {
    title: "1. 请求进调度器",
    text: "新请求带着 token 序列进来。调度器不会先算 prefill，而是先问 HiRadixCache：这段前缀我是不是见过？",
    code: "Scheduler → HiRadixCache.match_prefix(MatchPrefixParams)",
    l1: [1, 1, 1, 0, 0, 0, 0, 0],
    l2: [0, 0, 0, 1, 1, 0, 0, 0],
    l3: [0, 0, 0, 0, 0, 1, 1, 0],
  },
  {
    title: "2. 本地 match",
    text: "从 root 按 page 粒度往下走。命中停在节点中间就 split。这一步只读元数据，不拷 KV。返回 L1 indices + host_hit_length。",
    code: "hiradix_cache.py :: match_prefix / _match_prefix_helper",
    l1: [1, 1, 1, 0, 0, 0, 0, 0],
    l2: [0, 0, 0, 1, 1, 0, 0, 0],
    l3: [0, 0, 0, 0, 0, 1, 1, 0],
  },
  {
    title: "3. 决定要不要 prefetch",
    text: "本地没吃满的连续后缀去问 L3。长度 < 256、没开存储、或被 rate limit，就直接放弃。否则 last_host_node.protect_host()，防止预取期间被淘汰。",
    code: "prefetch_from_storage() 里 prefetch_threshold 默认 256",
    l1: [1, 1, 1, 0, 0, 0, 0, 0],
    l2: [0, 0, 0, 1, 1, 0, 0, 0],
    l3: [0, 0, 0, 0, 0, 1, 1, 0],
  },
  {
    title: "4. 多卡对齐命中长度",
    text: "每个 TP rank 独立查 L3，结果可能不一致。用 all_reduce(min) 取大家都能认的前缀长度，避免有的卡跳过计算、有的卡还在算。",
    code: "cache_controller prefetch 路径 + all_reduce(op=min)",
    l1: [1, 1, 1, 0, 0, 0, 0, 0],
    l2: [0, 0, 0, 1, 1, 1, 1, 0],
    l3: [0, 0, 0, 0, 0, 1, 1, 0],
  },
  {
    title: "5. L2 → GPU，计算重叠",
    text: "host 数据按层搬进 GPU：算第 N 层时预取第 N+1 层。kernel I/O backend 用 GPU-assisted 拷贝，文档称最高约 3×。",
    code: "init_load_back() + jit_kernel/hicache.py",
    l1: [1, 1, 1, 1, 1, 1, 1, 0],
    l2: [0, 0, 0, 1, 1, 1, 1, 0],
    l3: [0, 0, 0, 0, 0, 1, 1, 0],
  },
  {
    title: "6. 只算缺口，然后写回",
    text: "最后一个新 token 才真正 prefill。write_through 立刻 backup 到 host；若开了 L3，再 write_backup_storage。MLA 只让一个 rank 写存储。",
    code: "write_backup() → write_backup_storage()",
    l1: [1, 1, 1, 1, 1, 1, 1, 1],
    l2: [1, 1, 1, 1, 1, 1, 1, 1],
    l3: [1, 1, 1, 1, 1, 1, 1, 1],
  },
];

function tokenRow(arr, el) {
  el.innerHTML = arr.map((v, i) => `<div class="tok ${v ? "l1" : "empty"}">p${i}</div>`).join("");
}

function renderHc() {
  const steps = document.getElementById("hc-steps");
  steps.innerHTML = HC_STEPS.map((s, i) => `<button class="step ${i === state.hcStep ? "active" : ""} ${i < state.hcStep ? "done" : ""}" data-hc="${i}"><b>${s.title}</b><small>${s.code}</small></button>`).join("");
  steps.querySelectorAll("[data-hc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.hcStep = Number(btn.dataset.hc);
      renderHc();
    });
  });
  const cur = HC_STEPS[state.hcStep];
  document.getElementById("hc-detail").innerHTML = `<h3>${cur.title}</h3><p>${cur.text}</p><pre>${cur.code}</pre>`;
  tokenRow(cur.l1, document.getElementById("hc-l1"));
  document.getElementById("hc-l2").innerHTML = cur.l2.map((v, i) => `<div class="tok ${v ? "l2" : "empty"}">p${i}</div>`).join("");
  document.getElementById("hc-l3").innerHTML = cur.l3.map((v, i) => `<div class="tok ${v ? "l3" : "empty"}">p${i}</div>`).join("");
}

const HF_STEPS = [
  {
    title: "1. Prefill 算完整 KV",
    text: "Prefill 实例按普通路径算完这段请求的 KV。它不开 --enable-hisparse，也不需要理解 decode 侧的热缓冲。",
    code: "prefill instance, disaggregation-mode=prefill",
  },
  {
    title: "2. RDMA 直写 decode host",
    text: "PD 分离走 direct-to-host：Prefill GPU → Decode Host Pool。Decode GPU 不接整段 KV，避免传输瞬间的显存尖峰。V4 只有 C4 走这条路。",
    code: "admit_request_direct()；host indices 已在 req_to_host_pool",
  },
  {
    title: "3. 只分配小小的 device buffer",
    text: "每请求一块固定 GPU 缓冲（例如 6144）。短序列会预加载；长序列把 device_buffer_tokens 置 -1，强迫后续 top-k 走 miss→host load。",
    code: "alloc_device_buffer() + 长序列 reset 为 -1",
  },
  {
    title: "4. Forward decode + top-k",
    text: "先生成下一个 token，再用 DSA indexer 选出最相关的历史位置。HiSparse 不发明稀疏算法，它只兑现「这 k 个位置的 KV 必须在 GPU 上」。",
    code: "模型 forward → top_k_result",
  },
  {
    title: "5. swap-in kernel",
    text: "按层调用 load_cache_to_device_buffer_mla。命中复用槽位，miss 按 lru_slots 腾位置并从 host_cache 拷贝。返回 top_k_device_locs 给 attention。",
    code: "HiSparseCoordinator.swap_in_selected_pages()",
  },
  {
    title: "6. Eager backup 新 token",
    text: "上一轮新写出的 KV 异步拷回 host。staging 刚结束的第一步会 skip，因为 prefill 段已经在 host 里了。释放请求时 host / device / LRU 一起清。",
    code: "_eager_backup_previous_token() / release",
  },
];

function renderHf() {
  const steps = document.getElementById("hf-steps");
  steps.innerHTML = HF_STEPS.map((s, i) => `<button class="step ${i === state.hfStep ? "active" : ""} ${i < state.hfStep ? "done" : ""}" data-hf="${i}"><b>${s.title}</b><small>${s.code}</small></button>`).join("");
  steps.querySelectorAll("[data-hf]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.hfStep = Number(btn.dataset.hf);
      renderHf();
    });
  });
  const cur = HF_STEPS[state.hfStep];
  document.getElementById("hf-detail").innerHTML = `<h3>${cur.title}</h3><p>${cur.text}</p><pre>${cur.code}</pre>`;
}

function resetHs() {
  state.hs = {
    step: 0,
    gpu: Array(8).fill(null),
    host: Array.from({ length: 16 }, (_, i) => i),
    log: "缓冲是空的。完整历史在 host。第一次 decode 的 top-k 几乎全是 miss。",
  };
  renderHs();
}

function renderHs() {
  const hs = state.hs;
  document.getElementById("hs-gpu").innerHTML = hs.gpu.map((v, i) => {
    const cls = v === null ? "" : "filled";
    return `<div class="slot ${cls}">${v === null ? "empty" : "t" + v}</div>`;
  }).join("");
  document.getElementById("hs-host").innerHTML = hs.host.map((t) => {
    const onGpu = hs.gpu.includes(t);
    return `<div class="tok ${onGpu ? "hot" : "l3"}">t${t}</div>`;
  }).join("");
  document.getElementById("hs-log").innerHTML = `<p>${hs.log}</p>`;
}

function stepHs() {
  const hs = state.hs;
  hs.step += 1;
  const topk = [];
  for (let i = 0; i < 4; i += 1) {
    topk.push((hs.step * 3 + i * 5) % hs.host.length);
  }
  const unique = [...new Set(topk)];
  const hits = [];
  const misses = [];
  unique.forEach((t) => {
    if (hs.gpu.includes(t)) hits.push(t);
    else misses.push(t);
  });
  misses.forEach((t) => {
    const empty = hs.gpu.findIndex((x) => x === null);
    if (empty >= 0) {
      hs.gpu[empty] = t;
    } else {
      const evict = hs.gpu.shift();
      hs.gpu.push(t);
      hs.log = `淘汰最老的 t${evict}，载入 t${t}。`;
    }
  });
  hs.log = `第 ${hs.step} 步 top-k = [${unique.map((t) => "t" + t).join(", ")}]。命中 ${hits.length}：${hits.map((t) => "t" + t).join(", ") || "无"}。未命中 ${misses.length}，从 host 拷进 GPU。`;
  renderHs();
}

function setupQuizzes() {
  const answers = {
    q1: { key: "hisparse", ok: "对。长上下文 decode 并发被「每请求一份完整 GPU KV」卡住，这正是 HiSparse 的题。HiCache 帮的是下一轮 prefill 复用，不是当前 decode 的显存形状。" },
    q2: { key: "ok", ok: "对。设计文档写得很清楚：L3 元数据不常驻本地树，访问时再问 backend，换同步开销。" },
    q3: { key: "ok", ok: "对。admit_request_direct() 的注释就是这个：alloc_device_buffer() 会把槽位标成 0..N-1，staging 路径是对的，direct 路径必须改掉。" },
    q4: { key: "ok", ok: "对。best practices：page_first 只跟 kernel backend 兼容；和 direct 一起用会落到 layer_first。page_first_direct 才是给 direct 准备的。" },
  };
  document.querySelectorAll("[data-quiz]").forEach((box) => {
    const id = box.dataset.quiz;
    const fb = box.querySelector(".feedback");
    box.querySelectorAll(".choice").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ok = btn.dataset.answer === answers[id].key;
        box.querySelectorAll(".choice").forEach((b) => b.classList.remove("correct", "wrong"));
        btn.classList.add(ok ? "correct" : "wrong");
        fb.textContent = ok ? answers[id].ok : "再想想。提示：回到对应章节的「难点 / 设计」卡片。";
        if (ok) {
          state.done[state.chapter] = true;
          saveState();
          renderNav();
        }
      });
    });
  });
}

function setupDecision() {
  const questions = [
    { id: "share", q: "请求之间有大量共享前缀吗？（system prompt、同一文档）", opts: [["yes", "有，经常撞车"], ["no", "几乎每人一段新上下文"]] },
    { id: "dsa", q: "模型是 DSA / DeepSeek V4 这类稀疏注意力吗？", opts: [["yes", "是"], ["no", "不是，普通 MHA/MLA"]] },
    { id: "pd", q: "你能上 PD 分离，并且瓶颈在 decode 并发吗？", opts: [["yes", "能，decode 并发上不去"], ["no", "单实例 / 瓶颈在 prefill"]] },
  ];
  const picked = {};
  const root = document.getElementById("decision");
  const paint = () => {
    root.innerHTML = questions.map((item) => `
      <div>
        <p><b>${item.q}</b></p>
        <div class="qopt">${item.opts.map(([k, label]) => `<button class="btn ${picked[item.id] === k ? "primary" : ""}" data-d="${item.id}" data-v="${k}">${label}</button>`).join("")}</div>
      </div>
    `).join("") + `<div class="result-box" id="decision-out"></div>`;
    root.querySelectorAll("[data-d]").forEach((btn) => {
      btn.addEventListener("click", () => {
        picked[btn.dataset.d] = btn.dataset.v;
        paint();
      });
    });
    const out = document.getElementById("decision-out");
    if (Object.keys(picked).length < 3) {
      out.textContent = "三个问题都选完，才会给建议。";
      return;
    }
    const tips = [];
    if (picked.share === "yes") tips.push("开 HiCache。先 --enable-hierarchical-cache + hicache-ratio，有集群再加 L3。");
    else tips.push("没有共享前缀时，HiCache 的 L3 可能只是在交拷贝税。先量命中率。");
    if (picked.dsa === "yes" && picked.pd === "yes") tips.push("Decode 实例开 HiSparse，Prefill 不要开。记得 --disable-radix-cache。");
    else if (picked.dsa === "yes") tips.push("模型支持稀疏，但当前实现要求 PD 且只在 decode 开。单实例先别强开。");
    else tips.push("普通 MHA/MLA 不要开 HiSparse，没有 top-k 选择就没有正确性前提。");
    out.innerHTML = tips.map((t) => `<p>${t}</p>`).join("");
  };
  paint();
}

function boot() {
  loadState();
  renderNav();
  gotoChapter(state.chapter);
  document.getElementById("prev-btn").addEventListener("click", () => gotoChapter(state.chapter - 1));
  document.getElementById("next-btn").addEventListener("click", () => {
    if (state.chapter === CHAPTERS.length - 1) gotoChapter(0);
    else gotoChapter(state.chapter + 1);
  });
  document.getElementById("mark-done").addEventListener("click", markDone);
  setupKvLab();
  setupRadixLab();
  document.getElementById("prefetch-policy").addEventListener("change", renderPolicy);
  document.getElementById("write-policy").addEventListener("change", renderPolicy);
  renderPolicy();
  document.querySelectorAll("[data-layout]").forEach((btn) => {
    btn.addEventListener("click", () => renderLayout(btn.dataset.layout));
  });
  renderLayout("page_first_direct");
  renderHc();
  document.getElementById("hc-prev").addEventListener("click", () => {
    state.hcStep = Math.max(0, state.hcStep - 1);
    renderHc();
  });
  document.getElementById("hc-next").addEventListener("click", () => {
    state.hcStep = Math.min(HC_STEPS.length - 1, state.hcStep + 1);
    renderHc();
  });
  renderHf();
  document.getElementById("hf-prev").addEventListener("click", () => {
    state.hfStep = Math.max(0, state.hfStep - 1);
    renderHf();
  });
  document.getElementById("hf-next").addEventListener("click", () => {
    state.hfStep = Math.min(HF_STEPS.length - 1, state.hfStep + 1);
    renderHf();
  });
  resetHs();
  document.getElementById("hs-reset").addEventListener("click", resetHs);
  document.getElementById("hs-step").addEventListener("click", stepHs);
  setupQuizzes();
  setupDecision();
}

boot();
