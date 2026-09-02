# SGLang Pipeline Parallelism 交互导读

面向初学者的单页讲解，对照本仓库里的真实 PP 实现：
进程如何切、层怎么分、请求怎么走、微批次环怎么转。

## 本地打开

```bash
cd examples/sglang_pp_explainer
python3 -m http.server 8766
```

然后访问 `http://127.0.0.1:8766/`。也可以直接用浏览器打开 `index.html`。

## 建议阅读顺序

1. 页面里从「是什么」走到「微批次环」
2. 对着代码地图打开对应源文件
3. 最后做自测题

权威用户文档：`docs_new/docs/advanced_features/pipeline_parallelism.mdx`。
核心循环：`python/sglang/srt/managers/scheduler_pp_mixin.py` 的 `event_loop_pp`。
