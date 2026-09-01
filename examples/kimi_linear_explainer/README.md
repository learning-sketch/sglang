# Kimi Linear 论文交互讲解

面向初学者的单页交互讲解，对应论文
[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
（arXiv:2510.26692）。

## 本地打开

不需要安装依赖。在本目录执行：

```bash
python3 -m http.server 8765
```

然后访问 `http://127.0.0.1:8765/`。

也可以直接用浏览器打开 `index.html`。

## 页面里有什么

1. 标准 Attention 为什么会随上下文变慢、变贵
2. 线性注意力如何用「固定大小笔记本」代替 KV cache
3. Delta 规则如何改写旧记忆
4. KDA 逐通道遗忘门 vs GDN 整头遗忘
5. 3:1 混合架构（KDA + MLA）的取舍
6. KDA 公式逐步推导：损失、梯度、Diag(α) 的位置，以及 2×2 计算器
7. 论文里的关键数字与自测题
