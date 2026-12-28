# 基于 RAG 的垂直领域智能问答助手

**——以人工智能高级课程 PPT 答疑为例**

> **GitHub 公开仓库**：<https://github.com/zyh123285/ai_course_ragassistant>（默认分支 `main`）。Streamlit Community Cloud 可直接从该仓库部署，步骤见 [4.3 Streamlit Community Cloud 部署步骤](#43-streamlit-community-cloud-部署步骤)。

一个可在 Windows + PyCharm + CPU 上直接运行的 Python / Streamlit 项目。它会解析 `data/course_ppts/` 中真实的老师课程 PPT（`.pptx` / `.pdf`）以及 `data/course_books/` 中的电子书 Markdown/TXT/PDF（原始大 PDF 另行备份），建立可追溯的本地检索索引，提取课件配图，再把检索到的原文交给 DeepSeek 生成**有依据、以纯知识结构化讲解呈现、不展示引用来源、可展示相关课件图示**的中文回答。界面支持“快速模式”与“深度推理模式”，后者启用多查询检索、邻页上下文扩展、按问题粒度自适应的深度 Prompt，并可选 `deepseek-reasoner` 展示 `reasoning_content`。深度模式还可手动开启 **Web-RAG 联网搜索增强**（默认关闭）：本地 PPT 仍是主体，联网结果只作内部补充，最终回答不显示网页来源。

> 默认环境不安装 torch。开箱即用的向量召回是 **TF-IDF（字符 n-gram + 词 n-gram）余弦相似度**，关键词召回是 **BM25**，融合重排是 **RRF**；BGE 只作为默认关闭的可选扩展。配图通过 python-pptx 原始位图提取与哈希去重获得，不做 OCR，也不引入 GPU/重型视觉模型。

![四种检索模式离线评估](results/eval_results.png)

## 1. 已实现的功能

- **真实资料解析**：用 `python-pptx` 逐页读取 `.pptx` 的标题、正文（含组合形状、表格、图表标题）与演讲者备注；用 `pypdf` 读取 `.pdf` 的逐页文本。
- **电子书文字抽取与混合索引**：`data/course_books/` 支持 `.md/.txt/.pdf`；`extract_course_books.py` 从文字版 PDF 抽取章节标题和段落为多个小于 5MB 的 Markdown 分卷（不提取 PDF 图片），成功后把原始大 PDF 移到 `.gitignore` 排除的 `data/course_books_raw/`。索引同时包含 12 个 PPT 与电子书文本，检索默认给老师 PPT 保留约 60% 的 Top-K 名额，避免电子书稀释课件答案。
- **旧版 `.ppt` 处理**：扫描到旧版二进制 `.ppt` 时会明确提示在 PowerPoint / WPS 中“另存为 `.pptx`”，并继续解析其余受支持文件，不中断建库。
- **可追溯切块**：约 300–500 字一块，相邻块保留约 50 字重叠；每块记录 `chunk_id`、`source_file`、`page`、`pages`、`title`、`text`。
- **四种可切换检索模式**：BM25、TF-IDF 向量、混合检索（分数融合）、混合检索 + RRF 重排；Top-K 可在 1–10 调整。
- **严格基于资料的问答**：普通事实问题只使用检索资料，资料不足/超出范围时仍回复“课程PPT中未找到相关内容”；程序后处理检查固定拒答句与知识结构。事实仍来自本地 PPT 检索，但回答不输出出处说明或来源列表。出题、类似题、变式题、举例、举一反三等生成/教学型请求是单独的生成路径，允许基于课程知识点自主命题/举例，不因没有现成题目而拒答。
- **纯知识结构化讲解（不展示来源）**：回答只呈现知识本身，不显示 `[来源n]`、文件名、幻灯片页码、网页 URL/标题、“根据课件/来自PPT/参考网页”等来源痕迹；程序 `finalize_answer` 会清除模型可能复述的引用标记、来源段落与参考列表，并按问题粒度自适应组织（局部细节只精准答所问；总体宏观全面系统；普通具体问题先精准回答、可再作简短引申；不强制固定模板）。涉及公式时使用标准 LaTeX。后端检索证据与评测命中统计仍保留，仅不进入界面展示。
- **生成型/教学型意图（出题/举例）**：`src/query_rewrite.py` 识别“出题、出一道类似的题、类似的题、变式题、举个例子、举一反三、考考我、生成练习题、再出道题”等表达。生成型请求会结合最近对话把“给我出一个类似的题”改写为“基于梯度下降知识点生成一道类似练习题”（改写失败时用确定性主题回退）；检索偏弱时用知识点主题词/历史问题放宽召回。Prompt 允许基于课程知识点自主命题，出题输出`题干`、`选项或问题要求`、`标准答案`、`简要解析`；举例输出`示例题干/情境`、`示例解答/答案`、`简要解析`，公式仍用标准 LaTeX，不附带来源。
- **响应耗时记录**：每次回答记录检索耗时、生成耗时、总耗时，并写入 `storage/query_log.jsonl`（不保存 API Key）。
- **PPT 配图提取与多模态展示**：遍历每个 slide 的内嵌位图，支持 png / jpg / jpeg，过滤宽或高小于 100 像素或小于 5KB 的小图/图标，按 SHA-256 去重保存到 `storage/images/`，并写 `storage/image_map.json`；回答下方用原生 `st.expander` + `st.image` 展示“📷 相关课件图示”，图片说明使用中性文字，不显示来源文件名或页码。
- **双回答模式 / 深度思考**：左侧“回答模式 / 思考深度”可选快速模式或深度推理模式。深度模式实现 LLM 查询拆解 2–3 个子查询、Multi-Query 合并去重、同文件命中页 ±1 页上下文扩展、按问题粒度自适应的知识讲解 Prompt（含标准 LaTeX 公式要求）；可选 `deepseek-chat` / `deepseek-reasoner`，并折叠展示推理模型的 `reasoning_content`。
- **可选联网搜索增强（Web-RAG）**：仅深度推理模式的左侧开关可启用，默认关闭。关闭或快速模式下完全不调用联网搜索、保持原逻辑；开启后先照常检索本地混合 + RRF / 多查询结果，再用清洗后的核心查询取最多 5 条网页结果作补充。**联网首选博查 Web Search API**（`.env` 有 `BOCHA_API_KEY` 即自动选择，主域名 `api.bochaai.com` 失败自动尝试 `api.bocha.cn`，超时 10 秒，支持 `BOCHA_API_URL` 覆盖）；博查 Key 为空时回退 ddgs（固定 HTML 页，8 秒超时），也支持 Tavily。Prompt 内部仍分块提供【课程检索内容】与【补充检索内容】（只传摘要正文，不把标题/URL 交给模型）；最终回答按问题粒度自适应组织纯知识讲解（局部细节只答所问、总体宏观全面系统、普通具体问题先精准回答后可简短引申），并强制使用标准 LaTeX 公式；不标注来源。联网超时/异常/无结果时自动返回固定提示“联网检索不可用，已回退本地课件回答”并继续用本地结果作答。
- **精简中文 Streamlit 界面**：左侧只保留检索模式、Top-K、回答模式/深度模型、联网开关，以及默认折叠的“最近提问”和“高级设置”（重建索引藏在高级设置内）；不再显示知识库统计卡与 DeepSeek API 状态徽章。右侧聊天历史、当前模式与模型、改写/检索/生成/总耗时，全部使用原生 `st.expander` / `st.button`。
- **多轮追问与历史回放**：活跃会话保存最近 5 轮（用户问题 + AI 回答摘要）；“那它的缺点呢”“配图呢”等指代/省略问题以及“给我出一个类似的题/再出道题/再举个例子”等生成型承接问题，会先结合记忆改写为完整查询再走检索/生成链路，改写失败自动回退原问题或基于上一轮主题的确定性任务查询；生成 Prompt 同时加入【最近对话历史】与【当前问题】。每条问答把完整快照持久化到日志，点击折叠区中的历史按钮直接回放当时的问题、结构化回答、配图/模式/耗时（不显示来源信息），不重新调用检索器或 DeepSeek，也不污染当前活跃对话记忆。
- **离线评估**：`evaluate.py` 内置 25 道覆盖 12 章的人工智能课程题，对比四种模式的 Hit Rate@K、MRR 和平均检索响应时间，输出 CSV 与 PNG 柱状图。
- **快速 vs 深度对比评估**：`evaluate.py --compare-answer-modes` 可选调用真实 DeepSeek API，对比两种回答模式的总耗时、查询改写/检索/生成耗时、后端检索证据命中率、无来源痕迹率、自适应结构合规率、拒答率等，输出 `results/answer_mode_results.csv` 与 `answer_mode_details.csv`；默认不执行、不额外消耗 Token。后端证据命中只用于评估，不展示给用户。
- **可扩展接口**：`EmbeddingBackend`、`Retriever`、`Reranker` 三个抽象基类与默认实现分离；可替换为 BGE 或其他后端。

## 2. 当前知识库与评估结果

当前工作区已有预构建索引（`storage/index/`），打开即可使用：

| 指标 | 当前值 |
| --- | ---: |
| 已解析文件 | 17 个（PPTX 12，电子书 Markdown 5） |
| 总页/节数（PPT slide/PDF 页 + 电子书章节节） | 826（PPT 618 + 电子书 208） |
| 切块数量 | 1,348（PPT 382 + 电子书 966） |
| 含演讲者备注的页 | 123 |
| 切块最短 / 平均 / 最长 | 300 / 446.6 / 499 字 |
| 相邻块实际重叠 | 46–50 字（去除边界空白后，平均 48.6 字） |
| 已覆盖页码 | PPT 618 / 618；电子书 208 个章节/节均生成切块 |
| 配图文件（按哈希去重） | 373 张 png / jpg（约 61.4 MB） |
| 配图出现位置 / 重复复用 | 419 个 / 46 个 |
| 配图覆盖页数 | 301 页（共扫描到 510 个图片形状） |
| 配图过滤情况 | 跳过小图/图标 36 个、非 png/jpg/jpeg 55 个；错误 0 个 |

### 当前已解析的课程文件

| 文件 | 页数 | 切块数 |
| --- | ---: | ---: |
| `第1章-绪论.pptx` | 80 | 31 |
| `2深度学习-第二章 全连接网络.pptx` | 77 | 27 |
| `3深度学习-第三章 卷积神经网络.pptx` | 49 | 21 |
| `4深度学习-第四章 循环网络.pptx` | 36 | 13 |
| `5深度学习-第五章 优化算法.pptx` | 71 | 26 |
| `6深度学习-第六章 生成对抗网络与扩散模型.pptx` | 38 | 19 |
| `7深度学习-第七章 图神经网络.pptx` | 59 | 84 |
| `8深度学习-第八章 Transformer与Mamba_0208.pptx` | 44 | 23 |
| `9深度学习-第九章 强化学习.pptx` | 42 | 12 |
| `10深度学习-第十章 计算机视觉.pptx` | 62 | 101 |
| `11深度学习-第十一章 自然语言处理.pptx` | 24 | 9 |
| `12深度学习-第十二章 大模型.pptx` | 36 | 16 |
| **合计** | **618** | **382** |

### 当前电子书文本分卷

原始文字版 PDF《理解深度学习》大小 **292,369,261 字节（约 278.8 MB）**，已移到
`data/course_books_raw/理解深度学习.pdf` 备份；该目录被 `.gitignore` 排除，不参与索引、不提交 GitHub。
`data/course_books/` 中仅保留以下 5 个可提交的轻量 Markdown 分卷（由 `extract_course_books.py` 从 PDF 文本层抽取，**未提取任何 PDF 图片**）：

| 文本文件 | 大小 | 章节/节数 | 段落数 | 切块数 |
| --- | ---: | ---: | ---: | ---: |
| `理解深度学习_part1.md` | 169.3 KB | 48 | 1,350 | 207 |
| `理解深度学习_part2.md` | 186.7 KB | 43 | 1,445 | 208 |
| `理解深度学习_part3.md` | 154.0 KB | 37 | 1,071 | 171 |
| `理解深度学习_part4.md` | 166.8 KB | 47 | 1,447 | 197 |
| `理解深度学习_part5.md` | 164.0 KB | 33 | 1,256 | 183 |
| **合计** | **约 0.82 MB** | **208** | **6,569** | **966** |

每个 Markdown 分卷均小于 5MB，保留原书书签中的章/节标题（一级到四级标题）和段落空行；PDF 中的表格文字通过 pypdf layout 文本层保留为正文行。

### 离线检索评估（Top-K = 5，25 题，每题预热后计时 3 次取平均）

| 检索模式 | Hit Rate@5 | MRR | 平均检索响应时间（ms） |
| --- | ---: | ---: | ---: |
| BM25 关键词检索 | 0.9600 | 0.8800 | 5.6517 |
| TF-IDF 向量检索 | 1.0000 | 0.8767 | 45.1484 |
| 混合检索（分数融合） | 1.0000 | 0.8780 | 52.5370 |
| 混合检索 + RRF 重排 | 1.0000 | 0.9033 | 52.4942 |

**口径说明**：

- 这里的“平均响应时间”是**纯本地检索的平均耗时**，不包含 DeepSeek API 生成，也不消耗 Token；它用于公平比较检索模式本身。实际界面的回答耗时会分别显示检索、生成和总耗时。
- `Hit Rate@K`：Top-K 中任一检索块的 `source_file` 与标注相同，且 `pages` 覆盖任一声明的相关页，即记为命中。
- `MRR`：第一条第 1 个相关结果名次的倒数；未命中为 0。Hit Rate 与 MRR 为 0–1 的比例值。
- 正式计时前对四种模式都做了预热；结果受 CPU、负载与 25 题小样本影响，延迟会有轻微波动，命中指标是确定性的。最新数值以 `results/eval_results.csv` 为准。
- 完整逐题排名、期望文件/页码和耗时在 `results/eval_details.csv`。
- 该评估不调用、也不需要 `DEEPSEEK_API_KEY`。它评估的是“能否把正确原文召回给生成模型”，不等同于由人工评分的最终生成答案准确率。
- **快速模式 vs 深度模式**：上面的表只对比四种检索模式，默认不调用真实 LLM。要看回答模式的耗时与效果差异，请用 5.3 节的 `evaluate.py --compare-answer-modes` 显式开启真实 API 对比（默认抽 5 题，深度模型默认 `deepseek-chat`，可改 `--answer-eval-model deepseek-reasoner`）；它会额外生成 `results/answer_mode_results.csv`（汇总）与 `results/answer_mode_details.csv`（逐题明细）。这是有 Token 成本的在线评估，本项目默认未替你发起真实消耗。

## 3. 项目目录结构

```text
ai_course_rag_assistant/
├── app.py                         # Streamlit 中文界面与交互
├── build_index.py                 # 命令行重建索引
├── extract_course_books.py        # 电子书 PDF → 轻量 Markdown 分卷（不抽取图片）
├── evaluate.py                    # 25 题四模式离线评估 + CSV/PNG
├── requirements.txt               # 轻量依赖（无 torch）
├── README.md
├── .env.example                   # DeepSeek / 可选 BGE 本地配置模板（Cloud 用 Secrets）
├── .env                           # 本地占位配置；填写真实 Key 后不要提交
├── .gitignore
├── .streamlit/
│   ├── config.toml                # 主题与基础服务配置（无密钥、无本机路径）
│   └── secrets.toml               # 仅本地可选；.gitignore 排除，绝不提交
├── data/
│   ├── course_ppts/               # 老师课程 PPT（原有文件，项目不修改）
│   │   ├── 第1章-绪论.pptx
│   │   ├── 2深度学习-第二章 全连接网络.pptx
│   │   ├── ……
│   │   └── 12深度学习-第十二章 大模型.pptx
│   ├── course_books/              # 电子书轻量文本（可提交）
│   │   ├── 理解深度学习_part1.md
│   │   ├── 理解深度学习_part2.md
│   │   ├── 理解深度学习_part3.md
│   │   ├── 理解深度学习_part4.md
│   │   └── 理解深度学习_part5.md
│   └── course_books_raw/          # 原始大 PDF 备份（.gitignore 排除，不参与索引）
├── evaluation/
│   └── questions.json             # 25 道带来源文件和相关页码的评估题
├── results/
│   ├── eval_results.csv           # 四模式汇总指标
│   ├── eval_details.csv           # 100 行逐题明细
│   ├── eval_results.png           # 三联柱状图
│   ├── answer_mode_results.csv    # 可选真实 API 快速/深度对比（运行 --compare-answer-modes 后生成）
│   └── answer_mode_details.csv    # 快速/深度逐题耗时与效果明细
├── src/
│   ├── __init__.py
│   ├── config.py                  # 路径、切块、DeepSeek、深度模式与联网配置
│   ├── models.py                  # ParsedPage / Chunk / RetrievalHit / AnswerResult
│   ├── text_utils.py              # 清洗、jieba 分词、页码/引用格式化
│   ├── documents.py               # PPT 解析 + 电子书 .md/.txt/.pdf 解析；旧版 .ppt 提示
│   ├── book_extraction.py         # PDF 书签/段落文字抽取与分卷 Markdown 生成
│   ├── chunking.py                # 页感知滑窗、50 字重叠、尾块均衡
│   ├── embeddings.py              # EmbeddingBackend / TF-IDF / 可选 BGE
│   ├── retrievers.py              # Retriever / BM25Retriever / 向量召回
│   ├── rerankers.py               # Reranker / RRFReranker
│   ├── retrieval.py               # 四模式调度、分数融合、RRF 候选池
│   ├── index.py                   # 索引构建、保存与加载
│   ├── images.py                  # PPT 位图提取、过滤、哈希去重、image_map 与配图查找
│   ├── deep_mode.py               # 子查询解析、Multi-Query 合并、邻页上下文扩展
│   ├── conversation.py            # 活跃多轮记忆（最近5轮摘要）、指代判断、回答摘要
│   ├── answer_eval.py             # 快速/深度回答模式真实 API 对比指标
│   ├── web_search.py              # 可插拔 ddgs/Tavily/Bocha、查询清洗、超时、降级
│   ├── answer_style.py            # 三档问题粒度判断、自适应回答指令、仅公式/不拓展识别
│   ├── query_rewrite.py           # 生成/出题意图识别、主题提取与上下文改写回退
│   ├── answer_format.py           # 纯知识结构归一化、来源痕迹清理与检测
│   ├── generator.py               # DeepSeek Prompt（含 Web-RAG 内部分块）、reasoner、纯知识后处理
│   ├── rag.py                     # RAGService：快速/深度/Web-RAG、配图关联、分段计时
│   ├── history.py                 # 会话/历史快照/最近提问的旧结构兼容与字段规整
│   └── query_log.py               # JSONL 提问摘要 + 完整快照持久化（读取时同步规整）
├── storage/                       # 预构建索引与配图资源（云端可直接复用并提交）；仅用户日志被忽略
│   ├── index/
│   │   ├── chunks.json
│   │   ├── metadata.json
│   │   ├── embeddings.joblib
│   │   └── tfidf.joblib
│   ├── images/                    # 373 张去重后的课件 png/jpg 配图
│   ├── image_map.json             # 419 个出现位置 → 来源文件/页码/标题/图片路径
│   └── query_log.jsonl            # 用户问答历史日志（被 .gitignore 排除，云端不保留长期历史）
├── tests/
│   ├── __init__.py
│   ├── test_core.py               # 核心检索、解析、生成与索引测试
│   ├── test_ui_state.py           # 历史容错与无来源渲染回归测试
│   ├── test_upgrades.py           # 配图、多查询、邻页、reasoner、深度 UI 与对比评估测试
│   ├── test_web_rag.py            # Web-RAG mock 后端、超时降级、纯知识融合、开关与来源隐藏 UI 测试
│   ├── test_conversation_memory.py # 多轮记忆、上下文改写、完整快照、折叠 UI 与回放测试
│   ├── test_adaptive_latex.py     # 三档粒度自适应、LaTeX 渲染/回放/导出、公式保留测试
│   ├── test_generative_intent.py  # 出题/举例意图、上下文改写、防拒答与两轮生成场景测试
│   ├── test_cloud_deploy.py       # 环境变量/st.secrets 优先级、便携路径、启动资源与部署配置测试
│   └── test_ebook_rag.py          # 电子书解析、混合索引统计、来源类型与 PPT 优先召回测试
└── .venv/                         # 已创建的项目虚拟环境，已 .gitignore
```

## 4. 安装与配置

### 4.1 当前环境

- 已创建 `.venv`，Python **3.12.14**（满足 3.10+）。
- 已安装并实际验证：Streamlit 1.69.0、python-pptx 1.0.2、pypdf 6.21.4、jieba 0.42.1、rank-bm25 0.2.2、scikit-learn 1.10.0、openai 2.54.0、python-dotenv 1.2.5、pandas 3.1.2、matplotlib 3.11.2、requests 2.34.2、**ddgs 9.16.1**。
- **没有安装 torch**；默认流程完全在 CPU 上运行，不需要 GPU。

当前工作区已经装好依赖，通常**无需重新安装**。如需在新机器重建虚拟环境，在项目根目录的 PowerShell 中执行：

```powershell
cd ai_course_rag_assistant
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

若本机没有 `py -3.12`，将第一行换成已安装的 Python 3.10+ 解释器即可（例如 `python -m venv .venv`）。

PyCharm：`Settings → Project → Python Interpreter → Add Interpreter → Existing`，选择项目下的 `.venv\Scripts\python.exe`。然后在 PyCharm 的 Terminal 中运行下面命令；或新建 Python 运行配置，解释器选该 `.venv`，运行参数填 `-m streamlit run app.py`，工作目录设为项目根目录。

### 4.2 `.env` 放在哪里

**必须放在项目根目录：**

```text
项目根目录/.env
```

根目录已有本地 `.env`（已配置真实 Key，且被 `.gitignore` 忽略）和 `.env.example` 模板。若换机器或丢失配置，打开 `.env` 填入在 DeepSeek 平台创建的真实 API Key：

```dotenv
DEEPSEEK_API_KEY=sk-你的真实密钥
DEEPSEEK_DEEP_MODEL=deepseek-chat
ENABLE_WEB_SEARCH=false
SEARCH_PROVIDER=bocha
TAVILY_API_KEY=
BOCHA_API_KEY=
BOCHA_API_URL=
ENABLE_BGE=false
```

```powershell
# 若 .env 丢失，可在项目根目录重新复制模板
Copy-Item .env.example .env
notepad .env
```

- 代码通过统一配置入口 `src.config.get_config_value` 读取配置：**优先级为环境变量 `os.getenv` → `st.secrets["DEEPSEEK_API_KEY"]` / `st.secrets["BOCHA_API_KEY"]` → 本地项目根目录 `.env` → 默认值**。本地 `.env` 由 `load_environment()` 用 `dotenv_values` 解析为最后兜底，不写入 `os.environ`；DeepSeek/博查/Tavily 的 Key、模型、联网开关等都走同一入口，**没有硬编码 Key**。
- 修改 `.env` 后请**重启 Streamlit**（`Ctrl+C` 后重新执行启动命令）。请勿把 `.env` 提交到 Git；`.gitignore` 已忽略它。
- 不配置 Key 也能启动界面、重建索引、切换模式和查看评估；提交问题时界面会显示明确的中文配置提示，不会伪造回答。
- `.env` 中其余可选项：`DEEPSEEK_DEEP_MODEL=deepseek-chat`（深度模式的初始默认模型，可写成 `deepseek-reasoner`；界面仍可逐次切换）、`ENABLE_BGE=false`（默认关闭）、`BGE_MODEL_NAME=BAAI/bge-small-zh-v1.5`、`BGE_DEVICE=cpu`。
- 快速模式固定使用 `deepseek-chat`；深度模式可以选择 `deepseek-chat`（显式分步 Prompt）或 `deepseek-reasoner`（推理模型 + `reasoning_content` 展示），两者使用同一 `DEEPSEEK_API_KEY`。
- 联网搜索配置：`ENABLE_WEB_SEARCH=false` 是开关初始值（默认关闭；界面里仍可逐次打开，仅深度模式可开启）。**`BOCHA_API_KEY` 非空时博查为首选后端**（即使 `.env` 里保留了旧的 `SEARCH_PROVIDER=ddgs`，未显式传 provider 参数时也会优先博查）；`BOCHA_API_KEY` 为空才会按 `SEARCH_PROVIDER` / `TAVILY_API_KEY` 回退 Tavily 或 ddgs。`SEARCH_PROVIDER` 可选 `bocha` / `auto` / `ddgs` / `tavily`；`auto` 的优先级是博查 → Tavily → ddgs。`BOCHA_API_URL` 留空则自动使用主域名与备用域名；填写后只使用该覆盖地址。`TAVILY_API_KEY` 为可选项。修改后重启 Streamlit。

### 4.3 Streamlit Community Cloud 部署步骤

1. **准备可部署仓库**：把项目推送到 GitHub（公有/私有仓库均可），仓库根目录必须直接包含 `app.py`、`src/`、`requirements.txt` 和 `.streamlit/config.toml`。
   - **云端运行必需/推荐提交**：`app.py`、`src/`、`requirements.txt`、`.streamlit/config.toml`、`data/course_ppts/`（12 份课件约 197MB）、`data/course_books/`（5 个 Markdown 分卷约 0.82MB）、`storage/index/`（切块、向量、元数据）、`storage/images/`（373 张配图）与 `storage/image_map.json`。当前预构建资源可直接复用，能显著加快首次启动；单文件最大约 50MB，低于 GitHub 100MB 限制。若仓库体积受限，至少提交代码、`data/course_ppts/` 与轻量 `data/course_books/`，首次启动会自动构建（需要等待）。
   - **可选提交**：`extract_course_books.py`、`build_index.py`、`evaluate.py`、`evaluation/`、`results/`、`tests/`、`README.md`、`.env.example`。
   - **不要提交**：`.env`、`.streamlit/secrets.toml`、`.venv/`、`__pycache__/`、`.idea/`、`storage/query_log.jsonl`、`data/course_books_raw/`（原始 278.8MB PDF）。`.gitignore` 已排除它们；`data/course_books/`（轻量 Markdown）、`storage/index/`、`storage/images/`、`storage/image_map.json` 和 `data/course_ppts/` 不在忽略范围内。云端本地运行时产生的问答日志属于临时文件，不保证跨重启保留；历史回放仍依赖当前会话日志。
2. **创建应用**：登录 <https://share.streamlit.io/> → **Create app** → **Deploy from existing repo**（或从 GitHub 仓库入口）→ 选择仓库、分支和主文件 `app.py`。
3. **Advanced settings / Runtime**：Python 版本推荐选择 **3.12**（与本地验证的 Python 3.12.14 一致）。如需 API Key，在 **Secrets** 编辑框填入下节 TOML 内容后再点击 **Deploy**；无需上传 `.env`。
4. **首次云端启动**：如果 `storage/index/`、`storage/images/` 或 `storage/image_map.json` 缺失，`app.py` 的 `_runtime_assets_missing()` 会触发与 `build_index.py` 相同的 `build_and_save_index()` 逻辑：扫描 `data/course_ppts/`、切块、建立 TF-IDF 索引并提取配图。页面显示“正在重建索引与配图，请稍候…”时等待完成即可。若索引文件损坏/版本不一致/加载失败，页面会显示错误并提供 **“🔄 重建索引”** 一键按钮；若自动构建失败会显示明确错误和所需资料提示。提交预构建的 `storage/index` 与 `storage/images` 可避免大多数首次构建耗时。
5. **更新与重启**：向 GitHub 推送新提交后，Streamlit Community Cloud 会自动重新部署；修改 Secrets 后，在 **Manage app → Settings → Secrets** 保存，再点击 **Reboot app**。云端进程重启若未提交预构建资源会重新构建索引；本地运行方式完全不变（仍可使用 `.env` 与下面的 PowerShell 命令）。

### 4.4 Streamlit Secrets 配置说明

Streamlit Community Cloud 不使用 `.env`，而是在应用 **Manage app → Settings → Secrets**（也可在部署表单的 Advanced settings）填写 TOML。最小配置只需 `DEEPSEEK_API_KEY`；需要联网增强时再加博查 Key：

```toml
DEEPSEEK_API_KEY = "sk-你的真实密钥"
BOCHA_API_KEY = "你的博查密钥"

# 以下均可选：
DEEPSEEK_DEEP_MODEL = "deepseek-chat"
ENABLE_WEB_SEARCH = false
SEARCH_PROVIDER = "bocha"
TAVILY_API_KEY = ""
BOCHA_API_URL = ""
ENABLE_BGE = false
```

- **格式**：Secrets 使用 TOML，字符串要加双引号，布尔值写 `true`/`false`（不要写成 `.env` 的 `KEY=value` 格式）。
- **读取优先级**：`os.getenv(...)`/平台环境变量 → `st.secrets["DEEPSEEK_API_KEY"]`、`st.secrets["BOCHA_API_KEY"]`（以及 `TAVILY_API_KEY`、`SEARCH_PROVIDER` 等同名键）→ 本地 `.env` → 默认值。`.env` 只由 `load_environment()` 通过 `dotenv_values` 解析，不写入 `os.environ`，所以本地同时存在 `.streamlit/secrets.toml` 时会先采用 Secrets；`.streamlit/secrets.toml` 已被 `.gitignore` 排除。
- **安全**：仓库没有硬编码任何真实 Key，日志/提示/测试不会打印或提交密钥；`.env`、`.streamlit/secrets.toml` 均不得提交到 GitHub。将真实密钥泄露到聊天或截图后应在平台吊销并轮换。
- **生效**：保存 Secrets 后点击 **Reboot app**（只刷新浏览器而不重启不会重新加载服务端配置）。不配置 Key 也能启动、浏览和重建索引；提问时会显示明确的中文配置提示，不会伪造回答。
- **默认纯 CPU**：`requirements.txt` 不安装 `torch` / `sentence-transformers`，请保持 `ENABLE_BGE=false`；如确需 BGE，先额外安装可选依赖并重建索引。`BOCHA_API_KEY` 留空时联网默认回退免费 ddgs；`ENABLE_WEB_SEARCH=false` 时不会发起任何联网搜索。

## 5. 运行命令

以下命令均在项目根目录（包含 `app.py` 与 `requirements.txt` 的目录）下执行。使用 `.venv\Scripts\python.exe` 可直接运行，不依赖 PowerShell 执行策略；如果你想用已激活环境后的 `python` 命令，先执行 `.\.venv\Scripts\Activate.ps1`（被策略阻止时改用直接路径即可）。

### 5.1 重建索引

```powershell
.\.venv\Scripts\python.exe extract_course_books.py
.\.venv\Scripts\python.exe build_index.py
```

`extract_course_books.py` 扫描 `data/course_books/` 的文字版 PDF，使用 pypdf 的 layout 模式逐页抽取文本，按书签章/节标题和段落写入 `理解深度学习_part1.md` … `part5.md`（每卷小于 5MB；不读取或保存 PDF 图片）；成功后默认把原 PDF 移动到 `data/course_books_raw/`（被 `.gitignore` 排除）；若暂时想保留原 PDF 可加 `--keep-pdf`，只生成文本。原始 PDF 已移动时该命令会报告“未找到待抽取的文字版 PDF”，可直接运行下一步。

`build_index.py` 会重新扫描 `data/course_ppts/` 的 `.pptx`/`.pdf` 与 `data/course_books/` 的 `.md`/`.txt`/`.pdf`，解析、切块并保存轻量 TF-IDF 索引到 `storage/index/`；同时只遍历 PPTX 内嵌位图，保存去重配图到 `storage/images/`、写出 `storage/image_map.json`。命令会打印电子书文本分卷数及大小、总段落数、总 chunk 数（PPT + 电子书）和索引总块数；当前真实数据重建约 28 秒（373 张 PPT 配图仍保持不变）。若检测到旧版 `.ppt`，命令会逐条提示转换并继续处理其余文件。界面左侧的“🔄 重建索引”按钮执行同一逻辑；重建不会删除 `storage/query_log.jsonl` 你的历史提问日志。

### 5.2 启动 Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

默认浏览器打开 <http://localhost:8501>。若端口被占用，可加 `--server.port 8502`。在界面中输入课程问题，或直接点击示例问题。左侧“回答模式”选为“深度推理模式”后，“启用联网搜索增强（可选）”开关才可用，默认关闭；快速模式下该开关禁用，始终纯本地 PPT。

升级到本版本后需要 Ctrl+C 停止旧进程并重启一次 Streamlit；同时建议在浏览器按 Ctrl+F5 刷新，旧会话中的历史问答结构会在服务端被自动规整兼容。

### 5.3 运行离线评估

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

可选参数示例：`.\.venv\Scripts\python.exe evaluate.py --top-k 5 --repeats 3`。脚本不需要 API Key，会覆盖更新：

- `results/eval_results.csv`
- `results/eval_details.csv`
- `results/eval_results.png`

若要额外对比**快速模式与深度推理模式的真实回答**（会调用 DeepSeek、消耗 Token，默认不执行）：

```powershell
.\.venv\Scripts\python.exe evaluate.py --compare-answer-modes --answer-eval-count 5 --answer-eval-model deepseek-chat
# 也可把深度模式对比模型换为推理模型：
.\.venv\Scripts\python.exe evaluate.py --compare-answer-modes --answer-eval-count 5 --answer-eval-model deepseek-reasoner
# 可选：让深度模式同时使用联网搜索增强（快速模式仍为纯本地 PPT）：
.\.venv\Scripts\python.exe evaluate.py --compare-answer-modes --answer-eval-count 5 --enable-web
```

该命令先照常输出四种检索模式的离线结果，再对前 N 题分别运行快速、深度问答，生成 `results/answer_mode_results.csv`（平均总耗时、查询改写/检索/生成/联网耗时、后端检索证据命中率、无来源痕迹率、自适应结构合规率、拒答率、联网使用率等）与 `results/answer_mode_details.csv`（逐题耗时、上下文/配图/子查询数、联网条数/错误、回答预览）。深度模式每题至少比快速模式多一次查询拆解 LLM 调用，因此平均耗时通常更高；这套对比用于观察增加的时间是否换来更完整的纯知识结构与更可靠的后端检索证据（证据命中不展示给用户）。`--enable-web` 默认关闭，只在显式传入且与 `--compare-answer-modes` 联用时，才让深度模式额外联网；不带该参数时评测完全不受 Web-RAG 影响。

### 5.4 运行自测

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

当前 112 个离线测试全部通过（42 项基础 + 21 项 Web-RAG + 15 项多轮记忆/纯知识回答/回放/UI 回归 + 9 项问题粒度自适应/LaTeX/旧对象兼容回归 + 9 项生成/教学型意图回归 + 9 项 Streamlit Cloud 部署兼容回归 + 7 项电子书混合知识库回归）；除原有的切块/重叠、分词、BM25、TF-IDF、四种模式、RRF、Prompt 与纯知识后处理、无 Key 报错、旧版 `.ppt` 提示、PDF 文本解析、配图、索引一致性、深度多查询/邻页/reasoner、回答模式对比和界面/历史容错外，还覆盖：查询清洗保留时效词、博查优先选择/主备域名/URL 覆盖/10 秒超时/字段映射/stderr 诊断、ddgs HTML 引擎/旧包名兼容、代理优先级、Tavily/Bocha 请求/解析（mock HTTP）、联网降级、联网专用 Prompt 内部分块、来源痕迹清理、问题粒度自适应（局部/总体/普通具体）、标准 LaTeX 要求与前端分段渲染；以及最近 5 轮记忆窗口、回答摘要去除旧版引用、指代/省略判断、LLM 上下文改写解析与 15 秒超时、`梯度下降法→那随机梯度下降和它有什么区别` 两轮检索、独立问题不强行拼接旧上下文、改写失败回退原问题、`配图呢` 保留配图意图、深度模式子查询/联网使用独立查询、完整快照持久化与规整、旧版日志安全回放、折叠“最近提问/高级设置”、回放切换、返回后活跃记忆不丢、清空同时清记忆，以及完整两轮 AppTest 提交/导出/清空流程。离线回归不访问外网、不调用真实 DeepSeek 或真实搜索 API、不修改真实 PPT。

## 6. 四种检索模式

| 界面名称 | `mode` 键 | 做法 | 分数含义 |
| --- | --- | --- | --- |
| BM25 关键词检索 | `bm25` | `rank_bm25.BM25Okapi` + jieba 分词 | BM25 原始分 |
| TF-IDF 向量检索 | `tfidf` | 字符 2–5-gram 与词 1–2-gram 两路 TF-IDF 拼接，L2 归一化后算余弦相似度 | 余弦相似度，0–1 |
| 混合检索（分数融合） | `hybrid` | 两路各取候选池；BM25 除以本路最高分归一化，再按 `0.5 × BM25_norm + 0.5 × 余弦` 求和 | 融合分，0–1 |
| 混合检索 + RRF 重排 | `hybrid_rrf` | 两路各取 `max(20, 3×Top-K)` 个候选，交给 `RRFReranker` | `Σ 1/(60+rank_i)` |

RRF 公式：

```text
RRF(d) = Σ_i  weight_i / (k + rank_i(d)),  k = 60, 默认 weight_i = 1
```

`hybrid` 与 `hybrid_rrf` 的区别是：前者直接把两路**分数**加权，后者先各自排名再按**名次**融合，是两套不同的融合策略，便于在评估中比较。返回的每条结果都有 `score`、`score_details`（原始子分数/名次/贡献）、`source_file`、`page`、`pages`、`title`、`text` 与最终 `rank`。

### 扩展接口

```python
# src/embeddings.py
class EmbeddingBackend(ABC):
    fit(texts) -> self
    embed_documents(texts) -> 归一化文档矩阵
    embed_query(query) -> 归一化查询向量
    save(directory) / load(directory)

# src/retrievers.py
class Retriever(ABC):
    retrieve(query, top_k) -> list[RetrievalHit]

# src/rerankers.py
class Reranker(ABC):
    rerank(query, ranked_lists, top_k) -> list[RetrievalHit]
```

新增重排器（例如交叉编码器）可通过 `RetrievalPipeline(..., reranker=YourReranker())` 注入。默认 `TFIDFEmbeddingBackend` 使用 `src/text_utils.py` 里的统一分词器。所有源码关键函数均有中文 docstring/注释，可沿着“扫描解析 → 切块 → 向量化/关键词召回 → 融合/重排 → Prompt → 来源痕迹清理/纯知识后处理”的链路阅读。

### 可选 BGE（默认不启用）

默认流程不导入 `sentence_transformers`，不要求安装 torch。若想尝试更强的中文语义向量，可自行安装可选依赖（会引入 PyTorch，CPU 版本即可），然后修改 `.env` 并重建索引：

```powershell
.\.venv\Scripts\python.exe -m pip install sentence-transformers
# 将 .env 中 ENABLE_BGE 改为 true，并保持 BGE_DEVICE=cpu
.\.venv\Scripts\python.exe build_index.py
```

此时“TF-IDF 向量检索”和两处混合模式的向量路会改用 BGE（`BAAI/bge-small-zh-v1.5`，查询侧加入 BGE 检索指令，文档向量归一化），BM25 与 RRF 逻辑不变。索引元数据记录了实际向量后端，`.env` 与索引不一致时界面会提示重建。BGE 属于可选扩展，不属于默认依赖与本次 61 项默认验证范围。

## 7. 深度思考模式与多模态知识增强

### 7.1 PPT 配图提取、去重与映射

- **来源**：[src/images.py](src/images.py) 使用 `python-pptx` 重新遍历每个 slide 的 shapes（含组合形状），按 `shape_type == MSO_SHAPE_TYPE.PICTURE` 或存在 `image` 属性识别内嵌位图；只接受 **png / jpg / jpeg**。
- **过滤**：`width < 100 px` 或 `height < 100 px` 的小图标/Logo 跳过；`len(blob) < 5KB` 跳过；WMF、GIF、TIFF 等其它格式跳过。当前真实课件中 510 个图片形状里，过滤 36 个小图/图标、55 个非支持格式，保留 419 个出现位置。
- **命名**：图片保存到 `storage/images/`，文件名格式为 `{PPT文件名去后缀}_slide{页码:03d}_{序号:02d}.{ext}`，例如 `8深度学习-第八章 Transformer与Mamba_0208_slide003_01.png`。序号是该页通过过滤的图片顺序（从 1 开始）。
- **哈希去重**：以图片原始字节的 SHA-256 为键；同一图片只在第一次出现时写文件，后续出现位置复用同一 `image_path`，不重复占磁盘。当前 419 个出现位置去重后为 **373 个文件（约 61.4MB）**，其中 46 个重复出现位置共享已有文件。
- **映射表**：`storage/image_map.json` 记录每个出现位置的 `image_id`、`source_file`、`page`、`slide_title`、`image_path`、`width`、`height`、`size_bytes`、`sha256`、`ext`、`sequence`；顶层还保存 `image_root` 与统计。索引 `metadata.json` 也写入 `image_count=373`、`image_page_count=301` 与完整 `image_stats`，`KnowledgeIndex.load()` 会同时加载映射。
- **终端输出**：`build_index.py` 会打印“配图提取总数（按哈希去重后的图片文件）：373 张”“配图覆盖页数：301 页”等；Streamlit 左侧统计区也会显示“配图 373 张 · 覆盖 301 页”。
- **说明与边界**：配图是**多模态展示增强**，不参与 OCR/文字向量化；本版本检索仍基于 PPT 文本与备注，不做图像内容识别。公式/图片中的字无法仅靠提图变成可检索文字。若回答命中的页面没有位图、图片映射缺失或单个图片文件丢失，界面会安静跳过图片区，不报错。

#### 回答下方“📷 相关课件图示”

- 仅当本次回答不是固定拒答句且检索命中片段时展示；按 `hits` 前 3 条（命中块可能覆盖多页）查找 `source_file` 相同、`page` 为命中页或相邻 `±1` 页的配图（后端证据，不展示给用户）。
- 同一页最多展示 **2 张**，总计最多 **6 张**，优先精确命中页，再按跨页顺序查找；同一 `image_path` 只展示一次，避免重复占页面资源。
- 使用 Streamlit 原生 `st.expander("📷 相关课件图示…", expanded=False)` + `st.image`，默认折叠；每张图使用中性说明“相关课件配图 N”，不显示来源文件/页码。不会把 HTML 写进 Markdown，也不会在 expander 内嵌套 expander。
- 新回答把 `images` 一并存入历史消息；旧历史没有 `images` 字段时，会按当前 `image_map` 从 `hits` 动态查找，因此升级前已存在的回答也能展示配图。

### 7.2 深度推理模式（Multi-Query + 邻页扩展 + 思考过程）

左侧“**回答模式 / 思考深度**”下拉框提供：

| 模式 | 行为 | 模型 |
| --- | --- | --- |
| 快速模式（默认） | 单路检索（BM25/TF-IDF/混合/混合+RRF 任一）+ 简洁 Prompt + 按问题粒度自适应的纯知识后处理/拒答（含 LaTeX） | 固定 `deepseek-chat` |
| 深度推理模式 | 查询拆解 2–3 个子查询 → 原问题与子查询分别检索合并去重 → 同文件邻页扩展 → 按问题粒度自适应的纯知识回答 | `deepseek-chat`（默认）或 `deepseek-reasoner` |

深度模式流水线（`src/deep_mode.py` + `src/rag.py` + `src/generator.py`）：

1. **查询改写与子问题拆解（Multi-Query）**：先调用 LLM（`DeepSeekGenerator.generate_subqueries`）把原问题拆成 **2–3 个**关键子问题/检索关键词。Prompt 要求只输出 `{"sub_queries": [...]}`，解析支持 JSON 对象/数组、代码块、逐行列表；如果回复不可解析或数量不足，用 jieba 关键词在本地降级补齐。原问题始终保留为第一路检索。
2. **分别检索、合并去重**：对原问题 + 子查询逐路调用所选检索模式（四种模式照常工作）各取 Top-K，再用 Multi-Query RRF（k=60）按名次融合去重；合并结果 `score_details` 标记 `multi_query_rrf`、命中查询数/总查询数。步骤 1 的 LLM 耗时单独记为 `query_rewrite_seconds`，步骤 2 的本地耗时记为 `retrieval_seconds`。
3. **上下文邻页扩展**：对融合后的前 3 条命中，按块覆盖的每一页收集同文件 `p-1 / p / p+1` 页的相邻块（自动按文件页数限制，不跨文件）；已在结果中的块不重复加入，最多新增 8 块。新增块按原 Top-K 之后补 rank，`score_details.context_expansion=1.0`，原文与来源元数据仍在后端 `hits` 中完整保留（用于配图与评估，不进入界面），Prompt 只以 `[检索片段n]` 传入原文正文。这样 PPT 把定义、推导拆到相邻页时不会截断。
4. **自适应纯知识深度 Prompt**：`answer_mode="deep"` 时使用 `DEEP_SYSTEM_PROMPT`：先要求模型在内部完成“识别问题 → 核对证据 → 规划知识结构”的显式逐步分析（草稿不输出），再由 `src/answer_style.py` 按问题粒度追加要求：局部细节只答所问；总体宏观必须全面系统；普通具体问题先精准回答后可简短引申；不强制固定模板。附加标准 LaTeX 公式规范（`$...$` / `$$...$$`）。整体无依据时仍只输出“课程PPT中未找到相关内容”。`finalize_answer` 统一清除所有引用编号、文件名、页码、URL/标题、来源说明和参考列表；局部问题过滤无关的总体/优缺点/延伸小节，普通/总体不强制固定模板，拒答规则未被放宽。
5. **模型切换与思考过程**：
   - `deepseek-chat`：使用显式分步分析提示词，按问题粒度自适应组织知识讲解（含标准 LaTeX），不返回/不展示思考过程，向后兼容原有 Chat 调用。
   - `deepseek-reasoner`：深度模式侧栏可选；通过 OpenAI 兼容接口调用 `model="deepseek-reasoner"`（该模型不传 `temperature`，使用 `max_tokens=2200`）。读取 `choices[0].message.reasoning_content`（兼容额外字段）存入回答结果，在回答下方以 **“🧠 推理过程”** 原生 `st.expander` 默认折叠展示；它只作为思路检查，不混入知识点正文，也不会替代课程证据。
   - 可通过 `.env` 的 `DEEPSEEK_DEEP_MODEL` 改初始默认深度模型；界面下拉框可逐次覆盖。
6. **耗时与历史**：`AnswerResult` 记录 `answer_mode`、`model`、`query_rewrite_seconds`、`retrieval_seconds`、`generation_seconds`、`total_seconds`、子查询、reasoning_content、images 以及上下文改写字段时间。界面每条回答下显示格式为“回答模式 · 检索模式 · 模型 · Top-K · [上下文改写] · [查询改写] · [联网状态] · 检索 · 生成 · 总耗时”；深度模式在回答下方用原生折叠区展示“🔎 深度模式子查询”，在 `deepseek-reasoner` 下另展示“🧠 推理过程”，配图区与推理/子查询区各自独立折叠、互不嵌套；不再有原文引用区或来源区。新字段会随消息进入历史，后续 rerun 经 `src/history.py` 规整，不丢字段、不报 KeyError。

> 深度模式每题至少额外调用一次 LLM（查询拆解），若选 `deepseek-reasoner` 还会有推理 Token 成本与更长延迟；这属于显式选择的增强路径。快速模式仍是一次检索 + 一次 `deepseek-chat` 调用，不改变原有响应速度。

### 7.3 可选联网搜索增强（Web-RAG）

**定位**：联网搜索只在“深度推理模式 + 左侧开关开启”时生效，默认关闭。快速模式或关闭开关时**不会创建搜索服务、不会发起联网搜索**，保持原回答逻辑；开启后本地课程 PPT 仍是主体，网页结果只作补充。

**可插拔搜索后端**（[src/web_search.py](src/web_search.py)）：

| 后端 | 配置 | 说明 |
| --- | --- | --- |
| **`bocha`（首选）** | `.env` 设置 `BOCHA_API_KEY=...` 即自动优先 | 调博查 Web Search API：主 `https://api.bochaai.com/v1/web-search`，失败自动尝试 `https://api.bocha.cn/v1/web-search`；`BOCHA_API_URL` 可覆盖全部地址。`Authorization: Bearer ...`，`Content-Type: application/json`；Body `{"query": 核心检索词, "summary": true, "count": 5}`；超时 **10 秒**；读取 `data.webPages.value` 映射 title/url/snippet或summary/siteName或source |
| `tavily` | `SEARCH_PROVIDER=tavily` + `TAVILY_API_KEY=...` | 调 `https://api.tavily.com/search`；`max_results` 同步限制 |
| `ddgs`（回退） | `BOCHA_API_KEY` 为空，或显式 `SEARCH_PROVIDER=ddgs` | 新版免费 `ddgs` 包；兼容旧包名 `duckduckgo_search`。固定 HTML 搜索页：旧包传 `backend="html"`，ddgs 9.x 的 HTML 引擎键是 `duckduckgo`（实际仍请求 `html.duckduckgo.com/html/`），不使用 `auto`/`lite`；超时 **8 秒**、最多 5 条 |
| `auto` | `SEARCH_PROVIDER=auto` 或未设置 | 优先博查（有 Key），其次 Tavily（有 Key），最后 ddgs |

`.env.example` 默认是 `SEARCH_PROVIDER=bocha` 且给出 `BOCHA_API_KEY=`、`BOCHA_API_URL=` 占位；只要 `.env` 的 `BOCHA_API_KEY` 非空，即使没有设置 `SEARCH_PROVIDER`（或旧配置仍写 `ddgs`）也会优先选择博查。`BOCHA_API_KEY` 为空时，未显式指定 `bocha` 会回退 Tavily/ddgs；显式选择 `bocha` 但无 Key 时会回退 ddgs 并在该路径失败时由统一降级机制返回空列表。`.env` 中的 `BOCHA_API_URL` 若为空，自动依次尝试博查主域名和 `.cn` 备用域名；若填写，则只使用覆盖 URL。`ENABLE_WEB_SEARCH=false` 控制侧栏开关的初始状态（默认关闭）；侧栏仍可逐次打开/关闭。当前工作区未修改已有真实 `.env` 的内容（已检测到其 `BOCHA_API_KEY` 非空，既有的 `DEEPSEEK_API_KEY` 也未改动）。

**博查 API 细节与失败诊断**：`BochaBackend.search()` 使用 `requests.post`，Header 为 `Authorization: Bearer {BOCHA_API_KEY}` 与 `Content-Type: application/json`，Body 固定只含 `query`（`build_web_query` 清洗后的核心检索词）、`summary: true`、`count: 5`。`webPages.value` 中每项映射为 `title`（name/title）、`url`、`snippet`（snippet/summary 等）、`source`（siteName/source）。请求超时 10 秒（WebSearchService 对博查的硬上限也为 10 秒，库层同样限制）。主域名发生网络错误、HTTP 4xx/5xx、非 JSON、业务错误码或解析失败时，自动尝试备用域名（`BOCHA_API_URL` 覆盖时不尝试其它域名）。每次失败都会直接 `print(..., file=sys.stderr)`，包含请求 endpoint、**真实 HTTP 状态码（无响应时明确写“无 HTTP 响应”）**、异常文本与响应正文片段（截断，不含 API Key）；随后 `WebSearchService` 还会记录 `src.web_search` 的 `WARNING` 日志。两次地址都失败时返回空结果并触发界面固定降级提示，不会崩溃。

**ddgs 代理与日志**：`DuckDuckGoBackend` 按 `DDGS_PROXY` → `HTTP_PROXY` → `HTTPS_PROXY` 的优先级读取代理（同时兼容小写变量名），读取结果显式传给 `DDGS(timeout=..., proxy=...)`；日志只记录 `proxy=on/off`，不打印带账号密码的代理 URL。后端失败（含连接异常、限流等）由 `DuckDuckGoBackend` 用 `logger.warning` 记录 provider、实际 HTML backend、query 与错误；`WebSearchService` 超时/后端异常/无结果时也会记录 `logger.warning`（带 provider、backend、超时秒数或错误原因），随后返回空结果。运行 Streamlit 的终端或 `evaluate.py` 输出中即可看到 `src.web_search` 的警告日志。

**查询清洗**（`build_web_query`）：只用于生成联网查询。去掉“配图、讲解、请帮我、告诉我、一下”等意图/客套词，但明确保留“最新、近期、目前、2026”等时效词；例如“请配图讲解一下2026年最新的Transformer进展”→“2026年最新的Transformer进展”。本地 PPT 检索与调用 LLM 的原始问题、子查询、四种检索模式均不因清洗而改变。

**开启后的流程**（仅在 deep 分支执行）：

1. 保留原深度本地流程：LLM 查询拆解 2–3 个子查询 → 原问题与子查询按当前检索模式（默认混合检索 + RRF）分别检索并合并去重 → 前 3 条命中的同文件 ±1 页上下文扩展。快速模式与此无关。
2. 若开关开启，用清洗后的核心查询调用 `WebSearchService.search()`，后端仍取最多 **5 条**网页结果对象（标题、URL、摘要、来源站点）用于内部核验与评估；博查单次硬超时 **10 秒**、ddgs 硬超时 **8 秒**，超时立即返回空列表；记录 `web_search_seconds`、`web_provider`、降级错误等状态。只有摘要正文会进入 Prompt，标题/URL/站点不会交给模型复述，更不会进入最终回答或新历史快照。
3. Prompt 内部仍分块提供 **【课程检索内容】** 与 **【补充检索内容】**（课件原文用 `[检索片段n]` 内部编号，补充摘要用 `[补充知识n]` 内部编号，均只作数据、不要求输出）。系统要求优先采用课程内容；只有课程内容未覆盖或需要时效/外部知识时才用补充内容。
4. 联网时的回答也必须遵循系统消息中的【本题粒度】与【数学公式与 LaTeX 要求】，把两类资料综合成同一份纯知识讲解（按局部/总体/普通具体问题自适应组织，不强制固定模板）；不得输出任何引用编号、来源标注、文件名、页码、URL 或网页标题。两者都无依据时仍只输出“课程PPT中未找到相关内容”。`deepseek-chat` 与 `deepseek-reasoner` 均可使用（同一个 DeepSeek Key）。
5. 程序后处理 `finalize_answer(..., web_results=...)` 不再追加任何参考列表；`src/answer_format.py` 会清除模型复述的引用编号、来源说明、URL、已知网页标题/站点和文件名/页码，并按问题粒度做必要整理（局部问题过滤无关总体/优缺点/延伸小节；普通/总体不强制固定模板）。若模型只给了网页补充或完全没写来源标记，回答仍只呈现纯知识；若本地 PPT 没有命中但联网摘要真实存在，也可仅依据摘要按自适应知识结构回答，不提及“联网补充”或任何来源。`contains_source_trace` 供测试/评估检查是否仍有来源痕迹。
6. 若开启联网后出现超时、网络不可用、限流、异常或 0 条结果，`WebSearchService.search()` 永不向上抛网络异常，返回空 `results` 和错误详情；`RAGService` 继续使用本地课件回答结果，结果字段 `web_enabled=True, web_used=False`，界面显示固定降级提示 **“联网检索不可用，已回退本地课件回答”** 及具体原因（这是运行状态提示，不进入回答正文），并显示“联网未使用（已回退本地课件）”。若本地也无命中且联网失败，则按原拒答逻辑返回固定句。

**界面与历史**：回答下方不再显示“引用原文片段与分数”或“联网搜索来源”折叠区，也不显示原文片段、文件名、页码、URL、网页标题或站点。每条回答的耗时行仍显示“联网未启用”/“联网增强：{provider} · 联网耗时 {ms} ms”/“联网未使用（已回退本地课件）”，以及检索/生成/总耗时。`AnswerResult` 与评测/内部 results 仍保留检索 `hits`、`web_results` 等后端证据（用于配图关联、后端兼容与指标）；**新写入 `session_state["messages"]` 和 `query_log.jsonl` 快照的 assistant 字段不包含 `hits/citations/web_results/web_query`**，只保留结构化回答、配图（仅 `image_path`）、模式、模型、耗时、推理、上下文等信息。旧历史中的来源字段会在规整时清理内容且界面不再渲染；旧字段缺失/多余都不报错。

安全与轻量约束：只接受 http/https URL；网页标题/URL 不进入 Prompt 或用户可见界面，网页摘要只作为内部数据；ddgs 无 Key，Tavily/Bocha 的 Key 只从环境变量读取且不写入日志；代理 URL 不写入日志；没有新增 GPU/torch/OCR/向量模型依赖。

### 7.4 UI 精简、多轮对话记忆、上下文改写与历史快照回放

**UI 精简**

- 左侧主侧栏不再渲染“课程知识库”统计卡（文件数/页数/切块数/配图覆盖等）和主“重建索引”按钮，也不再显示“DeepSeek API 已配置”或任何 API 状态徽章/状态框架。
- 必要时仍可重建索引：展开默认折叠的 **“⚙️ 高级设置”**，点击其中的“重建索引”。解析提示/旧版 `.ppt` 警告仍只在必要时出现，不占主区域。
- 左侧必要控件保留：检索模式下拉框、Top-K 滑块、回答模式/思考深度（深度时显示模型）、联网搜索开关、默认折叠的“🕘 最近提问”。主区域移除配图数量/CPU 等装饰 chip，只保留检索模式、回答模式+模型、联网状态、Top-K 等当前设置。
- 相关课件图示、推理过程、子查询、上下文改写以及仍保留的语义信息使用原生 `st.expander`；不再渲染“引用原文片段与分数”“联网搜索来源”任何来源折叠区。历史按钮、清空/返回/导出使用原生 `st.button` / `st.download_button`。显隐状态由 `session_state` 与 Streamlit 原生 `expanded=False` 管理，不写 `<details>`/`<summary>` 等原始 HTML，避免标签泄漏与前端 `removeChild` 一类渲染问题。

**最近提问（默认折叠）与历史快照回放**

1. 左侧 **“🕘 最近提问”** 是默认折叠的 `st.expander`；初始只显示入口，用户手动展开后才看到最近最多 **10 条**历史记录按钮。每条按钮使用稳定的唯一 key（来自日志行号，如 `recent_history_log-000123`）。
2. 新问答记录在 `storage/query_log.jsonl` 的 `snapshot` 中持久化完整结构化快照：快照时间、用户原问题、AI 当时完整纯知识回答、回答模式、检索模式、模型、Top-K、总/分阶段耗时（检索/生成/LLM 拆解/上下文改写/联网）、配图 `images`（新快照仅保存 `image_path`，用于回放图片）、`subqueries`、`reasoning_content`、联网状态（成功/失败/耗时/provider/错误，不保存 URL/标题/摘要）、上下文改写独立查询、`question_granularity`（问题粒度）等；回答正文中的标准 LaTeX（`$...$` / `$$...$$`）按原始反斜杠保存，快照回放与导出保持可渲染。新快照不写 `hits`、`citations`、`web_results`、`web_query`、`web_citations`；顶层仍保留问答摘要与状态字段，旧字段兼容。后端 `AnswerResult` 的检索证据不被删除。
3. 点击任一历史按钮只设置 `session_state["replay_active"]=True`、`session_state["replay_entry_id"]=<entry_id>` 并 rerun。主区域显示“历史快照回放”和 **“↩️ 返回当前对话”**，直接渲染保存的用户问题、纯知识回答、配图/模式/耗时等；**不会重新调用检索器、DeepSeek 或联网搜索**，也不会写入 `messages` / `conversation_memory`。回放期间不显示聊天输入框。旧版快照中的 `[来源n]`、文件名、页码、URL/标题和来源小节会在 `normalize_chat_message` 规整时被清除/改写，回放不显示任何来源信息。
4. 回放时仍可点击另一条历史按钮切换条目，`replay_entry_id` 改变后主区域显示新快照；点击“返回当前对话”清除回放标志并 rerun，原来的活跃对话与多轮记忆原样恢复，可继续追问。
5. 旧版本日志若只有问题摘要、没有 `answer`/`snapshot`，仍会出现在列表；点击后只显示“旧版本……未保存完整回答快照”，不会崩溃、不会调用模型。缺失/损坏行会被规整或跳过；`session_state` 中失效的回放 id 会安全清除回放状态。
6. **清空当前对话**同时清空 `messages` 与 `conversation_memory`；**导出本次对话**只导出当前活跃对话（不含回放内容），仍由 `_messages_to_markdown` 生成 Markdown。

**多轮对话记忆（仅 session_state）**

- `session_state["conversation_memory"]` 维护当前活跃对话最近 **5 轮**，每轮为 `{question, answer_summary}`。摘要由 `src/conversation.py` 的 `summarize_answer` 生成：去除旧版可能残留的参考列表与 Markdown 装饰，截断到约 **260 字**，避免 Token 过多。
- 成功问答后追加一轮；API/处理失败不写入记忆；清空当前对话同时清空记忆。旧会话若没有 `conversation_memory` 但已有 `messages`，从活跃消息重建最近 5 轮。查看历史回放不会修改它。
- 记忆只用于理解指代和上下文承接，不是事实依据；其文本由 `normalize_conversation_memory` 规整、只保留上述两字段，不持久化 API Key/完整历史全文。

**上下文感知查询改写（失败自动回退）**

1. 仅当活跃记忆非空且问题明显存在指代/省略/承接（如“那它的缺点呢”“再详细讲讲刚才那个”“配图呢”“那随机梯度下降和它有什么区别”）时，先调用 `DeepSeekGenerator.rewrite_contextual_query`；该调用使用 `deepseek-chat`、专用改写 Prompt、`timeout=15s`、最多 180 tokens。若问题明显独立（如全新技术问题）或记忆为空，直接使用原问题，不强行拼接旧上下文。
2. 改写 Prompt 只做查询重写：补全对象、保留新对象/技术术语/时间词；若用户要图片，保留“配图”意图词与对象（如“梯度下降法的配图”）；独立问题原样返回；禁止编造事实。
3. 改写结果先经 `build_web_query(..., keep_image_intent=True)` 清洗（去“请帮我/讲解一下”等意图词与客套词，保留“配图”标记与时效词），再用于本地检索。例：历史“梯度下降法是什么” + 本轮“那随机梯度下降和它有什么区别” → 独立查询“随机梯度下降法和梯度下降法的区别”。`配图呢` 会改写/清洗为带“配图”的完整查询。
4. 改写后的 `standalone_query` 走原有快速单路检索或深度 LLM 子查询拆解 + 多查询检索 + 混合/RRF/邻页扩展；`配图` 标记只帮助本地检索，发送给网页/博查前仍按原联网清洗去除。检索/生成仍分别计时；上下文改写另计 `contextual_rewrite_seconds`，并显示“上下文改写 X ms”。
5. 改写调用异常、超时、空响应或无法解析时，自动回退原问题；仍照常执行本地检索/回答，不会因改写失败崩溃。生成阶段仍使用原文问题 + 最近对话历史。

**生成 Prompt 中的上下文**

- 快速、深度、深度+联网三种 Prompt 的用户消息统一包含 **【最近对话历史】**（最近 5 轮问题 + 回答摘要；无记忆时说明无历史）与 **【当前问题】**（用户本轮原话）。
- 系统规则明确：历史只用于理解指代/省略，事实必须来自本次【检索资料】/【课程检索内容】（联网模式另有【补充检索内容】）；无依据仍只回复固定拒答句；最终按问题粒度自适应组织纯知识讲解（含标准 LaTeX 公式），不输出任何引用编号或来源信息；PPT 配图、推理过程与所有检索模式保持原逻辑。现有测试使用注入的假 LLM 客户端验证改写/提示词，不消耗真实 API。

### 7.5 纯知识结构化回答（前端零来源痕迹）

- **后端检索增强不变**：四种检索模式、Top-K、多轮查询改写、深度多查询/RRF/邻页扩展、Web-RAG 搜索都继续运行，`AnswerResult.hits`、`web_results`、图片关联和评测证据命中统计仍然存在；区别只是不把来源信息展示给用户。
- **Prompt 改造**（`src/generator.py`）：快速/深度/深度+联网的系统与用户 Prompt 均不再要求标注引用或追加来源列表；只要求综合检索内容讲解知识，仍严格限制普通事实问答“只能依据本次检索内容”、编造/资料不足时只回复 `课程PPT中未找到相关内容`。历史只用于理解指代/承接生成主题；生成型任务依据资料与历史中的知识点自主命题。内部课堂/补充上下文只传原文/摘要正文（`[检索片段n]`、`[补充知识n]`），不把文件名、页码、网页标题/URL 传进 Prompt。内部链路名保持兼容：本地内容块为【检索资料】，联网时为【课程检索内容】+【补充检索内容】。
- **按问题粒度自适应**：`src/answer_style.py` 的 `classify_question_granularity` 将问题分成 `local`（局部细节）、`overview`（总体宏观）、`normal`（普通具体问题），由 `style_instruction` 追加到系统 Prompt，并写入 `AnswerResult.question_granularity` 与新快照。`src/models.py` 的 `AnswerResult` 定义了 `question_granularity: str = "normal"`；`app.py` 的 `_resolve_result_granularity` 使用 `getattr(result, "question_granularity", "")` 兼容旧版/旧缓存结果，属性缺失或不合法时按当前问题重新判断，避免 AttributeError；`src/answer_eval.py` 也做同样的兼容读取。
  - **局部/细节**（如“梯度下降某一步怎么推导”“某符号什么意思”）：只精准回答所问步骤/细节推导或解释，简短聚焦；Prompt 严禁附带“优势与不足”“总体概述”“延伸拓展”等无关内容。`finalize_answer(..., question_granularity="local")` 还会过滤这些 Markdown 小节，避免模型不遵守。
  - **总体/宏观**（如“详细讲讲梯度下降”“系统梳理Transformer”）：必须全面、系统地整理核心内容，Prompt 明确要求覆盖基本思想与核心概念、数学原理与公式推导、算法步骤/流程、主要变体/类型、优势与不足、典型应用/常见误区等；结构清晰，不强制固定模板，但不得只讲一小点；资料不足的维度如实说明、不能编造。
  - **普通具体问题**（如“梯度下降的标量式推导公式是什么”）：先精准回答所问公式/推导/定义，不先罗列整个知识点；核心答案完整后可选一个简短的“延伸拓展 / 相关知识引申”小节，自然联想 1–3 个相关点、点到为止。`wants_only_formula_or_no_extension` 识别“只要公式/不要拓展/无需展开”等明确要求，届时 Prompt 与 `finalize_answer(..., omit_extension=True)` 都会省略/删掉引申小节。不强制固定模板，按问题需要决定小节。
- **LaTeX 公式真实渲染**：系统 Prompt 追加 `LATEX_INSTRUCTION`：涉及公式、推导、损失函数、更新规则必须使用标准 LaTeX；行内 `$...$`、独立公式 `$$...$$`，禁止纯中文文字替代、乱码或残缺公式；示例为 `$$\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)$$`。`src/answer_format.py` 的 `split_latex_segments` 把回答拆成 Markdown 与块级公式（不修改反斜杠）；`app.py` 的 `_render_markdown_with_math` 将普通段/行内公式交给 `st.markdown`（KaTeX），块级公式交给 `st.latex`；若 `st.latex`/`st.markdown` 抛错则回退 `st.code`/`st.text` 显示原始 LaTeX 文本，不让界面报错。当前回答、历史快照回放和推理过程折叠区共用该渲染器；导出 Markdown 保留原始 `$...$`/`$$...$$` 与反斜杠，不转义。公式/架构截图等仍通过“📷 相关课件图示”作为视觉补充展示（中性说明、无文件页码）。
- **生成型/教学型意图（出题、类似题、变式题、举例、举一反三、考考我）**：`src/query_rewrite.py` 的 `detect_query_intent` 把问题分为 `factual` 普通知识问答、`exercise` 出题练习、`example` 举例教学；检测到“出题/出一道类似的题/类似的题/变式题/考考我/生成练习题/再出道题”或“举个例子/举一反三”等即走生成路径。`AnswerResult.query_intent`、`app.py` 助手消息/日志/历史快照均保存意图。
  - **上下文改写**：`conversation.needs_contextual_rewrite` 对生成型请求强制触发（只需有最近 5 轮记忆）。`CONTEXT_REWRITE_SYSTEM_PROMPT` 要求保留生成意图并承接上一轮知识点，例如上一轮讨论“梯度下降”、当前“给我出一个类似的题”→ `基于梯度下降知识点生成一道类似练习题`；当前“再举个例子”→ `用梯度下降知识点举例说明`。若 LLM 改写失败/原样返回，`fallback_generative_query` 从记忆问题提取主题做确定性回退；没有记忆但当前问题明确写有“关于梯度下降/用梯度下降举例”时也可直接生成。
  - **生成型检索与防拒答**：先用改写后的完整查询按用户所选检索模式检索。生成型任务若主检索为空/偏弱（或候选不足），`RAGService._augment_generative_hits` 用知识点主题词、上一轮问题、原问题再次召回，并把 Top-K 放宽到 8–10、按 chunk_id 合并去重；默认仍只基于本地课程知识点。没有记忆且问题未指明知识点时，直接回复询问想练习/举例哪个知识点（`GENERATIVE_CLARIFICATION`），不调用模型也不回复固定“未找到”；有记忆但检索为空时仍可将记忆中的课程知识点摘要交给生成 Prompt。`hits=[]` 不再让出题/举例请求进入普通事实拒答；普通事实问题 `finalize_answer` 仍保持严格拒答（`hits=[]` 或模型输出固定句时）。
  - **生成 Prompt 与后处理**：生成型请求使用 `GENERATIVE_SYSTEM_PROMPT`（快速/深度/深度+联网共用，不再附加普通事实拒答句），明确允许基于知识点自主命题/举例，禁止以“没有现成题目”拒答；出题输出 `题干`、`选项或问题要求`、`标准答案`、`简要解析`，举例输出 `示例题干/情境`、`示例解答/答案`、`简要解析`。公式继续用标准 LaTeX，无来源痕迹；深度/联网时额外提供的补充摘要仅作适度补充。`finalize_answer(..., query_intent=...)` 对生成型跳过“无 hits 即拒答”的检查，并清理来源痕迹；`app.py` 对旧缓存 `AnswerResult` 同样用 `getattr` 兼容读取 `query_intent`。`evaluate.py`/评测默认仍为普通知识问答，不受影响。
- **来源痕迹彻底清除**：`finalize_answer(..., answer_mode=..., question_granularity=..., query_intent=...)` 调用 `sanitize_knowledge_answer`：移除引用编号（`[来源n]`/`[S1]`/`[联网n]`/`[网页n]` 等）、来源/参考段落、文件名/扩展名、页码、“根据课件”“来自PPT”“参考网页”“检索资料显示”等来源表述、Markdown 链接、URL 以及本次真实网页标题/站点；保留技术术语（例如 `lstm.pptx` 只删除完整文件名，不会误删 `LSTM`）与 LaTeX 公式。清除后再按问题粒度做必要整理（局部过滤无关小节；普通/总体不强制模板）；清理后无内容时普通问答返回固定拒答句，生成型返回简短的知识点询问。`contains_source_trace` 用于单元测试/评估检查；`reasoning_content` 也经 `strip_source_traces` 清理后再展示/入历史，避免推理折叠区复述引用来源。
- **UI 不再展示来源**：回答下方只保留纯知识正文、耗时/模式行（以及推理过程、子查询、上下文改写折叠区和相关课件配图）；删除“引用原文片段与分数”“联网搜索来源”渲染函数、相关导出段落与旧评分/引用辅助。图片说明改为中性“相关课件配图 N”，不显示来源文件/页码。联网失败时仍显示运行状态降级提示，但不把它写进回答正文。
- **历史快照**：新快照只保存问题、纯知识回答（含原始 LaTeX）、问题粒度 `question_granularity`、意图 `query_intent`、配图路径、模式、模型、耗时、推理/上下文等；不写入来源字段。`src/history.py` 对旧消息/旧快照规整时用同一清理器去除历史引用痕迹并保留 `question_granularity`/`query_intent`（旧数据分别默认 `normal`/`factual`）；旧版“课件依据/联网补充”等来源小节会改写或移除。回放直接渲染保存的 Markdown/LaTeX，不重新调用 API、不改当前记忆。`src/answer_eval.py` 将旧引用合规指标替换为 `source_free_rate`（无来源痕迹率），保留后端 `evidence_hit_rate`（检索证据命中率）与按问题粒度的 `structured_answer_rate`（总体问题应有清晰多小节结构；局部问题不得带无关总结；普通/具体不强制模板）；默认离线评测 `evaluate.py` 的四模式 Hit Rate/MRR 不受影响。更新后的离线测试覆盖来源清除、三档粒度、生成/出题意图、标准 LaTeX、无来源 UI、旧历史回放和评测列。

### 7.6 电子书 PDF 抽取、备份与混合知识库

- **文字版确认与抽取**：`extract_course_books.py` 调用 `src/book_extraction.py`，使用 `pypdf` 的 `extract_text(extraction_mode="layout")` 读取文字层（失败时回退普通 `extract_text`）。本次 PDF 共 468 页，其中 466 页有可识别文本；若文字页比例不足 50% 会报“似乎不是文字版”，既不生成文本也不移动原文件。抽取只处理文字，**不读取/保存 PDF 图片**；原有 12 个 PPTX 的配图提取逻辑不变。
- **章节与段落**：读取 PDF 书签目录（208 条，含 21 章、3 个附录、封面/前言/目录/封底），把章/节标题写为 Markdown 一至四级标题，保留章节层级；layout 的缩进/空行用于重建段落，正文软换行合并，页眉/页码/书眉去除；以 `#` 开头的代码示例注释被转义为 `\#`，不会误当标题。表格文字通过 layout 文本行保留在正文中。
- **轻量分卷与原始备份**：本次生成 `data/course_books/理解深度学习_part1.md` … `part5.md`，大小约 154–187KB，均在 5MB 以内；保留章节标题、段落和正文，可直接按标题+段落切块。原始 278.8MB 文字版 PDF（292,369,261 字节）已移动到 **`data/course_books_raw/理解深度学习.pdf`** 备份；该目录已加入 `.gitignore`，不参与扫描/索引，也不提交 GitHub（GitHub 单文件限制 100MB）。
- **解析与索引**：`documents.py` 新增 `parse_book_text` 与 `scan_book_files`，扫描 `data/course_books/` 下 `.md`/`.txt`/`.pdf`；`scan_course_files` 也能识别 `.md`/`.txt` 为 book 来源，原 `data/course_ppts/` 的 `.pptx`/`.pdf` 解析/旧 `.ppt` 提示逻辑保持不变。`KnowledgeIndex.build`/`build_and_save_index` 增加可选 `book_dir`，实际构建和 `build_index.py` 默认同时读取课程 PPT 与默认电子书目录；仅显式传其他 `source_dir` 的隔离测试不会混入全局电子书。`Chunk.source_type` 取值为 `ppt` 或 `book`（旧索引默认 `ppt`），`RetrievalHit.source_type` 同步携带。
- **本地轻量索引结果**：默认 TF-IDF（不调用付费 Embedding，不安装 torch），BM25 + TF-IDF + RRF 四种模式不变。当前重建输出：17 个文件（12 PPTX + 5 Markdown）、826 页/节（PPT 618 + 电子书 208 个章节节）、**1,348 个切块（PPT 382 + 电子书 966）**、电子书 **6,569 个段落**；373 张 PPT 配图/419 个出现位置/301 页覆盖保持不变。`build_index.py` 会打印每一卷大小、电子书总段落数、总 chunk 数、索引总块数。
- **PPT 优先的混合召回**：`RetrievalPipeline` 为全部/PPT/电子书分别建立源内检索视图。默认 `source_scope="all"` 保留全库原始排序；如果 Top-K 中电子书超过约 40% 上限（`top_k - ceil(top_k*0.6)`），保留上限数量的电子书并用源内候选优先以 PPT 补满，**不会在原本没有电子书命中的情况下强行插入电子书**；若查询仅某一种来源有命中（如电子书独有概念），则使用该来源的结果。`source_scope="ppt"`/`"book"` 可用于只查课件或只查电子书；项目原本没有知识源范围 UI 开关，因此未破坏现有控件，默认自动兼顾并在代码层保留此参数。深度模式 Multi-Query 合并时先用更大候选池（`top_k*3`）融合，再按同一来源配额重排；邻页上下文扩展仅对 PPT 生效，电子书按标题/段落结构切块，不参与课件页码邻接扩展。

## 8. 数据流与关键实现说明

```text
data/course_ppts/*.pptx|*.pdf
        │  documents.py：逐页标题/正文/备注（旧 .ppt 提示转换）
        ▼
ParsedPage(source_file, page, title, body, notes)
        │  chunking.py：把页块连成全文并按字滑窗，记录与页区块的覆盖关系
        ▼
Chunk(chunk_id, source_file, page, pages, title, text)
        │  用户本轮问题 + conversation_memory（最近5轮问答摘要）
        │  指代/省略检测 → DeepSeekGenerator.rewrite_contextual_query（chat，15s 超时）
        │      → standalone_query → build_web_query(keep_image_intent=True) 清洗“配图”标记
        │  无需改写/改写失败 → 原问题；独立问题不拼接旧上下文
        │
        ├─ BM25Retriever（jieba 分词，rank_bm25）
        ├─ TfidfVectorRetriever（字符+词 n-gram，scikit-learn）
        ▼
RetrievalPipeline（bm25 / tfidf / hybrid / hybrid_rrf）
        │  返回 RetrievalHit（分数、来源、页码、原文）
        │  快速：standalone_query 单路检索 → 生成；深度：deep_mode.py 多查询检索 → RRF 合并去重 → 前 3 命中同文件 ±1 页扩展
        │  深度且开启 Web-RAG：web_search.py 清洗查询 → 博查(首选，10s，主备域名) / ddgs HTML(回退，8s) / Tavily
        │      失败/无结果 → 空列表 + “联网检索不可用，已回退本地课件回答”，本地结果继续
        ▼
DeepSeekGenerator（快速=deepseek-chat 简洁 Prompt；深度=按问题粒度自适应 Prompt（含标准 LaTeX 要求）；
                  出题/举例等生成型请求使用 GENERATIVE_SYSTEM_PROMPT，允许基于知识点自主命题/举例、不因无现成题目拒答；
                  三种模式均带【最近对话历史】+【当前问题】，历史用于解释指代/承接生成主题，普通问答事实依据仍来自本次资料；
                  深度+联网=【课程检索内容】+【补充检索内容】内部块（仅原文/摘要，无标题URL））
        │  finalize_answer：普通事实问答按粒度自适应 + 严格拒答；生成型跳过无现成题库拒答、按标签输出题干/答案/解析；统一来源痕迹清理；
        │  reasoning_content 单独折叠展示（同样清理来源痕迹；LaTeX 交由前端渲染）
        ▼
RAGService（上下文改写/检索/联网/生成/总耗时 + images + web + context 字段）
        │  app.py 追加 conversation_memory、刷新日志快照、原生 expander 展示
        ├─ 当前对话：messages + conversation_memory（最近5轮摘要）→ 清空两者
        └─ 最近提问：query_log.jsonl 的 {timestamp, snapshot:{question, assistant纯知识/配图/模式/耗时等}}
                 → 默认折叠的最近提问按钮 → session_state replay_active/replay_entry_id
                 → 直接渲染当时纯知识回答/配图/耗时（不显示来源、不检索、不调用模型、不改活跃记忆）

data/course_ppts/*.pptx
        │  images.py：遍历 slide shapes → 过滤小图/格式 → SHA-256 去重 → storage/images/
        ▼
storage/image_map.json（source_file + page + slide_title + image_path）
        │  前 3 条 hit 的同文件页及 ±1 页查找、每页≤2、总数≤6
        ▼
app.py 的“📷 相关课件图示”（st.expander + st.image）
```

### 解析

- `.pptx` 使用 `slide.shapes.title` 或正文首行短标题、上一有效标题、文件名逐级兜底；正文由文本框段落、表格行、组合形状及图表标题组成；只提取实际存在的演讲者备注。页码从 1 开始，等于真实 slide 序号。
- `.pdf` 按 `reader.pages` 的 1-based 页码提取文本并沿用同样的标题兜底策略；没有备注字段。
- 本版本的文字检索仍是**文本型 RAG**：如果课件某页只含图片、公式截图或扫描版 PDF，无法提取其像素中的文字，也不做 OCR。新增的配图提取只是把已有内嵌位图保存下来用于“相关课件图示”展示，不把图片内容转成可检索文本。此类文件不会阻止其他资料入库，构建输出会给出提示。
- 文件名、页码与切块 ID 都来自实际解析，不使用占位或伪造数据；`tests` 中的合成 PPTX/PDF 仅用于离线测试。

### 切块

- 每页先格式化为 `【第N页｜标题】` + 正文 + `〔备注〕…`，同一文件内按字符滑窗。
- 目标 450 字，最大 500 字，最小 300 字（仅对无法达到长度的极小独立文档例外），相邻块保留 50 字原文重叠；`_can_partition_suffix` 会检查尾部仍能切成合法块，避免留下几十字的碎尾。
- 因为切块会跨页，块元数据同时保存 `page`（覆盖的第一个来源页）与 `pages`（全部覆盖页）；`title` 取首个覆盖页的标题，原文中保留每页的页码/标题标记，后端引用/评估可还原真实页码范围（如“第 12–13 页”），但用户可见回答不显示页码或文件名。
- 当前真实语料 382 块全部在 300–497 字之间，覆盖全部 618 页。

### 纯知识回答与拒答

- 普通事实问答的系统 Prompt 明确限定“只能依据本次检索资料”，回答只做纯知识综合讲解，不要求任何来源标注。对于 `hits=[]` 且没有可用联网结果的情况，`RAGService` 直接返回 `课程PPT中未找到相关内容` 且不调用大模型。开启 Web-RAG 后若本地为空但联网摘要真实存在，可仅依据补充摘要按问题粒度自适应的知识结构回答（不提及“网页/联网补充”，也不输出任何来源）。若模型认为资料不足，输出含缺失固定句时仍归一到该句。**出题/举例等生成型请求例外**：先做上下文主题改写；主检索偏弱用主题词放宽召回；有记忆时可基于记忆中的知识点生成，无记忆且未指明知识点时询问具体知识点，绝不因没有现成题目回复“未找到相关内容”。
- `finalize_answer(raw_answer, hits, web_results=None, answer_mode="quick", question_granularity="normal", omit_extension=False, query_intent=None)` 是程序级清理与自适应整理：清除 `[来源n]`、`[S1]`、`[联网n]`、`[网页n]` 等引用编号；移除模型生成的来源/参考段落；删除文件名（`*.pptx/*.pdf`）、幻灯片页码、URL、Markdown 链接、网页标题/站点以及“根据课件”“来自PPT”“参考网页”“检索资料显示”等表述；保留原有知识点、技术术语和 LaTeX 公式（反斜杠不改写）。随后按问题粒度整理：局部细节过滤无关的总体/优缺点/延伸 Markdown 小节；总体/普通不强制固定模板；用户明确只要公式/不拓展时 `omit_extension=True` 移除“延伸拓展/相关知识引申”小节。普通事实问答 `hits=[]` 或输出固定拒答句时仍返回 `课程PPT中未找到相关内容`；`query_intent` 为 `exercise`/`example` 时跳过无现成题目拒答并保留生成内容（仅剩拒答句时改为询问知识点）。不再为快速/深度补齐固定四节，也不再因模型未写来源编号而追加任何内容。
- 后端仍保留真实证据：`AnswerResult.hits`（chunk、来源文件、页码、分数）和 `web_results` 继续用于 PPT 配图关联、多查询/邻页扩展、Web-RAG、离线/问答对比评估；它们**不再进入用户可见回答、新历史快照的 assistant 字段或导出 Markdown**。旧版消息/日志中的引用痕迹由 `normalize_chat_message` 清理，旧来源小节会被移除/改写。
- TF-IDF 使用字符 n-gram，对完全无关的问题也可能因常见字词片段而给出低分候选；此时最终是否“未找到”由 DeepSeek 按 Prompt 做语义把关。若检索器直接返回 `hits=[]`（例如没有任何字符/词项命中），则无需调用模型，程序直接返回固定句；界面也不再显示候选原文片段。

### 耗时与日志

- `RAGService.answer` 用 `time.perf_counter()` 分别记录检索、生成、总耗时；多轮指代问题的上下文改写另计 `contextual_rewrite_seconds`（失败也计时，检索仍按原问题执行）；深度模式把子查询拆解另计为 `query_rewrite_seconds`，检索耗时包含多查询检索、RRF 合并与邻页扩展；开启 Web-RAG 时联网搜索时间另计为 `web_search_seconds`（不混入本地检索耗时，但总耗时包含它）。界面每条回答下显示回答模式、检索模式、模型、Top-K、检索 ms、生成 ms、总耗时 s（有上下文改写时额外显示“上下文改写 ms”；深度模式额外显示查询改写 ms；联网显示“联网未启用 / 联网增强：provider · 联网耗时 ms / 联网未使用（已回退本地课件）”）。
- 每次浏览器会话的当前活跃消息保存在 `session_state["messages"]`，活跃多轮记忆保存在 `session_state["conversation_memory"]`（最近 5 轮问题+回答摘要）；清空当前对话同时清空两者，导出 Markdown 只针对当前活跃对话。查看历史回放只读写 `replay_active` / `replay_entry_id`，不修改 `messages`、`conversation_memory`，也不调用检索器或 DeepSeek。`main()` 在渲染侧栏之前调用 `_initialize_history_state()`，`src/history.py` 会兼容旧版 `history` / `chat_history` 键和缺字段片段，补齐 `page/pages/timings/score_details`、上下文与联网字段等默认值；缺失 conversation_memory 时从活跃消息重建最近 5 轮。
- 已成功与失败的问答都会追加到 `storage/query_log.jsonl`。顶层保留摘要（问题、模式、Top-K、模型、各段耗时、命中/子查询/配图/联网计数、状态/错误类型等），并新增 `snapshot`：保存 `{question, assistant}`，assistant 内含当时完整纯知识回答 `content`、配图 `images`（新快照仅 `image_path`）、`timings`、`subqueries`、`reasoning_content`、联网状态（enabled/used/seconds/provider/error，不含结果 URL/标题/摘要）、`context_rewritten/standalone_query/contextual_rewrite_seconds/memory_rounds` 等；**新快照不包含 `hits/citations/web_results/web_query/web_citations`**。`append_query_record` 给快照写入与记录一致的 `timestamp`。日志不保存 API Key 或完整 Prompt；`storage/` 已列入 `.gitignore`，请勿把包含推理或问答内容的日志提交到公共仓库。
- 左侧“最近提问”默认折叠，读取最近最多 10 条 `load_recent_history_entries` 返回值（`session_state["recent_history"]`）；点击按钮只进入回放、不追加当前对话。`src/history.py` 的 `normalize_history_entry` 对旧日志（无快照/无回答）返回 `is_complete=False`，界面只提示无法回放、不抛 KeyError。历史唯一 key 使用日志行号（如 `recent_history_log-000001`），切换条目与回到当前对话都不会串状态。
- 回答下方不再渲染原文片段或来源区，只保留相关课件图示（中性图片说明，不展示文件/页码）、推理过程、子查询、上下文改写等原生 `st.expander`，也不在 expander 内嵌套 expander；历史/高级设置也用原生组件并默认折叠，界面不再渲染 `<details>`/`<summary>` 或 API 状态 HTML。

## 9. 旧版 `.ppt` 与常见问题

### 遇到旧版 `.ppt` 会怎样？

`python-pptx` 只支持 OOXML `.pptx`，无法读取旧版二进制 `.ppt`。扫描器会：

1. 在命令行输出、Streamlit 左侧栏明确显示 `[需要转换] 检测到旧版 .ppt 文件：…`；
2. 提示在 **PowerPoint / WPS 中另存为 `.pptx`** 后放回 `data/course_ppts/` 并重建索引；
3. 继续解析其余 `.pptx` / `.pdf`，不因旧文件而停止。若目录里只有 `.ppt` 而没有可解析文件，才会明确报错“没有可用于构建索引的课程资料”。

当前目录实际扫描到的是 12 个 `.pptx`，没有 `.ppt` 或 `.pdf`。PDF 解析链路已用真实生成的一页测试 PDF 验证，结果见 `tests/test_core.py`。

### 常见问题

| 现象 | 处理 |
| --- | --- |
| 提问后提示未配置 `DEEPSEEK_API_KEY` | 检查 `.env` 是否在项目根目录、变量名是否准确、是否重启了 Streamlit |
| DeepSeek Key 无效/额度不足/网络超时 | 界面会显示中文错误气泡；检查 Key、账户额度、网络/代理后重试 |
| 左侧提示 `.env` 与索引后端不一致 | 修改了 `ENABLE_BGE` 后点击“重建索引” |
| 想直接重建索引 | `.\.venv\Scripts\python.exe build_index.py` |
| 没有现成索引 | 首次 `streamlit run app.py` 会自动解析并构建；也可先手动运行 `build_index.py` |
| 回答下方没有“相关课件图示” | 先确认已运行新版 `build_index.py`，且 `storage/image_map.json` 存在；若命中页确实没有位图、回答固定拒答、图片文件丢失，图片区会正常不显示 |
| 左侧没有“回答模式 / 思考深度” | 升级代码后需 Ctrl+C 重启 Streamlit 并强制刷新浏览器；旧进程不会自动加载新界面 |
| 左侧找不到知识库统计、主“重建索引”按钮或“DeepSeek API 已配置”徽章 | 新版界面已精简：统计卡与 API 状态徽章移除，重建索引移到默认折叠的“⚙️ 高级设置”中；重启 Streamlit 后生效 |
| 左侧“最近提问”看不到列表 | 默认折叠，点击“🕘 最近提问”展开；展开后最近最多 10 条显示为可点击历史按钮 |
| 点击历史后怎样继续原来的对话 | 回放不调用检索/DeepSeek、不改当前活跃记忆；点击主区域“↩️ 返回当前对话”即可继续追问，回放前的对话与最近 5 轮记忆仍在 |
| 多轮追问没有按上一轮理解 / 旧对象串进新问题 | 指代/省略追问会先改写为独立查询；独立问题不拼接旧上下文；改写异常/15 秒超时自动回退原问题。清空当前对话会重置最近 5 轮记忆；回放查看不会重置 |
| 清空当前对话会删除历史提问吗 | 只清空当前活跃 `messages` 与 `conversation_memory`；持久化的最近提问日志仍保留，仍可从折叠区回放旧快照（回放不会重新进入当前记忆） |
| 深度模式很慢或 `deepseek-reasoner` 调用失败 | 深度模式至少多一次查询拆解 LLM 调用，reasoner 更慢且需控制台账号有该模型权限/余额；可切回快速模式或 `deepseek-chat` |
| 左侧“启用联网搜索增强（可选）”开关是灰色的 | 该开关仅深度推理模式可用，默认关闭；先把“回答模式”切到“深度推理模式” |
| 开启联网后提示“联网检索不可用，已回退本地课件回答” | 超时/网络不可用/被限流/无结果时正常降级，本地 PPT 回答仍完成；检查网络或改用 `TAVILY_API_KEY`/`BOCHA_API_KEY` 并重启 |
| 配置了 `BOCHA_API_KEY` 但仍走 ddgs | 确认 `.env` 的博查 Key 非空且没有被空白字符覆盖；当前逻辑只要未显式传 `provider="ddgs"` 就会优先博查。若 `SEARCH_PROVIDER=tavily` 则走 Tavily；修改配置后重启 Streamlit |
| 博查请求失败 | 查看 Streamlit / 评测终端 stderr 的 `[web_search] 博查 API 请求失败` 行，含 endpoint、真实 HTTP 状态码、异常与响应片段；确认 Key 额度、网络及可选 `BOCHA_API_URL`，失败会自动尝试备用域名并回退本地 |
| 回答里为什么没有引用编号、来源或页码了？ | 当前版本只展示纯知识结构化讲解；程序会清除引用编号、文件名、页码、URL/标题和来源说明，“引用原文片段与分数”“联网搜索来源”折叠区已移除。后端仍执行本地 PPT 检索增强并用 hits 关联配图/计算检索证据指标，只是不展示给用户。旧历史回放也会清理这些痕迹。 |
| 扫描件 / 纯图片页没有可用文本 | 本版本不做 OCR，请准备可复制文字的 PDF/PPTX 或先在外部 OCR 后再放入 |
| 想比较检索模式 | 在左侧改“检索模式”和“Top-K”后重新提问；历史消息保留各自的模式与耗时 |
| 想比较快速/深度模式 | 默认界面切换回答模式；批量对比用 5.3 的 `evaluate.py --compare-answer-modes`（真实 API，有 Token 成本） |
| Windows 终端中文乱码 | `build_index.py` / `evaluate.py` 已尽量把输出切到 UTF-8；仍异常时先执行 `chcp 65001` |

## 10. 已验证项

- `python -m compileall` 语法检查通过。
- `.venv` 中 10 个指定核心库全部可导入，`torch` 未安装，仍为 CPU 环境。
- `build_index.py` 真实重建：12 份 PPTX（618 页 / 382 切块）+ 5 个电子书 Markdown 分卷（208 个章节/节 / 6,569 段 / 966 切块）→ 17 个文件、826 页/节、**1,348 个索引块**；原有图片提取保存 **373 张去重文件 / 419 个出现位置 / 覆盖 301 页** 完全保留，全部映射路径存在，索引版本仍为 2 并重新加载成功。
- **电子书专项验证**：`extract_course_books.py` 抽取《理解深度学习》468 页（466 页含文字）为 5 个 Markdown，约 154–187KB/卷（合计约 0.82MB），保留 208 个章节/节标题和 6,569 个段落；原始 278.8MB PDF 备份在 `data/course_books_raw/` 且被 `.gitignore` 排除。`scan_book_files`、`parse_book_text`、`Chunk.source_type`、混合索引统计和 PPT 优先配额检索均有离线测试；新增 7 项测试，总测试数 105 → 112，全部通过。
- `evaluate.py` 真实运行成功，生成两张 CSV 与一张 PNG；PNG 中文字体渲染正常。
- **112 个 `unittest` 离线测试全部通过**：42 项基础 + 21 项 Web-RAG（查询清洗、博查优先/主备域名/URL 覆盖/10 秒超时/精确 Body/stderr 诊断、ddgs HTML/代理优先级与凭据不入日志、Tavily/Bocha mock 解析、联网 Prompt 内部纯知识融合、联网降级、开关与来源隐藏 UI 等）+ 15 项多轮记忆/纯知识回答/回放/UI 回归 + **9 项问题粒度自适应/LaTeX/旧对象兼容回归** + **9 项生成/教学型意图回归** + **9 项 Streamlit Cloud 部署兼容回归** + **7 项电子书混合知识库回归**（局部问题过滤无关总体/优缺点/拓展、总体全面结构保留主要变体/算法/应用、普通先公式后可省略延伸、`只要公式/不要拓展` 省略引申、RAGService 将 local/normal/overview 传给生成器、标准 LaTeX 示例与反斜杠拆分、AppTest 行内/块级公式与历史回放不调用 API/不改记忆、导出保留原始 LaTeX、评估按粒度检查结构、旧版/旧缓存 `AnswerResult` 缺少 `question_granularity` 时由 `getattr` 回退按问题判断而不抛 AttributeError）。
- **生成/教学型意图专项验证**：出题、类似题、变式题、考考我、生成练习题、再出道题识别为 `exercise`，举例/举一反三识别为 `example`；普通事实问题仍为 `factual` 且保持固定拒答。上一轮“梯度下降是什么”→下一轮“给我出一个类似的题”经上下文改写为“基于梯度下降知识点生成一道类似练习题”，主检索为空时放宽到知识点主题词召回并生成含题干、选项或问题要求、标准答案、简要解析的练习题，不退化为“未找到相关内容”；无记忆且未指明知识点时询问想练习什么；生成 Prompt 允许自主命题并保留标准 LaTeX/无来源/PPT 配图/历史回放等既有行为。以上新场景使用离线 mock 测试，另有真实 DeepSeek 手动验证。
- Streamlit AppTest：主侧栏不再包含知识库统计/DeepSeek API 徽章；“最近提问”“高级设置”默认 `expanded=False`；快速/深度切换、模型切换、联网开关（快速禁用/深度可用/默认关闭）、历史回放/切换/返回、导出按钮、清空当前对话/记忆、旧版快照提示均 0 个异常；原生子查询、推理过程、配图、上下文改写各自使用独立 `st.expander`，引用原文片段与联网来源不再渲染；未出现嵌套或 `<details>`/`<summary>`/原始 HTML 泄漏。离线测试用注入的假 LLM/假搜索/临时日志，不访问真实 API、不写入 `storage/query_log.jsonl` 用户数据。
- **纯知识回答专项验证**：Prompt 不再要求引用、内部上下文不传文件名/页码/标题/URL，并按问题粒度追加局部/总体/普通具体要求与标准 LaTeX 规范；`finalize_answer` 清除 `[来源n]`/`[联网n]`/参考列表/来源短语/文件名/页码/URL/网页标题，并按问题粒度自适应整理（局部过滤无关小节、`omit_extension` 移除引申、普通/总体不强制固定模板）；技术术语与 LaTeX 反斜杠不被误删；新历史快照不含 `hits/citations/web_results/web_query` 且保存 `question_granularity`，旧版带引用快照回放时被清理；AppTest 无“引用原文片段与分数”“联网搜索来源”折叠区（即使旧消息带 `hits/web_results`）、配图说明不显示来源、块级公式由 `st.latex` 渲染且导出保留原始 LaTeX；答案评估 CSV 使用 `source_free_rate`/自适应结构合规率/后端证据命中率且默认 `evaluate.py` 离线评估仍可运行。
- **真实最小博查验证（1 次请求）**：在根目录 `.env` 已有 `BOCHA_API_KEY` 的前提下，固定 `BOCHA_API_URL=https://api.bochaai.com/v1/web-search` 只请求主域名一次；查询“2026年 Transformer 注意力机制 最新进展”，`WebSearchService` 解析得到 **5 条**结果，耗时约 **1.13 秒**，`title/url/snippet/summary/siteName` 均正常映射（例如第 1 条来源站点“掘金”、URL `https://juejin.cn/post/7620074960582606884`）。其余联网错误/主备域名切换/超时日志等路径用 mock 测试覆盖，测试不会访问真实搜索 API；`ddgs 9.16.1` 已安装并检查 API，ddgs HTML 在当前无外网环境曾按 8 秒超时正确降级。`--enable-web` 的联网对比评估只由显式参数触发，默认 `evaluate.py` 不联网、不调用任何 DeepSeek。
- **Streamlit Community Cloud 部署兼容专项验证**：配置优先级严格为进程环境变量 → `st.secrets` → 本地 `.env` → 默认值，`DEEPSEEK_API_KEY` 与 `BOCHA_API_KEY` 可通过 Secrets 读取；本地 `.env` 兼容且不写入 `os.environ`；`src/config.py`、联网后端与生成器统一走配置入口。运行时代码、`.streamlit/config.toml` 与 README 不含任何用户目录的本机绝对路径；`requirements.txt` 可解析且当前已安装版本全部满足约束。索引签名检查要求 `metadata.json`、`chunks.json`、`embeddings.joblib` 与 `tfidf.joblib`/`bge_config.json` 以及 `image_map.json` 完整；当 `storage/images/` 或索引/映射缺失时 `_runtime_assets_missing()` 返回真并进入自动构建，索引存在但损坏时提供“一键重建”。`.gitignore` 保留 `data/course_ppts/`、`storage/index/`、`storage/images/`（不再整体忽略 `storage/`），仅忽略 `.env`、`.streamlit/secrets.toml`、用户 `query_log.jsonl` 等不提交文件。
