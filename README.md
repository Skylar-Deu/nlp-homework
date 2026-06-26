# NLP Homework Review - bonus_comparison.py 修改记录

## 反馈逐条对应修改

### 反馈1：分词比较前删除了标点，导致比较价值降低

> NLTK 和 spaCy 在标点、缩写、引号、缩略形式上的分词差异最明显。如果提前把标点都删掉，可能会看不出两者真正的差异。

**修改：** 将原来的 `clean_text()` 拆分为两个函数：

- `clean_text_basic()` — 只做小写 + 去数字，**保留标点**，专门用于分词对比
- `clean_text_full()` — 小写 + 去数字 + 去标点，用于后续停用词、词形还原等步骤

分词维度（维度1）现在使用保留标点的文本，能体现 NLTK 和 spaCy 在 `n't`、`'s`、引号、连字符等上的真实分词差异。

---

### 反馈2：停用词比较不完全公平

> 现在 NLTK 和 spaCy 的停用词过滤都基于 NLTK 的 token 结果，可以作为"停用词表比较"，但不能代表完整的"NLTK pipeline vs spaCy pipeline"。建议区分：(1) Same tokens + different stopword lists; (2) NLTK tokenizer + NLTK stopwords vs spaCy tokenizer + spaCy stopwords。

**修改：** `compare_stopword_removal()` 函数签名改为接收两个库各自的 token（`nltk_tokens` 和 `spacy_tokens`），输出两种比较：

- **比较1 — 相同 token + 不同停用词表：** 纯停用词表差异
- **比较2 — 各自完整 pipeline：** NLTK tokenizer + NLTK stopwords vs spaCy tokenizer + spaCy stopwords，体现真实使用场景

词形还原（维度3）也相应改为各自使用自己的 token 进行处理。

---

### 反馈3：反复加载 spaCy 模型，效率低

> 多个函数中都写了 `nlp = spacy.load("en_core_web_sm")`，建议 global load。

**修改：** 将 `spacy.load("en_core_web_sm")` 移至模块顶层第18行，全局只加载一次。删除了 `compare_tokenization()`、`compare_stopword_removal()`、`compare_lemmatization()` 三处重复加载。

---

## 文件说明

- `bonus_comparison.py` — 修改后的附加题代码
- `feedback.docx` — 原始反馈文档
