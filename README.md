# NLP Text Preprocessor

基于 NLTK + spaCy 的英文文本预处理工具，提供 Streamlit 可视化界面。

## 功能

- 文本小写化、去数字、去标点
- NLTK 分词 + 去停用词
- spaCy 词形还原
- 词频统计 Top N
- 词云可视化
- NLTK vs spaCy 对比分析（bonus）

## 安装

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## 运行

```bash
streamlit run app.py
```

浏览器打开后可上传 `.txt` 文件或使用内置的《Alice in Wonderland》示例文本。

## 项目结构

```
├── app.py               # Streamlit 前端
├── nlp_processor.py     # NLP 预处理流水线
├── bonus_comparison.py  # NLTK vs spaCy 对比分析
├── alice.txt            # 示例文本
└── requirements.txt     # 依赖
```

## 附加题

运行对比分析：

```bash
python bonus_comparison.py
```

从分词、去停用词、词形还原、易用性、输出质量五个维度对比 NLTK 与 spaCy。

### 附加题修改内容 (bonus_comparison.py)

根据反馈意见，对附加题代码做了以下三处修改：

**1. 分词前保留标点**

原代码在分词对比前就用正则删除了所有标点，导致 NLTK 和 spaCy 在缩写（如 `n't`, `'s`）、引号、连字符等方面的分词差异无法体现。

修改：拆分为 `clean_text_basic()`（保留标点，用于分词对比）和 `clean_text_full()`（去标点，用于后续步骤）。分词维度使用保留标点的文本进行对比。

**2. 停用词比较更公平**

原代码只使用 NLTK 的 token 结果来比较两个库的停用词过滤，无法体现完整 pipeline 的差异。

修改：`compare_stopword_removal()` 现在接收两个库各自的 token，输出两种比较：
- 相同 token + 不同停用词表 → 纯停用词表差异
- 各自完整 pipeline（tokenizer + stopwords）→ 真实使用场景

词形还原也相应改为各自使用自己的 token。

**3. spaCy 模型全局加载**

原代码在 `compare_tokenization()`、`compare_stopword_removal()`、`compare_lemmatization()` 三个函数中各自调用 `spacy.load("en_core_web_sm")`，效率低。

修改：将模型加载移至模块顶层，全局只加载一次。

### 反馈原文

> 1. `bonus_comparison.py` 分词比较前已经删除了标点，导致比较价值降低。NLTK 和 spaCy 在标点、缩写、引号、缩略形式上的分词差异最明显，如果提前把标点都删掉，可能会看不出两者真正的差异。
>
> 2. 停用词比较不完全公平。现在 NLTK 和 spaCy 的停用词过滤都基于 NLTK 的 token 结果，可以作为"停用词表比较"，但不能代表完整的"NLTK pipeline vs spaCy pipeline"。建议区分：(1) Same tokens + different stopword lists; (2) NLTK tokenizer + NLTK stopwords vs spaCy tokenizer + spaCy stopwords。
>
> 3. 反复加载 spaCy 模型，效率低。建议 global load。
