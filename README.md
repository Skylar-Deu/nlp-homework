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
