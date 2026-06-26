"""
附加题：NLTK 与 spaCy 对比分析
对比维度：分词、去停用词、词形还原、易用性、整体输出质量
"""

import re
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy

for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet"):
    nltk.download(pkg, quiet=True)

# 全局加载 spaCy 模型，避免重复加载
nlp = spacy.load("en_core_web_sm")

# ──────────────────────────────────────────────────────────────────────────────
# 读取文本
# ──────────────────────────────────────────────────────────────────────────────
def read_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()

def clean_text_basic(text: str) -> str:
    """小写 + 去数字（保留标点，用于分词对比）"""
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    return text

def clean_text_full(text: str) -> str:
    """小写 + 去数字 + 去标点（用于停用词、词形还原等后续步骤）"""
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"_+", " ", text)
    return text


# ──────────────────────────────────────────────────────────────────────────────
# 【对比维度1：分词 (Tokenization)】
# 比较 NLTK word_tokenize 与 spaCy tokenizer 的分词结果差异
# ──────────────────────────────────────────────────────────────────────────────
def compare_tokenization(text: str) -> dict:
    """使用保留标点的文本进行分词对比，以体现两个库在标点、缩写处理上的真实差异"""
    nltk_tokens = word_tokenize(text)
    doc = nlp(text)
    spacy_tokens = [token.text for token in doc]
    return {
        "nltk": nltk_tokens,
        "spacy": spacy_tokens,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 【对比维度2：去停用词 (Stopword Removal)】
# 比较两个库的停用词表差异，以及对同一组 token 的过滤结果
# ──────────────────────────────────────────────────────────────────────────────
def compare_stopword_removal(nltk_tokens: list[str], spacy_tokens: list[str]) -> dict:
    """
    两种比较：
    1. 相同 token + 不同停用词表 → 纯停用词表差异
    2. 各自完整 pipeline（tokenizer + stopwords） → 真实使用场景
    """
    nltk_stops = set(stopwords.words("english"))
    spacy_stops = nlp.Defaults.stop_words

    # 比较1：相同 token（NLTK 的）+ 不同停用词表
    same_tok_nltk = [t for t in nltk_tokens if t not in nltk_stops and len(t) > 1]
    same_tok_spacy = [t for t in nltk_tokens if t not in spacy_stops and len(t) > 1]

    # 比较2：各自完整 pipeline
    pipeline_nltk = [t for t in nltk_tokens if t not in nltk_stops and len(t) > 1]
    pipeline_spacy = [t for t in spacy_tokens if t not in spacy_stops and len(t) > 1]

    # 停用词表差异
    only_in_nltk = nltk_stops - spacy_stops
    only_in_spacy = spacy_stops - nltk_stops

    return {
        "same_tok_nltk_count": len(same_tok_nltk),
        "same_tok_spacy_count": len(same_tok_spacy),
        "pipeline_nltk_count": len(pipeline_nltk),
        "pipeline_spacy_count": len(pipeline_spacy),
        "nltk_stopword_count": len(nltk_stops),
        "spacy_stopword_count": len(spacy_stops),
        "only_in_nltk": sorted(only_in_nltk)[:15],
        "only_in_spacy": sorted(only_in_spacy)[:15],
        "pipeline_nltk": pipeline_nltk,
        "pipeline_spacy": pipeline_spacy,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 【对比维度3：词形还原 (Lemmatization)】
# 比较 NLTK WordNetLemmatizer 与 spaCy lemmatizer 的还原效果
# ──────────────────────────────────────────────────────────────────────────────
def compare_lemmatization(nltk_tokens: list[str], spacy_tokens: list[str]) -> dict:
    """各自使用自己的 token 进行词形还原，体现完整 pipeline 差异"""
    wnl = nltk.stem.WordNetLemmatizer()
    nltk_lemmas = [wnl.lemmatize(t) for t in nltk_tokens]
    doc = nlp(" ".join(spacy_tokens))
    spacy_lemmas = [token.lemma_ for token in doc]

    # 找出两者结果不同的词（取较短长度对齐）
    min_len = min(len(nltk_tokens), len(spacy_tokens))
    diffs = []
    for i in range(min_len):
        if nltk_lemmas[i] != spacy_lemmas[i]:
            diffs.append((nltk_tokens[i], nltk_lemmas[i], spacy_tokens[i], spacy_lemmas[i]))

    return {
        "nltk_lemmas": nltk_lemmas,
        "spacy_lemmas": spacy_lemmas,
        "diff_count": len(diffs),
        "diff_samples": diffs[:20],
    }


# ──────────────────────────────────────────────────────────────────────────────
# 【对比维度4：易用性 (Ease of Use)】
# 从安装、API 设计、文档、社区支持等方面主观评分（1-5）
# ──────────────────────────────────────────────────────────────────────────────
def compare_ease_of_use() -> dict:
    criteria = [
        "安装简便性",
        "API 设计直观性",
        "文档质量",
        "社区活跃度",
        "学习曲线（越高越容易）",
    ]
    # 评分（1-5），基于实际使用体验
    nltk_scores = [5, 4, 4, 5, 5]   # NLTK：安装简单，API传统，文档全，社区大，入门易
    spacy_scores = [4, 5, 5, 4, 3]  # spaCy：需下载模型，API现代，文档优秀，社区稍小，入门略难

    return {
        "criteria": criteria,
        "nltk": nltk_scores,
        "spacy": spacy_scores,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 【对比维度5：整体输出质量 (Overall Output Quality)】
# 用词频 Top 10 作为最终输出，对比两个库处理同一文本后的结果
# ──────────────────────────────────────────────────────────────────────────────
def compare_output_quality(nltk_tokens: list[str], spacy_tokens: list[str]) -> dict:
    nltk_top = Counter(nltk_tokens).most_common(10)
    spacy_top = Counter(spacy_tokens).most_common(10)
    return {"nltk_top10": nltk_top, "spacy_top10": spacy_top}


# ──────────────────────────────────────────────────────────────────────────────
# 主函数：运行全部对比并输出结果
# ──────────────────────────────────────────────────────────────────────────────
def main():
    text = read_file("alice.txt")
    cleaned_basic = clean_text_basic(text)   # 保留标点，用于分词对比

    print("=" * 70)
    print("  附加题：NLTK vs spaCy 对比分析")
    print("=" * 70)

    # ── 维度1：分词（保留标点的文本） ──
    print("\n" + "─" * 70)
    print("【维度1：分词 (Tokenization)】")
    print("  （使用保留标点的文本，以体现两库在标点/缩写处理上的真实差异）")
    print("─" * 70)
    tok_result = compare_tokenization(cleaned_basic)
    print(f"  NLTK  token 数量: {len(tok_result['nltk'])}")
    print(f"  spaCy token 数量: {len(tok_result['spacy'])}")
    print(f"  差异数量: {len(tok_result['nltk']) - len(tok_result['spacy'])}")
    print(f"\n  NLTK  前15个 token:  {tok_result['nltk'][:15]}")
    print(f"  spaCy 前15个 token:  {tok_result['spacy'][:15]}")

    # 分词后去掉标点 token，供后续步骤使用
    nltk_tokens_clean = [t for t in tok_result["nltk"] if t.isalnum()]
    spacy_tokens_clean = [t for t in tok_result["spacy"] if t.isalnum()]

    # ── 维度2：去停用词 ──
    print("\n" + "─" * 70)
    print("【维度2：去停用词 (Stopword Removal)】")
    print("─" * 70)
    stop_result = compare_stopword_removal(nltk_tokens_clean, spacy_tokens_clean)
    print(f"  NLTK  停用词表大小: {stop_result['nltk_stopword_count']}")
    print(f"  spaCy 停用词表大小: {stop_result['spacy_stopword_count']}")
    print(f"\n  比较1 - 相同token + 不同停用词表:")
    print(f"    NLTK  停用词过滤后: {stop_result['same_tok_nltk_count']} 个词")
    print(f"    spaCy 停用词过滤后: {stop_result['same_tok_spacy_count']} 个词")
    print(f"\n  比较2 - 各自完整 pipeline（tokenizer + stopwords）:")
    print(f"    NLTK  pipeline: {stop_result['pipeline_nltk_count']} 个词")
    print(f"    spaCy pipeline: {stop_result['pipeline_spacy_count']} 个词")
    print(f"\n  仅在 NLTK 停用词表中（前15个）:  {stop_result['only_in_nltk']}")
    print(f"  仅在 spaCy 停用词表中（前15个）: {stop_result['only_in_spacy']}")

    # ── 维度3：词形还原 ──
    print("\n" + "─" * 70)
    print("【维度3：词形还原 (Lemmatization)】")
    print("─" * 70)
    lemma_result = compare_lemmatization(stop_result["pipeline_nltk"], stop_result["pipeline_spacy"])
    print(f"  结果不同的词数量: {lemma_result['diff_count']}")
    if lemma_result["diff_samples"]:
        print(f"\n  {'NLTK原词':<15} {'NLTK':<15} {'spaCy原词':<15} {'spaCy':<15}")
        print(f"  {'─'*13}  {'─'*13}  {'─'*13}  {'─'*13}")
        for orig_n, n, orig_s, s in lemma_result["diff_samples"]:
            print(f"  {orig_n:<15} {n:<15} {orig_s:<15} {s:<15}")

    # ── 维度4：易用性 ──
    print("\n" + "─" * 70)
    print("【维度4：易用性 (Ease of Use)】")
    print("─" * 70)
    ease_result = compare_ease_of_use()
    print(f"  {'评估项':<25} {'NLTK':<8} {'spaCy':<8}")
    print(f"  {'─'*23}  {'─'*6}  {'─'*6}")
    for c, n, s in zip(ease_result["criteria"], ease_result["nltk"], ease_result["spacy"]):
        print(f"  {c:<25} {n:<8} {s:<8}")
    print(f"  {'─'*23}  {'─'*6}  {'─'*6}")
    print(f"  {'总分':<25} {sum(ease_result['nltk']):<8} {sum(ease_result['spacy']):<8}")

    # ── 维度5：整体输出质量 ──
    print("\n" + "─" * 70)
    print("【维度5：整体输出质量 (Overall Output Quality)】")
    print("─" * 70)
    quality_result = compare_output_quality(lemma_result["nltk_lemmas"], lemma_result["spacy_lemmas"])
    print(f"\n  {'排名':<6} {'NLTK词':<15} {'NLTK频率':<10} {'spaCy词':<15} {'spaCy频率':<10}")
    print(f"  {'─'*4}  {'─'*13}  {'─'*8}  {'─'*13}  {'─'*8}")
    for i in range(10):
        nw, nc = quality_result["nltk_top10"][i]
        sw, sc = quality_result["spacy_top10"][i]
        print(f"  {i+1:<6} {nw:<15} {nc:<10} {sw:<15} {sc:<10}")

    print("\n" + "=" * 70)
    print("  结论")
    print("=" * 70)
    print("""
  - 分词: 保留标点后，NLTK 与 spaCy 在缩写（如 n't, 's）、引号、连字符上的差异更明显
  - 去停用词: 相同 token 下 spaCy 停用词表更大过滤更激进；完整 pipeline 下差异进一步扩大
  - 词形还原: spaCy 基于上下文，准确率更高；NLTK 默认仅处理名词单复数
  - 易用性: NLTK 入门更简单，spaCy API 更现代化
  - 输出质量: spaCy 词形还原后结果更干净，NLTK 需手动指定词性才能发挥效果
    """)


if __name__ == "__main__":
    main()
