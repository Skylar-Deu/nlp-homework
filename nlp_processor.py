"""
NLP 文本预处理器
使用 NLTK 完成分词/去停用词，spaCy 完成词形还原
"""

import re
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy

# 下载 NLTK 所需数据
for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet"):
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
NLP = spacy.load("en_core_web_sm")


# 【任务1：读取 .txt 文件】
def read_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# 【任务2：将文本转换为小写】
def to_lowercase(text: str) -> str:
    return text.lower()


# 【任务3：删除数字】
def remove_digits(text: str) -> str:
    return re.sub(r"\d+", "", text)


# 【任务4：删除标点符号】
def remove_punctuation(text: str) -> str:
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"_+", " ", text)  # 去掉原文斜体标记 _word_ 残留的下划线


# 【任务5：分词 (Tokenizing)】
def tokenize(text: str) -> list[str]:
    return word_tokenize(text)


# 【任务6：去停用词 (Stopwords)】
def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


# 【任务7：词形还原 (Lemmatizing)】
def lemmatize(tokens: list[str]) -> list[str]:
    doc = NLP(" ".join(tokens))
    return [token.lemma_ for token in doc]


# 【任务8：生成词频列表】
def word_frequency(tokens: list[str], top_n: int = 20) -> list[tuple[str, int]]:
    return Counter(tokens).most_common(top_n)


def preprocess(text: str, top_n: int = 20) -> dict:
    """运行完整预处理流水线，返回中间结果 + 最终结果"""
    # 记录原始 token 数（展示用）
    original_tokens = tokenize(text)

    # 依次执行任务 2→3→4→5→6→7→8
    lower = to_lowercase(text)                  # 任务2
    no_digits = remove_digits(lower)            # 任务3
    no_punct = remove_punctuation(no_digits)    # 任务4
    tokens = tokenize(no_punct)                 # 任务5
    tokens_no_stop = remove_stopwords(tokens)   # 任务6
    lemmas = lemmatize(tokens_no_stop)          # 任务7
    freq = word_frequency(lemmas, top_n)        # 任务8

    return {
        "original_text": text,
        "original_token_count": len(original_tokens),   # 展示：原始 token 数
        "lowercase": lower,
        "no_digits": no_digits,
        "no_punctuation": no_punct,
        "tokens": tokens,
        "tokens_no_stop": tokens_no_stop,
        "lemmas": lemmas,
        "cleaned_token_count": len(lemmas),             # 展示：清洗后 token 数
        "top_words": freq,                              # 展示：Top N 高频词
    }
