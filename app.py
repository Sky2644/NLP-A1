import streamlit as st
import jieba
import jieba.posseg as pseg
from zhconv import convert
import re
from collections import Counter
import platform
import time
import pandas as pd

# 禁用 matplotlib 的警告，如果之前用过的话
import matplotlib.pyplot as plt
system = platform.system()
if system == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'STHeiti']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title="中文分词与词性标注系统", layout="wide")

STOPWORDS = {
    '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一',
    '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有',
    '看', '好', '自己', '这', '那', '他', '她', '它', '们', '这个', '那个', '什么',
    '怎么', '为什么', '哪', '哪里', '谁', '多少', '几', '啊', '吧', '呢', '吗', '呀'
}

AMBIGUOUS_SENTENCES = [
    "南京市长江大桥",
    "乒乓球拍卖完了",
    "咬死了猎人的狗",
    "我看见小明在看书",
    "山东鲁能足球队"
]

def full_to_half(text):
    result = []
    for char in text:
        code = ord(char)
        if code == 0x3000:
            result.append(' ')
        elif 0xFF01 <= code <= 0xFF5E:
            result.append(chr(code - 0xFEE0))
        else:
            result.append(char)
    return ''.join(result)

def normalize_text(text):
    text = convert(text, 'zh-cn')
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）【】\s]', '', text)
    text = full_to_half(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def segment_jieba(text, mode='default'):
    start = time.time()
    if mode == 'full':
        words = jieba.lcut(text, cut_all=True)
    elif mode == 'search':
        words = jieba.lcut_for_search(text)
    else:
        words = jieba.lcut(text)
    elapsed = (time.time() - start) * 1000
    return words, elapsed

def pos_tagging(text):
    words = pseg.cut(text)
    pos_map = {
        'n': ('名词', '#ff9999'),
        'v': ('动词', '#99ccff'),
        'a': ('形容词', '#99ff99'),
        'ad': ('副形词', '#ffcc99'),
        'an': ('名形词', '#cc99ff'),
        'd': ('副词', '#a0522d'),
        'm': ('数词', '#00ffff'),
        'q': ('量词', '#ff00ff'),
        'r': ('代词', '#808000'),
        'p': ('介词', '#008080'),
        'c': ('连词', '#4b0082'),
        'u': ('助词', '#808080'),
        'xc': ('其他虚词', '#a9a9a9'),
        'w': ('标点符号', '#e0e0e0')
    }
    result = []
    for word, flag in words:
        pos_name, color = pos_map.get(flag[0] if flag else 'xc', ('其他', '#e0e0e0'))
        result.append({
            'word': word,
            'pos': flag,
            'pos_name': pos_name,
            'color': color
        })
    return result

st.title("中文分词与词性标注系统")

tab1, tab2, tab3 = st.tabs(["文本分析", "分词模式对比", "歧义句分析"])

with tab1:
    st.header("文本分析")
    text_input = st.text_area("请输入要分析的文本：", height=150, key="text_analysis")
    
    if st.button("开始分析", key="btn_analyze"):
        if not text_input.strip():
            st.warning("请输入文本")
        else:
            normalized = normalize_text(text_input)
            st.subheader("文本规范化")
            st.write(normalized)
            
            # 分词与统计
            words = jieba.lcut(normalized)
            filtered_words = [w for w in words if w not in STOPWORDS and len(w) > 1]
            word_counts = Counter(filtered_words)
            top_10_words = word_counts.most_common(10)
            
            st.subheader("分词结果")
            st.write(" / ".join(words))
            
            if top_10_words:
                st.subheader("Top 10 高频词")
                df_top = pd.DataFrame(top_10_words, columns=['词语', '频次']).set_index('词语')
                st.bar_chart(df_top)
            
            st.subheader("词性标注")
            pos_tags = pos_tagging(normalized)
            
            html_str = ""
            for item in pos_tags:
                word = item['word']
                pos_name = item['pos_name']
                color = item['color']
                # 用深色字体确保可读性
                html_str += f'<span style="background-color: {color}; color: #333; padding: 4px 8px; margin: 4px; border-radius: 4px; display: inline-block;">{word} <span style="font-size: 0.8em; opacity: 0.7;">{pos_name}</span></span>'
            
            st.markdown(html_str, unsafe_allow_html=True)

with tab2:
    st.header("分词模式对比")
    text_compare = st.text_area("请输入要对比的文本：", height=150, key="text_compare")
    
    if st.button("开始对比", key="btn_compare"):
        if not text_compare.strip():
            st.warning("请输入文本")
        else:
            normalized = normalize_text(text_compare)
            
            modes = [('精确模式', 'default'), ('全模式', 'full'), ('搜索引擎模式', 'search')]
            results = {}
            
            for name, mode in modes:
                words, elapsed = segment_jieba(normalized, mode)
                results[name] = {'words': words, 'time': elapsed}
            
            st.subheader("分词结果对比")
            for name in results:
                st.write(f"**{name}** (耗时: {results[name]['time']:.2f}ms):")
                st.write(" / ".join(results[name]['words']))
            
            st.subheader("性能与词数对比")
            df_compare = pd.DataFrame({
                '耗时 (ms)': [results[name]['time'] for name in results],
                '词数': [len(results[name]['words']) for name in results]
            }, index=list(results.keys()))
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("分词耗时对比")
                st.bar_chart(df_compare[['耗时 (ms)']])
            with col2:
                st.write("切分词数对比")
                st.bar_chart(df_compare[['词数']])

with tab3:
    st.header("歧义句分析")
    selected_sentence = st.selectbox("选择或输入一个歧义句：", AMBIGUOUS_SENTENCES)
    
    if st.button("分析歧义句", key="btn_ambiguous"):
        normalized = normalize_text(selected_sentence)
        st.write(f"**原句:** {selected_sentence}")
        
        words, elapsed = segment_jieba(normalized, 'default')
        st.write(f"**精确模式分词:** {' / '.join(words)}")
        
        words_full, _ = segment_jieba(normalized, 'full')
        st.write(f"**全模式分词:** {' / '.join(words_full)}")
        
        pos_tags = pos_tagging(normalized)
        st.write("**词性标注:**")
        html_str = ""
        for item in pos_tags:
            word = item['word']
            pos_name = item['pos_name']
            color = item['color']
            html_str += f'<span style="background-color: {color}; color: #333; padding: 4px 8px; margin: 4px; border-radius: 4px; display: inline-block;">{word} <span style="font-size: 0.8em; opacity: 0.7;">{pos_name}</span></span>'
        st.markdown(html_str, unsafe_allow_html=True)
