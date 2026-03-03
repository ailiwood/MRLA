# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import matplotlib.patches as patches

# --- 绘图风格设置 (全局字体) ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
# 同时也设置数学公式字体为 stix (类似 Times New Roman) 以保持一致
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['figure.dpi'] = 300 

def generate_sharp_attention(size, seed=42, sparsity=0.3, temperature=0.5):
    """
    生成高对比度注意力矩阵
    """
    np.random.seed(seed)
    logits = np.random.randn(size, size)
    
    # 模拟自注意力：对角线和局部关联
    np.fill_diagonal(logits, logits.diagonal() + 3)
    
    # 模拟稀疏性
    mask = np.random.rand(size, size) > sparsity
    logits = np.where(mask, logits, -1e9)
    
    # Softmax 锐化
    attn = np.exp(logits / temperature) / np.sum(np.exp(logits / temperature), axis=1, keepdims=True)
    return attn

def plot_figure_5_refined():
    L_std = 32
    L_ett = 16
    
    attn_std = generate_sharp_attention(L_std, seed=10, temperature=0.8)
    attn_ett = generate_sharp_attention(L_ett, seed=20, temperature=0.6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    plt.subplots_adjust(wspace=0.4) 

    # 通用字体参数 (双重保险)
    font_args = {'fontname': 'Times New Roman'}

    # --- 左图 ---
    sns.heatmap(attn_std, ax=ax1, cmap="viridis", cbar=False, square=True, vmin=0, vmax=0.4)
    ax1.set_title(f"(a) Standard Transformer Attention\nSequence Length L={L_std}, Complexity O(L^2)", pad=20, **font_args)
    ax1.set_xlabel("Key Tokens (K)", **font_args)
    ax1.set_ylabel("Query Tokens (Q)", **font_args)
    
    rect_std = patches.Rectangle((12, 12), 6, 6, linewidth=3, edgecolor='#D62728', facecolor='none', linestyle='--')
    ax1.add_patch(rect_std)
    ax1.text(15, 11.5, "Redundant\nCluster", color='#D62728', fontsize=14, fontweight='bold', ha='center', **font_args)

    # --- 右图 ---
    cbar_kws = {'label': 'Attention Probability', 'shrink': 0.8}
    heatmap = sns.heatmap(attn_ett, ax=ax2, cmap="viridis", cbar=True, square=True, 
                vmin=0, vmax=0.6,
                cbar_kws=cbar_kws)
    
    # 设置 Colorbar 字体
    cbar = heatmap.collections[0].colorbar
    cbar.set_label('Attention Probability', fontname='Times New Roman', fontsize=14)
    for l in cbar.ax.yaxis.get_ticklabels():
        l.set_family('Times New Roman')

    ax2.set_title(f"(b) ETT with Token Merging\nSequence Length L'={L_ett}, Complexity O(L'^2)", pad=20, **font_args)
    ax2.set_xlabel("Merged Key Tokens (K')", **font_args)
    ax2.set_ylabel("Merged Query Tokens (Q')", **font_args)
    
    rect_ett = patches.Rectangle((6, 6), 3, 3, linewidth=3, edgecolor='#2CA02C', facecolor='none', linestyle='-')
    ax2.add_patch(rect_ett)
    ax2.text(7.5, 5.5, "Merged\nTokens", color='#2CA02C', fontsize=14, fontweight='bold', ha='center', **font_args)

    # --- 箭头 (缩短版) ---
    # 之前的范围大概是 0.38 -> 0.57，现在缩短距离，使其只在空白区域显示
    arrow_start = (0.45, 0.55) 
    arrow_end = (0.54, 0.55)
    
    arrow = patches.ConnectionPatch(
        xyA=arrow_start, xyB=arrow_end, coordsA="figure fraction", coordsB="figure fraction",
        axesA=ax1, axesB=ax2, arrowstyle="-|>", linewidth=4, color='black', mutation_scale=25,
        connectionstyle="arc3,rad=0"
    )
    fig.add_artist(arrow)
    
    fig.text(0.475, 0.57, "Token\nMerging\nProcess", ha="center", va="center", fontsize=14, fontweight='bold', 
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", alpha=1.0), **font_args)

    # --- 保存 ---
    save_path = "Figure5_HighRes_1200dpi.png"
    plt.savefig(save_path, dpi=1200, bbox_inches='tight')
    print(f"[Success] Figure 5 saved to: {save_path} (DPI=1200)")
    plt.show()

if __name__ == "__main__":
    plot_figure_5_refined()