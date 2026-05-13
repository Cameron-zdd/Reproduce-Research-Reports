import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# 设置中文显示
# 尝试不同的字体，根据系统选择合适的字体
try:
    # Windows系统可用
    plt.rcParams['font.sans-serif'] = ['SimHei']
except:
    try:
        # Mac系统可用
        plt.rcParams['font.sans-serif'] = ['Hiragino Sans GB']
    except:
        try:
            # Linux系统可用
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
        except:
            print("未找到合适的中文字体，中文可能无法正常显示。")

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
sns.set_theme(style="whitegrid")

# 参数配置
data_path = "/Users/zhangshuhao/Desktop/quant/cleaned_data"
start_date = '2014-01-01'
end_date = '2023-12-31'
lookback = 20
quantiles = 5

# 预处理函数
def preprocess_stock_data(file_path):
    cols = ['TICKER_SYMBOL', 'TRADE_DATE', 'OPEN_PRICE', 
           'PRE_CLOSE_PRICE', 'TURNOVER_RATE', 'is_paused']
    df = pd.read_csv(file_path, usecols=cols)
    df['TRADE_DATE'] = pd.to_datetime(df['TRADE_DATE'])
    df = df.sort_values('TRADE_DATE').reset_index(drop=True)
    df['overnight_ret'] = df['OPEN_PRICE'] / df['PRE_CLOSE_PRICE'] - 1
    df['prev_turnover'] = df['TURNOVER_RATE'].shift(1)
    return df[
        (df['is_paused'] == 0) &
        (df['overnight_ret'].notna()) &
        (df['prev_turnover'].notna())
    ][['TICKER_SYMBOL', 'TRADE_DATE', 'overnight_ret', 'prev_turnover']]

# 读取数据（添加异常处理）
raw_data = []
for file in tqdm(os.listdir(data_path)):
    if file.endswith('.csv'):
        try:
            file_path = os.path.join(data_path, file)
            stock_df = preprocess_stock_data(file_path)
            if not stock_df.empty:
                raw_data.append(stock_df)
        except Exception as e:
            print(f"处理文件 {file} 出错: {str(e)}")
            continue

merged_df = pd.concat(raw_data).sort_values(['TRADE_DATE', 'TICKER_SYMBOL'])

# 计算传统因子（修复时间窗口）
def calculate_traditional_factor():
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    all_factors = []
    for month_end in tqdm(dates, desc="计算传统因子"):
        # 计算实际的20个交易日窗口
        window_start = month_end - pd.offsets.BDay(lookback)
        window_data = merged_df[
            (merged_df['TRADE_DATE'] > window_start) & 
            (merged_df['TRADE_DATE'] <= month_end)
        ]
        # 排除窗口内数据不足的情况
        valid_stocks = window_data.groupby('TICKER_SYMBOL').filter(lambda x: len(x) >= 15)
        cumulative_ret = valid_stocks.groupby('TICKER_SYMBOL', observed=False)['overnight_ret'].apply(
            lambda x: (1 + x).prod() - 1
        ).reset_index()
        cumulative_ret['last_date'] = month_end
        all_factors.append(cumulative_ret)
    return pd.concat(all_factors).dropna()

traditional_factor = calculate_traditional_factor()

# 准备收益率数据（增强鲁棒性）
def prepare_returns():
    returns = merged_df[['TICKER_SYMBOL', 'TRADE_DATE', 'overnight_ret']].copy()
    returns['last_date'] = returns['TRADE_DATE'] + pd.offsets.MonthEnd(0)
    returns['next_ret'] = returns.groupby('TICKER_SYMBOL', observed=False)['overnight_ret'].shift(-1)
    return returns.dropna()[['TICKER_SYMBOL', 'last_date', 'next_ret']]

returns_df = prepare_returns()

# 合并数据（添加容错机制）
merged = pd.merge(
    traditional_factor,
    returns_df,
    on=['TICKER_SYMBOL', 'last_date'],
    how='inner'
).dropna()

# 回测函数
def backtest_factor(df, n_groups=5):
    df = df.copy()
    df['group'] = df.groupby('last_date', observed=False)['overnight_ret'].transform(
        lambda x: pd.qcut(x, q=n_groups, 
                        labels=[f'G{i+1}' for i in range(n_groups)], 
                        duplicates='drop')
    )
    return df.groupby(['last_date', 'group'], observed=False)['next_ret'].mean().unstack()

backtest_result = backtest_factor(merged)

# 性能计算
def calculate_performance(returns_series):
    """计算年化收益、夏普比率、最大回撤"""
    cumulative = (1 + returns_series).cumprod()
    
    # 处理无效值
    valid_returns = returns_series.replace([np.inf, -np.inf], np.nan).dropna()
    
    annual_return = cumulative.iloc[-1] ** (12/len(cumulative)) - 1 if len(cumulative) > 0 else 0
    sharpe = (valid_returns.mean() / valid_returns.std()) * np.sqrt(12) if len(valid_returns) > 1 else 0
    max_drawdown = (cumulative / cumulative.cummax() - 1).min()
    
    return annual_return, sharpe, max_drawdown

# 绘图函数
def plot_performance(backtest_result):
    cumulative_ret = (1 + backtest_result).cumprod()
    long_short = cumulative_ret['G1'] - cumulative_ret['G5']
    
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = sns.color_palette("husl", 5)
    
    # 绘制分组曲线
    for i, col in enumerate(cumulative_ret.columns):
        ax.plot(cumulative_ret[col], label=col, color=colors[i], linewidth=2)
    
    # 绘制多空对冲曲线
    ax.plot(long_short, label='G1-G5 多空对冲', color='black', linestyle='--', linewidth=3)
    
    # 计算业绩指标
    annual_ret, sharpe, max_dd = calculate_performance(long_short)
    
    # 添加业绩指标
    stats_text = f'''
    年化收益: {annual_ret:.1%}
    夏普比率: {sharpe:.2f}
    最大回撤: {max_dd:.1%}'''
    
    ax.text(0.05, 0.75, stats_text, transform=ax.transAxes, 
            fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
    
    # 设置坐标轴格式
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:.1f}x'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    # 设置图例和标题
    ax.set_title('传统隔夜因子5分组及多空对冲净值走势（回看20日）', fontsize=14, pad=20)
    ax.set_ylabel('累计净值')
    ax.legend(loc='upper left')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# 执行绘图
plot_performance(backtest_result)
    